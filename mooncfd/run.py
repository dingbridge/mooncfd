"""python -m mooncfd.run，直接单块和独立多块。"""

import argparse
import json
from pathlib import Path
from time import monotonic

from . import backend as runtime_backend
from . import config as settings_api


def _parser(description, *, require_inputs=False):
    p = argparse.ArgumentParser(description=description)
    for name in ('config', 'mesh', 'output'):
        p.add_argument('--' + name, type=Path, required=require_inputs or name == 'output')
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument('--initial', type=Path)
    source.add_argument('--uniform', type=float, nargs=5, metavar=('RHO', 'U', 'V', 'W', 'T'))
    p.add_argument('--perturb', type=float, default=0.0)
    p.add_argument('--end-time', type=float)
    p.add_argument('--mode', choices=('transient', 'steady'))
    for label in ('cfl', 'steady-max-steps', 'steady-rtol', 'steady-atol'):
        p.add_argument('--' + label, type=int if label == 'steady-max-steps' else float)
    source.add_argument('--flow', '--resume', type=Path)
    p.add_argument('--precision', choices=['fp64', 'fp32'])
    p.add_argument('--turbulence', choices=settings_api.CHOICES, default='none')
    p.add_argument('--k-init', type=float)
    p.add_argument('--omega-init', type=float)
    for name in settings_api.OUTPUT_KEYS:
        p.add_argument('--' + name.replace('_', '-'), type=float if name == 'wall_hours' else int)
    p.add_argument('--group-initial', action='append', default=[], metavar='NAME=NPZ')
    return p


def arguments(argv=None):
    p = _parser(__doc__)
    p.add_argument('--device', type=int, default=0)
    return _parse(p, argv)


def _parse(p, argv):
    args = p.parse_args(argv)
    if args.output.exists():
        p.error('Output directory exists; no overwrite')
    files = {}
    for value in args.group_initial:
        name, _, path = value.partition('=')
        files[name] = Path(path)
    args.group_initial = files or None
    return args


def status(solver):
    finished = solver.direct and solver.time >= solver.configuration.end_time
    result = {
        'step': solver.step_count,
        'time': solver.time,
        'mode': solver.mode,
        'end_time': solver.configuration.end_time,
        'initialized': bool(solver.q),
        'valid': solver.valid,
        'finished': finished,
        'stop_reason': 'end_time' if finished else None,
    }
    if not solver.direct:
        result['residual'] = None
    if solver.mode == 'steady' and solver.steady is not None:
        state = solver.steady.status()
        result.update(
            state
            if solver.direct
            else {k: state[k] for k in ('residual', 'finished', 'stop_reason')}
        )
    return result


def diagnostics(solver):
    return dict(status(solver), rho_min=min(float(v[0].min()) for v in solver.q.values()))


def run_to_directory(
    solver,
    output,
    io=None,
    diagnose=diagnostics,
    *,
    diagnostic_every=100,
    save_every=1000,
    keep_saves=2,
    checkpoint_every=None,
    max_steps=None,
    wall_hours=None,
):
    """单卡与多卡共用接受步、停止优先级和输出策略。"""
    if not solver.q or not solver.valid:
        raise RuntimeError('Initialize all groups before running')
    if io is None:
        from . import io_flow

        io = io_flow

    out = Path(output).resolve()
    out.mkdir(parents=True)
    flows, checkpoints = [], []
    completed = 0
    deadline = monotonic() + wall_hours * 3600 if wall_hours else None

    def record(name, data):
        tmp = out / (name + '.tmp')
        try:
            tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n', encoding='utf-8')
            tmp.replace(out / name)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise

    def report(event):
        row = dict(diagnose(solver), event=event)
        record('status.json', row)
        with (out / 'events.jsonl').open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(row, allow_nan=False) + '\n')
        print(json.dumps(row, allow_nan=False), flush=True)

    def archive(final=False):
        for kind, period, items, save, suffix in [
            ('flow', save_every, flows, io.save_flow, '.npz'),
            ('checkpoint', checkpoint_every, checkpoints, io.save_checkpoint, ''),
        ]:
            if not (
                period and solver.step_count % period == 0 or final and (kind == 'flow' or period)
            ):
                continue
            name = f'{kind}_{solver.step_count:09d}' + suffix
            if items and items[-1] == name:
                continue
            extra = {'exact': True} if kind == 'checkpoint' else {}
            save(solver, out / name, prepare=completed > 0, **extra)
            items.append(name)
            record(
                'latest_' + kind + '.json',
                {'path': name, 'step': solver.step_count, 'time': solver.time},
            )
            while kind == 'flow' and keep_saves and len(items) > keep_saves:
                old = out / items.pop(0)
                if old.is_symlink() or old.resolve().parent != out:
                    raise ValueError('Flow retirement escaped output directory')
                old.unlink()

    try:
        report('initialized')
        while True:
            current = status(solver)
            if current['mode'] == 'steady' and current['finished']:
                reason = current['stop_reason']
                break
            if current['mode'] == 'transient' and current['time'] >= current['end_time']:
                reason = 'end_time'
                break
            if (out / 'STOP').exists():
                reason = 'stop_file'
                break
            if max_steps and completed >= max_steps:
                reason = 'step_limit'
                break
            if deadline is not None and monotonic() >= deadline:
                reason = 'wall_time_limit'
                break
            if not advance(solver):
                reason = 'completed'
                break
            completed += 1
            if diagnostic_every and solver.step_count % diagnostic_every == 0:
                report('progress')
            archive()
        archive(final=True)
        report(reason)
    except Exception as exc:
        record(
            'failure.json',
            {
                'last_completed_status': status(solver),
                'error': str(exc),
                'error_type': type(exc).__name__,
                'note': 'No failed partial step was saved',
            },
        )
        raise
    summary = {
        'status': status(solver),
        'stop_reason': reason,
        'steps_this_run': completed,
        'precision': 'fp64' if next(iter(solver.q.values())).dtype.itemsize == 8 else 'fp32',
        'flows': flows,
        'checkpoints': checkpoints,
    }
    record('summary.json', summary)
    return summary


def model_options(args, data):
    """单卡和多设备共用的模型参数与初始值。"""
    if args.turbulence != 'none' and data.get('format') != settings_api.MULTIBLOCK_FORMAT:
        raise ValueError('--turbulence currently supports independent multiblock inputs only')
    if data.get('inflow') and args.turbulence in ('kw', 'sst', 'sst-legacy'):
        raise ValueError('Recycling requires a resolved wall or wall-model coupling')
    return settings_api.turbulence_setup(args.turbulence, args.k_init, args.omega_init, data)


def build_solver(args, *, settings=None):
    """串行 CLI 只在独立多块入口接受模型，程序化调用可直接装配 Solver。"""
    import numpy as np

    if args.config is None:
        raise ValueError(
            '--config and --mesh are required（checkpoint 重建重启走 --flow <checkpoint 目录>）'
        )
    raw = settings_api._load_config(args.config)
    turbulence, initial = model_options(args, raw)
    if settings is None:
        settings = runtime_backend.configure(raw, args.precision, device_index=args.device)
    from . import solver as solvers

    dtype = np.float64 if settings['precision'] == 'fp64' else np.float32
    solver = solvers.Solver(
        settings_api.assemble(args.config, args.mesh, dtype, args, data=raw),
        turbulence=turbulence,
        turbulence_initial=initial,
    )
    solver.settings = settings
    solver.input_config = raw
    if solver.assembly.kind == 'multiblock':
        from . import inflow as inlets

        spec = raw.get('inflow')
        mapping = solver.assembly.boundary_mapping
        if spec:
            mapping = {k: v for k, v in mapping.items() if k != spec.get('label')}
        solver.synthetic_inlet = inlets.attach_synthetic(solver, solver.mesh, mapping)
        solver.inflow_controller = inlets.attach(solver, raw)
    return solver


def initialize(solver, args):
    import numpy as np

    from . import io_flow

    groups = None
    if args.group_initial and not args.flow:
        model = solver.turbulence_mb
        if model is None or set(args.group_initial) != {model.name}:
            raise ValueError('--group-initial must name the model group')
        with np.load(args.group_initial[model.name]) as data:
            groups = {n: np.asarray(data[n], solver.dtype) for n in solver.geo}
    if args.flow:
        io_flow.restore(solver, args.flow, scheduled=True)
        if args.end_time is not None:
            solver.configuration.end_time = float(args.end_time)
    else:
        from . import inflow as inlets

        if args.initial:
            with np.load(args.initial) as z:
                fields = {n: np.asarray(z[n], solver.dtype) for n in z.files}
        else:
            fields = solver.assembly.uniform(args.uniform, args.perturb)
        solver.initialize(inlets.apply_startup(solver.inflow_controller, fields), groups=groups)
    return solver


def advance(solver):
    """与串行 CLI 同序。裸 step 只推进方程，控制器在完整接受步之间运行。"""
    if solver.synthetic_inlet is not None:
        from . import inflow as inlets

        solver.synthetic_inlet.update(inlets.inlet_target_time(solver))
    dt = solver.step()
    if dt and solver.inflow_controller is not None:
        solver.inflow_controller.update(solver.step_count)
    return dt


def controls(args, solver=None):
    data = getattr(solver, 'input_config', None)
    if data is None:
        data = settings_api._load_config(args.config) if args.config else {}
    return settings_api.output_controls(args, data)


def main(argv=None):
    args = arguments(argv)
    solver = initialize(build_solver(args), args)
    summary = run_to_directory(solver, args.output, **controls(args, solver))
    print(json.dumps(summary, indent=2, allow_nan=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
