"""单进程多设备求解。--flow / --resume 接受全局 flow 文件或分片 checkpoint 目录。"""

import json
from pathlib import Path

import numpy as np

from . import backend as runtime_backend
from . import config as settings_api
from . import run as run_cli


def arguments(argv=None):
    p = run_cli._parser(__doc__, require_inputs=True)
    p.add_argument("--devices", type=int, required=True, help="本次使用的设备数")
    p.add_argument("--backend", choices=("gpu", "cpu"), default="gpu")
    p.add_argument("--device-indices", type=int, nargs="+", help="按逻辑 rank 排列的可见设备下标")
    p.add_argument("--sample-block", help="回收采样块，缺省为入口块")
    assignment = p.add_mutually_exclusive_group()
    assignment.add_argument("--block-mapping", type=Path, help="块名到逻辑 rank 的 JSON 映射")
    assignment.add_argument("--assignment", choices=("weighted", "round_robin"), default="weighted")
    return run_cli._parse(p, argv)


def initialize(args, raw):
    turbulence, initial = run_cli.model_options(args, raw)
    groups = None
    if args.group_initial and not args.flow:
        spec = settings_api.groups_entry(args.turbulence)
        if spec is None or set(args.group_initial) != {spec["name"]}:
            raise ValueError("--group-initial must name the model group")
        groups = args.group_initial[spec["name"]]
    mapping = (
        settings_api.read_mapping(args.block_mapping) if args.block_mapping is not None else None
    )
    # 与 config.configuration 的命令行覆盖范围相同，其余构造参数由配置文件决定。
    config = raw.copy()
    for key in ("mode", "end_time", *settings_api.STEADY_KEYS):
        value = getattr(args, key)
        if value is not None:
            config[key] = value
    indices = range(args.devices) if args.device_indices is None else args.device_indices
    settings = runtime_backend.configure(
        config, args.precision, backend=args.backend, device_indices=indices
    )
    from . import distributed as multi_device

    return multi_device.initialize(
        config,
        args.mesh,
        args.devices,
        backend=args.backend,
        indices=args.device_indices,
        mapping=mapping,
        method=args.assignment,
        dtype=np.float64 if settings["precision"] == "fp64" else np.float32,
        turbulence=turbulence,
        turbulence_initial=initial,
        groups=groups,
        sample_block=args.sample_block,
        initial=args.initial,
        uniform=args.uniform,
        amplitude=args.perturb if args.uniform is not None else 0.0,
        restart=args.flow,
        scheduled=True,
    )


def diagnostics(solver):
    return {**run_cli.status(solver), "rho_min": solver.minimum_density()}


def main(argv=None):
    args = arguments(argv)
    raw = settings_api._load_config(args.config)
    solver = initialize(args, raw)
    from . import distributed_io

    summary = run_cli.run_to_directory(
        solver, args.output, distributed_io, diagnostics, **settings_api.output_controls(args, raw)
    )
    print(json.dumps(summary, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
