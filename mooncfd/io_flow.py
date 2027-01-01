"""流场与重启文件的读写。"""

import json
import os
from dataclasses import asdict
from hashlib import file_digest
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from . import advance as stepping
from . import bc as boundary_ops
from . import config as settings_api
from . import exchange as exchanges
from . import inflow as inlets
from . import steady as implicit_ops
from . import variables as flow_vars

# A1 的 Native hydro flow 和带回收控制器的 SSPRK3 检查点。


FLOW = 'mooncfd-portable-conservative-flow-v1'


CHECKPOINT = 'mooncfd-state-groups-v1'


AUXILIARIES = ('pressure', 'sound_speed', 'viscosity')
NAMES = ('q_0_0', 'aux_0_primitive', *(f'aux_0_{name}' for name in AUXILIARIES))
METHOD_VERSIONS = {'SSPRK3': '1', 'BDF2_DPLUR': '2', settings_api.LUSGS_METHOD: '6'}


def canonical(data):
    return json.dumps(data, sort_keys=True, separators=(',', ':'), allow_nan=False)


def unique(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError('Duplicate JSON member')
    return obj


def read(path):
    return json.loads(path.read_text(encoding='utf-8'), object_pairs_hook=unique)


def digest(path):
    with path.open('rb') as stream:
        return file_digest(stream, 'sha256').hexdigest()


def physical_identity(r):
    regions = []
    for b in sorted(
        r.mesh['boundaries'],
        key=lambda x: 'xy'.index(x['face'][0]) * 2 + x['face'].endswith('high'),
    ):
        spec = r.cfg['boundary_mapping'][b['label']]
        params = spec.get('parameters', {}).copy()
        if 'state' in params:
            params['state'] = list(map(float, params['state']))
        regions.append(
            dict(
                face=b['face'],
                start=b['start'],
                stop=b['stop'],
                type=spec['type'],
                parameters=params,
            )
        )
    boundary = canonical(
        dict(
            corner_policy='compatible',
            kind='segmented-affine-compatible-v2',
            precedence='joint-solid-open-local',
            regions={r.block['name']: regions},
        )
    )
    return dict(
        mesh=None,
        physics=r.cfg['physics'],
        boundary=boundary,
        chart='native',
        groups={},
        variables=['rho', 'rhou', 'rhov', 'rhow', 'rhoE'],
    )


def provenance(r):
    cfg = r.cfg
    schemes = dict(
        parameters=[], viscous_end_order=1, weno_indicator_scale='none', fsp_slip_flux='legacy'
    )
    schemes.update(cfg['schemes'])
    flux = dict(kind='split', name=cfg['flux'], version='1', speed_scope=None)
    return dict(
        dt=cfg['dt'],
        epsilon=cfg['epsilon'],
        schemes=schemes,
        viscous=1,
        flux=flux,
        time_method=cfg['time_method'],
        method_parameters={},
        details=None,
        precision=r.settings['precision'],
    )


def identity(r):
    p = provenance(r)
    domain = dict(
        mesh=None,
        physics=r.cfg['physics'],
        boundary=physical_identity(r)['boundary'],
        cadence=r.cfg['state_check_every'],
        spacing=r.block['spacing_xyz'],
        dt=p['dt'],
        selection=p['schemes'],
        epsilon=p['epsilon'],
        frames=None,
        input_chart=None,
        viscous=1,
    )
    exact = r.step > 0 and r.stamp == r.time
    return dict(
        schema=CHECKPOINT,
        backend='jax',
        precision=p['precision'],
        domain=domain,
        device=dict(name=r.settings['device'], jax=r.settings['jax']),
        execution='full_batch',
        groups={},
        history=[],
        flux=p['flux'],
        spatial=dict(schemes=p['schemes'], viscous=1),
        method=dict(name=p['time_method'], parameters={}, version='1'),
        method_resources=[],
        restart=restart_marker(r.time) if exact else None,
    )


def prepared(r, prepare):
    if not r.valid:
        raise RuntimeError('Cannot archive an invalid solver state')
    if not prepare and r.loaded_aux is not None:
        return (r.state.q, *r.loaded_aux)
    values = stepping.auxiliaries(r.state, r.gas, r.plan, r.field)
    if prepare:
        r.state = settings_api.FlowState(values[0])
        r.stamp = r.time
        r.loaded_aux = None
    return values


def restart_marker(time):
    return dict(version=2, kind='mb_ssprk3_boundary', refresh_valid=True, refresh_time=time)


def flow_metadata(identity, members, provenance, time, step):
    return dict(
        schema=FLOW,
        identity=identity,
        time=time,
        step=step,
        members=members,
        provenance=provenance,
        history='fresh_on_load',
    )


def save_single_flow(r, path, *, prepare=True):
    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    q = np.asarray(prepared(r, prepare)[0])
    meta = flow_metadata(
        physical_identity(r), {'q_0_0': ['hydro', r.block['name']]}, provenance(r), r.time, r.step
    )
    staging = path.with_name(path.name + '.tmp')
    with staging.open('xb') as f:
        np.savez_compressed(f, q_0_0=q, __metadata__=np.asarray(canonical(meta)))
        f.flush()
        os.fsync(f.fileno())
    staging.rename(path)


def write_sidecar(c, staging):
    payload = c.state_payload()
    np.savez(staging / 'inflow.npz', **payload.pop('arrays'))
    (staging / 'inflow.json').write_text(canonical(payload) + '\n', encoding='utf-8')
    side = dict(
        present=True,
        owner='local',
        label=c.region_name,
        step=c.last_update_step,
        updates=c.updates,
        update_every=c.update_every,
        npz_sha256=digest(staging / 'inflow.npz'),
        json_sha256=digest(staging / 'inflow.json'),
    )
    return side


def read_sidecar(c, path, meta):
    side = meta.get('inflow') or {}
    if (
        not side.get('present')
        or side.get('label') != c.region_name
        or side.get('update_every') != c.update_every
        or side.get('npz_sha256') != digest(path / 'inflow.npz')
        or side.get('json_sha256') != digest(path / 'inflow.json')
    ):
        raise ValueError('Invalid inflow sidecar identity or digest')
    payload = read(path / 'inflow.json')
    with np.load(path / 'inflow.npz') as data:
        payload['arrays'] = dict(data)
    c.validate_payload(payload)
    if payload['scalars']['last_update_step'] > meta['step']:
        raise ValueError('Inflow update exceeds restart step')
    return payload


def save_single_checkpoint(r, path, *, prepare=True):
    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    arrays = dict(zip(NAMES, jax.device_get(prepared(r, prepare)), strict=True))
    if not all(np.isfinite(a).all() for a in arrays.values()):
        raise ValueError('Nonfinite checkpoint payload')
    staging = path.with_name(path.name + '.tmp')
    staging.mkdir()
    np.savez(staging / 'arrays.npz', **arrays)
    c = r.controller
    side = write_sidecar(c, staging)
    meta = dict(
        identity=identity(r),
        step=r.step,
        time=r.time,
        rebuild=None,
        inflow=side,
        order=[dict(group='hydro', blocks=[r.block['name']])],
        payload_sha256=digest(staging / 'arrays.npz'),
    )
    (staging / 'manifest.json').write_text(canonical(meta) + '\n', encoding='utf-8')
    staging.rename(path)


def validate_clock(r, meta):
    step, t = meta['step'], meta['time']
    if (
        type(step) is not int
        or step < 0
        or type(t) not in (int, float)
        or not np.isfinite(t)
        or t > r.cfg['end_time']
    ):
        raise ValueError('Invalid restart clock')


def validate_q(r, q):
    if q.shape != (5, *r.block['shape_zyx']) or q.dtype != r.dtype:
        raise ValueError('Hydro layout or precision differs')
    if (
        not np.isfinite(q).all()
        or np.min(q[0]) <= 0
        or np.min(q[4] - 0.5 * np.sum(q[1:4] ** 2, axis=0) / q[0]) <= 0
    ):
        raise ValueError('Nonphysical conservative state')


def load_checkpoint(r, path):
    meta = read(path / 'manifest.json')
    validate_clock(r, meta)
    ident = meta['identity']
    if (
        ident['schema'] != CHECKPOINT
        or ident['method']['name'] != 'SSPRK3'
        or ident['groups'] != {}
        or ident['domain']['physics'] != r.cfg['physics']
        or ident.get('precision', r.settings['precision']) != r.settings['precision']
        or meta['order'] != [dict(group='hydro', blocks=[r.block['name']])]
    ):
        raise ValueError('Incompatible A1 checkpoint')
    mark = ident.get('restart')
    exact = (
        meta['step'] > 0
        and mark
        and mark.get('version') == 2
        and mark.get('kind') == 'mb_ssprk3_boundary'
        and mark.get('refresh_valid')
    )
    if exact and mark['refresh_time'] != meta['time']:
        raise ValueError('Restart marker and clock differ')
    if (exact or 'payload_sha256' in meta) and digest(path / 'arrays.npz') != meta.get(
        'payload_sha256'
    ):
        raise ValueError('Checkpoint digest mismatch')
    c = r.controller
    payload = read_sidecar(c, path, meta)
    with np.load(path / 'arrays.npz') as data:
        q, p, *props = (data[k] for k in NAMES)
    validate_q(r, q)
    shape = q.shape[1:]
    if (
        p.shape != (5, *(n + 8 for n in shape))
        or any(a.shape != shape for a in props)
        or not all(a.dtype == r.dtype and np.isfinite(a).all() for a in [p, *props])
        or p[[0, 4]].min() <= 0
    ):
        raise ValueError('Invalid checkpoint auxiliary fields')
    c.restore_state(payload)
    r.field = jax.device_put(c.field.copy())
    if exact:
        r.loaded_aux = (p, *props)
        r.stamp = float(meta['time'])
    return q, meta


def restore_single(r, source):
    path = Path(source)
    if path.is_dir():
        q, meta = load_checkpoint(r, path)
    else:
        with np.load(path) as data:
            meta = json.loads(str(data['__metadata__'].item()), object_pairs_hook=unique)
            if (
                meta['schema'] != FLOW
                or meta['history'] != 'fresh_on_load'
                or meta['members'] != {'q_0_0': ['hydro', r.block['name']]}
            ):
                raise ValueError('Incompatible flow layout')
            validate_clock(r, meta)
            q = data['q_0_0'].astype(r.dtype, copy=False)
            validate_q(r, q)
    state = settings_api.FlowState(jax.device_put(q))
    if r.stamp is None:
        state = settings_api.FlowState(stepping.auxiliaries(state, r.gas, r.plan, r.field)[0])
    r.state, r.time, r.step = state, float(meta['time']), meta['step']
    r.valid = True


# 主场、输运组与方法历史的 flow 和 checkpoint。
def identities(s):
    cfg = s.configuration
    bc = s.assembly.boundary
    opt = s.options
    gas = asdict(cfg.physics)
    schemes = asdict(cfg.schemes)
    if s.direct:
        boundary = dict(
            type='assigned', periodic=bc.periodic, regions=[asdict(r) for r in bc.regions]
        )
        mesh = dict(grid=asdict(cfg.grid), periodic=bc.periodic)
        domain = dict(
            configuration=asdict(cfg), geometry=dict(periodic=bc.periodic), boundary=boundary
        )
    else:
        boundary = bc.identity
        mesh = None
        domain = dict(
            mesh=None,
            physics=gas,
            selection=schemes,
            spacing=next(iter(s.mesh.blocks.values())).spacing,
            dt=cfg.dt,
            cadence=cfg.state_check_every,
            boundary=boundary,
            input_chart=None,
            frames=None,
        )
    domain.update(viscous=opt['viscous'], epsilon=opt['epsilon'])
    physical = dict(
        mesh=mesh,
        physics=gas,
        boundary=boundary,
        chart='single_cartesian' if s.direct else 'native',
        groups={} if s.model is None else s.model.identity(),
        variables=['rho', 'rhou', 'rhov', 'rhow', 'rhoE'],
    )
    source = dict(
        flux=(
            dict(name=opt['flux'], version='1', kind='complete_reference_state')
            if opt['flux'] == 'REFERENCE_LF'
            else dict(
                name=opt['flux'],
                version='1',
                kind='split',
                speed_scope='all_bound_blocks_including_halos_per_direction_rhs'
                if opt['flux'] == 'LF'
                else None,
            )
        ),
        schemes=schemes,
        epsilon=opt['epsilon'],
        viscous=opt['viscous'],
        time_method=opt['time_method'],
        method_parameters=opt['method_parameters'],
        dt=cfg.dt,
        details=None,
        precision='fp64' if s.dtype == np.float64 else 'fp32',
    )
    return physical, domain, source


def group_names(s):
    return ['hydro'] if s.model is None else ['hydro', s.model.name]


def _prepare_archive(s, prepare):
    if not s.valid:
        raise RuntimeError('Cannot archive an invalid solver state')
    if prepare:
        if s.direct:
            s.q = boundary_ops.prepare_into(s, s.q)
        else:
            s.refresh(s.time)
            s.stamp = s.time
    groups = {'hydro': s.q}
    if s.model is not None:
        groups[s.model.name] = s.model.group_q
    return {key: {n: fields[n] for n in s.geo} for key, fields in groups.items()}


def save_flow(s, path, *, provenance=None, prepare=True):
    groups = _prepare_archive(s, prepare)
    phys, _, source = identities(s)
    source['details'] = provenance
    return write_flow_fields(
        path, groups, time=s.time, step=s.step_count, identity=phys, provenance=source
    )


def write_flow_fields(path, groups, *, time, step, identity, provenance=None, compress=True):
    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    data, members = {}, {}
    for i, (name, fields) in enumerate(groups.items()):
        for j, (block, field) in enumerate(fields.items()):
            key = f'q_{i}_{j}'
            data[key] = np.asarray(field)
            members[key] = [name, block]
    meta = flow_metadata(identity, members, provenance, float(time), int(step))
    tmp = path.with_name(path.name + '.tmp')
    with tmp.open('xb') as stream:
        save = np.savez_compressed if compress else np.savez
        save(stream, **data, __metadata__=np.asarray(canonical(meta)))
        stream.flush()
        os.fsync(stream.fileno())
    if path.exists():
        raise FileExistsError(path)
    return tmp.rename(path)


def checkpoint_order(s, names):
    return [dict(group=name, blocks=list(names)) for name in group_names(s)]


def method_resources(method, startup, steady):
    if method == 'BDF2_DPLUR':
        return [dict(name='previous_dt', shape=[0 if startup else 1])]
    if method == settings_api.LUSGS_METHOD:
        return [dict(name=k, shape=list(v.shape)) for k, v in steady.persistent.items()]
    return []


def checkpoint_identity(s, method, startup, exact, *, device, version):
    physical, domain, source = identities(s)
    mark = exact and method == 'SSPRK3' and not s.direct and s.step_count > 0 and s.stamp == s.time
    return dict(
        schema=CHECKPOINT,
        domain=domain,
        backend='jax',
        precision=source['precision'],
        device=device,
        flux=source['flux'],
        spatial=dict(schemes=source['schemes'], viscous=source['viscous']),
        execution='full_batch',
        groups=physical['groups'],
        method=dict(
            name=method,
            version=version,
            parameters=source['method_parameters'],
        ),
        history=['previous'] if method == 'BDF2_DPLUR' else [],
        restart=restart_marker(s.time) if mark else None,
        method_resources=method_resources(method, startup, s.steady),
    )


def window_state(driver):
    return np.asarray(
        [
            -1 if driver.window is None else driver.window,
            driver.window_residual,
            driver.window_backtracks,
        ],
        np.float64,
    )


def save_checkpoint(s, path, *, prepare=True, exact=False):
    groups = _prepare_archive(s, prepare)
    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    data = {
        f'q_{i}_{j}': np.asarray(array)
        for i, fields in enumerate(groups.values())
        for j, array in enumerate(fields.values())
    }
    for i, n in enumerate(s.geo):
        data[f'aux_{i}_primitive'] = np.asarray(s.p[n])
        g = s.assembly.geometry[n].grid
        values = (
            s.loaded_properties[n]
            if s.loaded_properties is not None
            else flow_vars.properties(s.p[n][(slice(None), *g.interior)], s.gas)
        )
        for label, v in zip(AUXILIARIES, values):
            data[f'aux_{i}_{label}'] = np.asarray(v)
    method = settings_api.canonical_method(s.options['time_method'])
    startup = False
    if method == 'BDF2_DPLUR':
        driver = s.bdf2
        startup = driver is None or not driver.previous_dt > 0
        if not startup:
            for j, n in enumerate(s.geo):
                data[f'h_hydro_{j}'] = np.asarray(
                    driver.previous if s.direct else driver.previous[n]
                )
                if s.model is not None:
                    groups = driver.previous_groups
                    data[f'h_group_{j}'] = np.asarray(groups if s.direct else groups[n])
            data['method_prev_dt'] = np.asarray([driver.previous_dt], s.dtype)
    if method == settings_api.LUSGS_METHOD:
        if s.steady is None:
            s.steady = implicit_ops.SteadySolver(s)
        if not s.steady.initialized:
            s.steady.initialize()
        driver = s.steady
        for i, value in enumerate(driver.persistent.values()):
            data[f'method_{i}'] = np.asarray(value)
        data['window_state'] = window_state(driver)
    if not all(np.isfinite(a).all() for a in data.values()):
        raise ValueError('Nonfinite checkpoint payload')
    device = dict(name=next(iter(s.q.values())).device.device_kind, jax=jax.__version__)
    identity = checkpoint_identity(
        s, method, startup, exact, device=device, version=METHOD_VERSIONS.get(method, '1')
    )
    tmp = path.with_name(path.name + '.tmp')
    tmp.mkdir(parents=True)
    np.savez(tmp / 'arrays.npz', **data)
    manifest = dict(
        identity=identity,
        step=s.step_count,
        time=s.time,
        rebuild=None,
        order=checkpoint_order(s, s.geo),
        payload_sha256=digest(tmp / 'arrays.npz'),
    )
    if s.inflow_controller is not None:
        manifest['inflow'] = write_sidecar(s.inflow_controller.inflow, tmp)
    if startup:
        manifest['bdf2_startup'] = True
    (tmp / 'manifest.json').write_text(canonical(manifest) + '\n', encoding='utf8')
    return tmp.rename(path)


def read_flow(path):
    with np.load(path, allow_pickle=False) as data:
        meta = json.loads(str(data['__metadata__'].item()), object_pairs_hook=unique)
        fields = {}
        for key, (group, name) in meta['members'].items():
            fields.setdefault(group, {})[name] = data[key]
    return fields, meta


def _install_flow(s, q, groups, time, *, loaded):
    if s.synthetic_inlet is not None:
        s.synthetic_inlet.update(time)
    s.q = boundary_ops.prepare_into(s, q, time=time)
    if s.model is not None:
        s.model.initialize(groups, loaded=loaded)
    if not s.direct:
        s.q = s.exchange(s.publication, s.q)
    s.stamp = None
    s.steady = s.bdf2 = None


def load_flow(s, path, *, time=None, step=None, startup=None):
    if Path(path).is_dir():
        raise NotImplementedError('Directory snapshots are not portable flows')
    fields, meta = read_flow(path)
    if set(fields) != set(group_names(s)):
        raise ValueError('Flow state group names differ')
    t = meta['time'] if time is None else time
    count = meta['step'] if step is None else step
    if not s.direct and s.mode == 'transient' and t > s.configuration.end_time:
        raise ValueError('Flow time exceeds end_time')
    q = {
        n: jnp.broadcast_to(jnp.asarray(fields['hydro'][n], s.dtype), geo.grid.conservative_shape)
        for n, geo in s.assembly.geometry.items()
    }
    if startup is not None and not s.direct and int(count) == 0:
        q = inlets.apply_startup(startup, q, conservative=True)
    groups = fields[s.model.name] if s.model is not None else None
    _install_flow(s, q, groups, t, loaded=True)
    s.time, s.step_count = float(t), int(count)
    s.valid = True
    return s


def restore(s, path, *, scheduled=False):
    path = Path(path)
    if path.is_dir():
        return restore_checkpoint(s, path, scheduled=scheduled)
    return load_flow(s, path, startup=s.inflow_controller)


def restore_checkpoint(s, path, *, scheduled=False):
    path = Path(path)
    for _ in range(6):
        if (path / 'manifest.json').is_file():
            break
        path = path / 'solver'
    else:
        raise ValueError('No supported conservative checkpoint manifest')
    meta = read(path / 'manifest.json')
    t = meta['time']
    step = meta['step']
    if meta.get('inflow') and s.inflow_controller is None:
        raise ValueError('Checkpoint requires a recycling controller')
    if s.inflow_controller is not None:
        controller = s.inflow_controller.inflow
        sidecar = read_sidecar(controller, path, meta)
        if scheduled:
            # CLI 接受步的更新节律。非零步 flow 会重开统计，不能假定从 0 累计。
            last = sidecar['scalars']['last_update_step']
            count = sidecar['scalars']['updates']
            every = controller.update_every
            if (
                last != meta['inflow']['step']
                or count != meta['inflow']['updates']
                or (last > 0 and (last != step // every * every or count > last // every))
            ):
                raise ValueError(
                    'Checkpoint inflow update counter or step disagrees with CLI schedule'
                )
    if meta['order'] != checkpoint_order(s, s.geo):
        raise ValueError('Checkpoint group/block layout differs')
    if type(step) is not int or step < 0 or type(t) not in (int, float) or not np.isfinite(t):
        raise ValueError('Invalid checkpoint clock')
    identity = meta.get('identity') or {}
    marker = identity.get('restart') or {}
    method = settings_api.canonical_method((identity.get('method') or {}).get('name', ''))
    target = settings_api.canonical_method(s.options['time_method'])
    cross = bool(method) and method != target
    if cross:
        if s.mode != 'transient' or {method, target} != {'SSPRK3', 'BDF2_DPLUR'}:
            raise ValueError(
                f'Checkpoint method {method} does not match solver method {target} ({s.mode}); refusing'
            )
        import warnings

        warnings.warn(
            f'Restoring {method} checkpoint into {target} solver: accepted state only, '
            'method history discarded (fresh start)',
            RuntimeWarning,
        )
    exact = (
        not s.direct
        and not cross
        and s.mode == 'transient'
        and step > 0
        and method == 'SSPRK3'
        and marker.get('version') == 2
        and marker.get('kind') == 'mb_ssprk3_boundary'
        and marker.get('refresh_valid')
    )
    if exact and (
        float(marker.get('refresh_time', -1)) != t
        or (identity.get('groups') or {}) != ({} if s.model is None else s.model.identity())
        or (identity.get('domain') or {}).get('physics') != asdict(s.configuration.physics)
        or meta.get('payload_sha256') != digest(path / 'arrays.npz')
    ):
        raise ValueError('Checkpoint restart marker, digest or physics differs')
    history = target == 'BDF2_DPLUR' and not cross and not meta.get('bdf2_startup')
    with np.load(path / 'arrays.npz', allow_pickle=False) as archive:
        z = dict(archive)
    if s.dtype == np.float32 and any(
        value.dtype == np.float64
        for key, value in z.items()
        if key.startswith(('q_', 'aux_', 'method_', 'group_', 'h_hydro_', 'h_group_'))
    ):
        raise ValueError('Cross-precision checkpoint: FP64 state arrays into FP32 solver')
    required = set()
    for j in range(len(s.geo)):
        required.update(f'q_{i}_{j}' for i in range(len(meta['order'])))
        required.update(f'aux_{j}_{k}' for k in ('primitive', *AUXILIARIES))
        if history:
            required.update(('method_prev_dt', f'h_hydro_{j}'))
            if s.model is not None:
                required.add(f'h_group_{j}')
    if target == settings_api.LUSGS_METHOD:
        required.add('window_state')
        required.update(f'method_{i}' for i in range(4 if s.model is None else 6))
    absent = sorted(required - z.keys())
    if absent:
        raise ValueError(
            'Checkpoint payload is missing required entries '
            + ', '.join(absent)
            + '; refusing to restore (incomplete archive)'
        )
    for key, value in z.items():
        if not np.isfinite(value).all():
            raise ValueError(f'Checkpoint entry {key} contains non-finite values; refusing')
    for i, geo in enumerate(s.assembly.geometry.values()):
        g = geo.grid
        field = z[f'q_0_{i}']
        if field.ndim != 4 or field.shape[0] != 5 or field[0].min() <= 0 or field[4].min() <= 0:
            raise ValueError(f'Invalid hydro shape, density or energy in q_0_{i}')
        for k in ('primitive', *AUXILIARIES):
            key = f'aux_{i}_{k}'
            if z[key].shape != (g.primitive_shape if k == 'primitive' else g.shape):
                raise ValueError('Checkpoint layout differs: ' + key)
    if history:
        dt = z['method_prev_dt']
        if dt.shape != (1,) or dt[0] <= 0:
            raise ValueError(
                'Checkpoint (BDF2_DPLUR) method_prev_dt must be a finite positive (1,) array; refusing'
            )

    steady = bdf2 = None
    if history:
        bdf2 = implicit_ops.BDF2DPLUR(s)
    if target == settings_api.LUSGS_METHOD:
        steady = implicit_ops.SteadySolver(s)

    # 预检通过才开始提交。此后校验或赋值失败，求解器失效并禁存。
    s.valid = False
    if s.inflow_controller is not None:
        s.inflow_controller.restore_state(sidecar)
    s.stamp = None
    q, p, groups = {}, {}, {}
    for i, n in enumerate(s.geo):
        # FP64 参考树在设备物理校验阶段拒绝单精度状态，目标失效。
        if s.dtype == np.float64 and (
            z[f'q_0_{i}'].dtype == np.float32 or z[f'aux_{i}_primitive'].dtype == np.float32
        ):
            raise exchanges.InvalidStateError(
                'Cross-precision checkpoint: FP32 state arrays into FP64 solver'
            )
        q[n] = jnp.asarray(z[f'q_0_{i}'], s.dtype)
        p[n] = jnp.asarray(z[f'aux_{i}_primitive'], s.dtype)
        if not bool(boundary_ops.check(q[n], p[n], s.gas)):
            raise exchanges.InvalidStateError('Nonphysical checkpoint')

    def install(field, n, group=False):
        grid = s.assembly.geometry[n].grid
        shape = (len(s.model.variables), *grid.shape) if group else grid.conservative_shape
        return jnp.broadcast_to(jnp.asarray(field, s.dtype), shape)

    for i, n in enumerate(s.geo):
        q[n] = install(q[n], n)
        if s.model is not None:
            groups[n] = install(z[f'q_1_{i}'], n, group=True)
    if bdf2 is not None:

        def previous(prefix):
            items = {
                n: install(z[f'h_{prefix}_{j}'], n, prefix == 'group') for j, n in enumerate(s.geo)
            }
            return items['block'] if s.direct else items

        bdf2.previous = previous('hydro')
        if s.model is not None:
            bdf2.previous_groups = previous('group')
        bdf2.previous_dt = float(dt[0])
    if steady is not None:
        for i, value in enumerate(steady.persistent.values()):
            value[...] = z[f'method_{i}']
        window = z['window_state']
        steady.window = None if window[0] < 0 else int(window[0])
        steady.window_residual = float(window[1])
        steady.window_backtracks = int(window[2])
        if not steady.parameters['cfl_adapt']:
            steady.persistent['cfl'][0] = steady.parameters['cfl']
        steady.initialized = True
    s.q, s.p = q, p
    s.steady, s.bdf2 = steady, bdf2
    if s.model is not None:
        s.model.group_q = groups
    s.stamp = float(t) if exact else None
    s.time = float(t)
    if cross:
        if t > s.configuration.end_time:
            raise ValueError('Flow time exceeds end_time')
        _install_flow(s, q, groups, t, loaded=False)
    else:
        s.loaded_properties = {
            n: tuple(z[f'aux_{i}_{k}'].astype(s.dtype, copy=False) for k in AUXILIARIES)
            for i, n in enumerate(s.geo)
        }
    s.step_count = step
    s.valid = True
    return s
