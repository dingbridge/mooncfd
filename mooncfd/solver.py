"""单卡求解器及其状态管理。"""

from dataclasses import asdict

import jax
import jax.numpy as jnp
import numpy as np

from . import advance as stepping
from . import bc as boundary_ops
from . import bc_plan
from . import config as settings_api
from . import exchange as exchanges
from . import flux as flux_ops
from . import grid as mesh_grid
from . import inflow as inlets
from . import steady as implicit_ops
from . import turbulence as turbulence_ops
from . import variables as flow_vars
from . import viscous as viscous_ops


# 单卡求解器。
class Solver:
    bind_inlet_field = boundary_ops.bind_inlet_field
    exchange = exchanges.exchange
    add_counts = flux_ops.add_counts
    refresh = boundary_ops.refresh
    apply_boundary = boundary_ops.apply_boundary
    prepare_into = boundary_ops.prepare_into

    def __init__(self, assembly, *, shared_faces=True, turbulence=None, turbulence_initial=None):
        self.assembly = assembly
        cfg = self.configuration = assembly.configuration
        self.options = opt = assembly.options
        self.direct = assembly.kind == 'single'
        if self.direct and assembly.geometry['block'].grid != cfg.grid:
            raise ValueError('Configuration and geometry grid must match')
        self.mode = opt['mode']
        self.steady_controls = {
            name: opt[name] for name in ('cfl', 'steady_max_steps', 'steady_rtol', 'steady_atol')
        }
        self.flux_mach_ref = opt['flux_mach_ref']
        self.shock_transverse_hll = opt['shock_transverse_hll']
        self.dtype = next(iter(assembly.geometry.values())).data.dtype.type
        self.gas = boundary_ops.device(
            settings_api.physics(
                dict(physics=asdict(cfg.physics), epsilon=opt['epsilon']), self.dtype
            ),
            self.dtype,
        )
        self.characteristic = cfg.schemes.characteristic
        self.is_interface = opt['flux'] in settings_api.INTERFACE_FLUXES
        self.spec, thresholds = flux_ops.flux_spec(opt['flux'], cfg.schemes)
        self.mach_ref = self.dtype(
            cfg.physics.mach if self.flux_mach_ref is None else self.flux_mach_ref
        )
        self.counts = jnp.zeros(2, jnp.uint32)
        self.counts_high = jnp.zeros_like(self.counts)
        self.metrics = {}
        self.interface_curved = self.is_interface and not all(
            mesh_grid.is_tensor_product(b.coordinates, b.grid)
            for b in assembly.topology.blocks.values()
        )
        self._computing = False
        self.geo = {}
        self.vg = {}
        self.bc = {}
        self.q = {}
        self.p = {}
        self.mass = {}
        bc = assembly.boundary
        self.merged = False
        self.deferred = opt['deferred_faces']
        self.shared = bool(shared_faces and not self.deferred)
        self.donor_checks = opt['donor_checks']
        self.mesh = mesh = assembly.topology
        if self.direct:
            nodes = {}
            edges = {}
            regions = bc.regions
        else:
            nodes = bc_plan.node_plans(bc, assembly.geometry)
            edges = bc_plan.edge_plans(bc, assembly.geometry)
            regions = tuple(r for rows in bc.regions.values() for r in rows)
            core = {n: b.grid.shape for n, b in mesh.blocks.items()}
            padded = {n: b.grid.padded_shape for n, b in mesh.blocks.items()}
            self.publication = exchanges.CopyPlan(mesh.ownership.publications, core)
            self.halo = exchanges.CopyPlan(mesh.halo_plan.routes, padded)
            merged = exchanges.merge_owners(bc.physical_owners) if opt['publish_merge'] else None
            self.merged = merged is not None
            self.owners = [
                exchanges.CopyPlan(r, core)
                for r in ([merged] if self.merged else bc.physical_owners)
            ]
            # 下标和面数仍为动态实参，各阶段复用设备值。
            self._open_ranges = jax.device_put(
                tuple(
                    (np.int32(i), np.int32(6 if self.merged else 1))
                    for i in range(len(self.owners))
                )
            )
            self._riemann_options = None
            if exchanges.halo_exterior_merge_blocker(mesh.halo_plan.routes, bc.routes):
                self.shell = (self.halo, exchanges.CopyPlan(bc.routes, padded))
            else:
                self.shell = (exchanges.CopyPlan((*mesh.halo_plan.routes, *bc.routes), padded),)
            self.face_plans = tuple(
                exchanges.CopyPlan(
                    exchanges.build_face_routes(mesh, i, interior_publisher=self.is_interface),
                    {n: exchanges.face_shape(b.grid, i)[1:] for n, b in mesh.blocks.items()},
                    split=not self.is_interface and self.spec.flux != 'REFERENCE_LF',
                )
                for i in range(3)
            )
        self.conservative_open = bc_plan.conservative_open(regions)
        for name, g in assembly.geometry.items():
            self.metrics[name] = tuple(
                (
                    boundary_ops.device(flux_ops.geometry(g, i, self.interface_curved), self.dtype)
                    if self.is_interface
                    else None
                )
                for i in range(3)
            )
            interior = g.grid.interior
            # 界面通量读取面度量，参考态通量读取保守 curl 表。普通节点面积
            # 仅在有消费者时上传，未用的动态叶由 JIT 剔除。
            area = g.area_vectors
            if (
                not (self.is_interface or self.spec.flux == 'REFERENCE_LF')
                or self.spec.hybrid
                or self.mode == 'steady'
                or opt['time_method'] == 'BDF2_DPLUR'
                or turbulence not in (None, 'none')
            ):
                area = boundary_ops.device(area, self.dtype)
            self.geo[name] = mesh_grid.DeviceGeometry(
                area,
                boundary_ops.device(g.inverse_jacobian[interior], self.dtype),
                g.jacobian[interior],
                boundary_ops.device(np.array(g.spacing), self.dtype),
            )
            self.bc[name] = boundary_ops.Physical(
                name,
                g,
                bc,
                cfg.physics,
                self.conservative_open,
                nodes.get(name),
                edges.get(name),
            )
            if self.spec.flux == 'REFERENCE_LF':
                if g.conservative is None:
                    raise ValueError('Reference-state flux requires conservative curl geometry')
                h = g.grid.halo
                jac = boundary_ops.device(flow_vars.trim(g.jacobian, h), self.dtype)
                ref = tuple(
                    (
                        boundary_ops.device(flow_vars.trim(g.conservative.area[i], h), self.dtype),
                        jac,
                        boundary_ops.device(g.conservative.faces[i], self.dtype),
                    )
                    for i in range(3)
                )
                b = self.bc[name]
                b.plan = b.plan._replace(reference=ref)
            if self.spec.hybrid:
                b = self.bc[name]
                b.plan = b.plan._replace(sensor=flux_ops.build(self, name, *thresholds))
            self.vg[name] = (
                viscous_ops.viscous_plan(
                    g,
                    bc,
                    name,
                    self.bc[name].regions,
                    cfg.schemes.viscous_end_order,
                    cfg.schemes.viscous,
                )
                if opt['viscous']
                else None
            )
        self.local = (
            boundary_ops.local_routes(self) if not self.direct and len(self.geo) == 1 else None
        )
        self.stamp = None
        self.loaded_properties = None
        self.valid = False
        self.time = 0.0
        self.step_count = 0
        self.synthetic_inlet = None
        self.inflow_controller = None
        self.model = None
        if turbulence is not None and turbulence != 'none':
            self.model = turbulence_ops.Coupling(self, turbulence, turbulence_initial)
        self.turbulence_mb = None if self.direct else self.model
        self.steady = self.bdf2 = None

    def initialize(self, fields, *, time=0.0, step=0, groups=None):
        if set(fields) != set(self.geo):
            raise ValueError('Initial fields must match blocks')
        self.valid = False
        self.loaded_properties = None
        self.steady = self.bdf2 = None
        self.time = float(time)
        self.step_count = int(step)
        self.stamp = None
        if self.direct:
            b = self.bc['block']
            q, p, error = boundary_ops.initial_direct(
                jnp.asarray(fields['block'], self.dtype), b.plan, b.at_time(time), self.gas
            )
            boundary_ops.verify(error, b)
            if not bool(boundary_ops.check(q, p, self.gas)):
                raise exchanges.InvalidStateError('Invalid initial state')
            self.q = {'block': q}
            self.p = {'block': p}
        else:
            self.q = {
                n: boundary_ops.to_q(jnp.asarray(v, self.dtype), self.gas)
                for n, v in fields.items()
            }
            self.refresh(time)
        if self.model is not None:
            self.model.initialize(groups)
        self.valid = True
        return self

    def interface_fallbacks(self):
        return (int(self.counts_high[0]) << 32) + int(self.counts[0])

    def interface_triggers(self):
        return (int(self.counts_high[1]) << 32) + int(self.counts[1])

    def compute_rhs(self, q=None, *, time=None, groups=None, frozen_marks=None):
        time = self.time if time is None else time
        if self.direct:
            b = self.bc['block']
            rhs, p, mass, error, self.eval_q, marks = stepping.direct_rhs(
                (self.q if q is None else q)['block'],
                self.geo['block'],
                self.vg['block'] if self.model is None else None,
                self.gas,
                b.plan,
                b.at_time(time),
                self.spec,
                frozen_marks,
            )
            boundary_ops.verify(error, b)
            self.p = {'block': p}
            self.loaded_properties = None
            self.mass = {'block': mass}
            self.marks = {'block': marks}
            if self.model is not None:
                return self.model.evaluate({'block': rhs}, {'block': self.eval_q}, groups)
            return {'block': rhs}
        if self._computing:
            raise RuntimeError('Reentrant multiblock RHS')
        self._computing = True
        try:
            if q is not None:
                self.q = dict(q)
                self.stamp = None
            return stepping.multiblock_rhs(self, time, groups)
        except Exception:
            self.valid = False
            raise

        finally:
            self._computing = False

    def step_args(self, dt, check_state):
        (n,) = self.q
        q0 = self.q[n]
        b = self.bc[n]
        if self.local is not None:
            self.refresh(self.time)
        if not b.providers:
            b.at_time(self.time)  # 检查入口绑定，阶段内复用 plan.faces.field。
            fields = (None, None)
        elif self.local is not None:
            fields = (None, jnp.stack([b.at_time(self.time + c * dt) for _, c in stepping.STAGES]))
        else:
            frames = [
                (b.at_time(self.time + a * dt), b.at_time(self.time + c * dt))
                for a, c in stepping.STAGES
            ]
            fields = tuple(jnp.stack(group) for group in zip(*frames))
        if not hasattr(self, '_check_flags'):
            self._check_flags = jax.device_put((np.bool_(False), np.bool_(True)))
        prepared = self.p[n] if self.local is not None or self.spec.hybrid else None
        if jax.default_backend() == 'gpu':
            # 带锁页主机输出的 JIT 会固定其余输出的设备。首步也沿用各输入
            # 的当前设备，避免第二步因放置属性变化再次编译整步。
            if isinstance(q0, jax.Array) and not q0.committed:
                q0 = jax.device_put(q0, q0.sharding)
            if isinstance(prepared, jax.Array) and not prepared.committed:
                prepared = jax.device_put(prepared, prepared.sharding)
        return (
            q0,
            self.geo[n],
            self.vg[n],
            self.gas,
            b.plan,
            fields,
            stepping.stage_inputs(self, dt)[0],
            self._check_flags[bool(check_state)],
            self.spec,
            self.local,
            prepared,
        )

    def step(self):
        if not self.valid:
            raise RuntimeError('solver is invalid; reinitialize or restart')
        if self.mode == 'steady':
            try:
                self.loaded_properties = None
                if self.steady is None:
                    self.steady = implicit_ops.SteadySolver(self)
                return self.steady.step()
            except Exception:
                self.valid = False
                raise
        dt = min(self.configuration.dt, self.configuration.end_time - self.time)
        if dt <= 0:
            return 0.0
        every = self.configuration.state_check_every
        check_state = bool(every and (self.step_count + 1) % every == 0)
        try:
            self.loaded_properties = None
            if self.options['time_method'] == 'BDF2_DPLUR':
                if self.bdf2 is None:
                    self.bdf2 = implicit_ops.BDF2DPLUR(self)
                self.bdf2.step(dt)
                if self.direct and check_state:
                    if not bool(boundary_ops.check(self.q['block'], self.p['block'], self.gas)):
                        raise exchanges.InvalidStateError('Invalid accepted state')
                    if self.model is not None:
                        self.model.validate()
                return dt
            if self.options['mode'] != 'transient' or self.options['time_method'] != 'SSPRK3':
                raise KeyError(self.options['time_method'])
            flag = 0
            if self.model is not None:
                advance_model(self.model, dt, check_state)
            elif self.direct or self.local is not None:
                (n,) = self.q
                inputs = self.step_args(dt, check_state)
                # 旧面快照在下一次 RHS 不再参与推进。外部仍持有的快照保持有效。
                self.mass = {}
                q, p, mass, error, num = stepping.whole_step(*inputs)
                if self.is_interface:
                    self.add_counts(num)
                self.q = {n: q}
                self.p = {n: p}
                self.mass = {n: mass}
                flag = int(error)
                if flag != 128:
                    boundary_ops.verify(flag, self.bc[n])
                if not self.direct:
                    self.stamp = self.time + dt
            else:
                q0 = self.q
                step_size, coefficients = stepping.stage_inputs(self, dt)
                for (f, end), coeff in zip(stepping.STAGES, coefficients):
                    rhs = self.compute_rhs(time=self.time + f * dt)
                    self.q = {
                        n: stepping.update(
                            q0[n],
                            q0[n] if f == 0 else q,
                            rhs[n],
                            step_size,
                            coeff,
                            True,
                        )
                        for n, q in self.q.items()
                    }
                    del rhs
                    self.stamp = None
                    self.refresh(self.time + end * dt, consume=True)
                    self.stamp = self.time + end * dt
            self.time += dt
            self.step_count += 1
            boundary_ops.verify(flag)
            if (
                check_state
                and self.model is None
                and len(self.q) > 1
                and not all(
                    jax.device_get(
                        [boundary_ops.check(q, self.p[n], self.gas) for n, q in self.q.items()]
                    )
                )
            ):
                raise exchanges.InvalidStateError('Invalid accepted state')
            return dt
        except Exception:
            self.valid = False
            raise


# 单块主机调度。
class Runner:
    def __init__(self, cfg, mesh_path, settings):
        self.cfg, self.settings = cfg, settings
        self.dtype = np.float64 if settings['precision'] == 'fp64' else np.float32
        self.mesh, xyz = settings_api.read_mesh(mesh_path)
        (self.block,) = self.mesh['blocks']
        geo, periodic = mesh_grid.geometry(self.mesh, xyz, self.dtype)
        vg = viscous_ops.viscous_geometry(xyz, self.block['spacing_xyz'], self.dtype)
        plan, y = mesh_grid.inlet_plan(self.mesh, xyz, cfg, periodic, self.dtype)
        self.controller = inlets.Recycling(cfg, plan, y)
        self.time, self.step, self.stamp = 0.0, 0, None
        self.valid = False
        self.loaded_aux = None
        self.geo, self.vg, self.gas, self.plan, self.field = jax.block_until_ready(
            jax.device_put(
                (geo, vg, settings_api.physics(cfg, self.dtype), plan, self.controller.field.copy())
            )
        )

    def initial(self, path):
        p = settings_api.read_initial(path, self.block, self.dtype)
        if p.shape != (5, *self.block['shape_zyx']):
            raise ValueError('Initial primitive shape differs from block')
        self.state, valid = stepping.initialize(p, self.gas, self.plan, self.field)
        if not bool(valid):
            raise ValueError('Nonphysical initial boundary state')
        self.valid = True

    def args(self):
        dt = min(self.cfg['dt'], self.cfg['end_time'] - self.time)
        return (self.state, self.geo, self.vg, self.gas, self.plan, self.field, self.dtype(dt))

    def warm(self):
        lowered = stepping.periodic_step.lower(*self.args())
        self.program = lowered.compile()
        stepping.auxiliaries.lower(self.state, self.gas, self.plan, self.field).compile()
        stepping.minimum_density.lower(self.state).compile()

    def advance(self):
        if not self.valid:
            raise RuntimeError('Invalid solver state')
        dt = min(self.cfg['dt'], self.cfg['end_time'] - self.time)
        if dt <= 0:
            return 0.0
        try:
            self.state, ok, samples = self.program(*self.args())
            if not bool(ok):
                raise RuntimeError('Nonphysical SSPRK3 state')
            self.time += dt
            self.loaded_aux = None
            self.step += 1
            self.stamp = self.time
            self.before_update = self.stamp
            if self.step % self.controller.update_every == 0:
                self.controller.update(self.step, *jax.device_get(samples))
                self.field = jax.device_put(self.controller.field.copy())
                self.stamp = None
            return dt
        except Exception:
            self.valid = False
            raise


# 模型和主场的同步推进。
def advance_model(model, dt, check_state):
    s = model.owner
    q0, g0 = s.q, model.group_q
    marks = None
    if s.direct and s.spec.hybrid:
        b = s.bc['block']
        marks, err = stepping.local_marks(s.p['block'], s.geo['block'], s.gas, b.plan, s.spec, None)
        boundary_ops.verify(err, b)
    step_size, coefficients = stepping.stage_inputs(s, dt)
    for (f, end), coeff in zip(stepping.STAGES, coefficients):
        rhs = s.compute_rhs(time=s.time + f * dt, frozen_marks=marks)

        def advance(initial, current, rate):
            return {
                n: stepping.update(
                    initial[n],
                    initial[n] if f == 0 else current[n],
                    v,
                    step_size,
                    coeff,
                    not s.direct,
                )
                for n, v in rate.items()
            }

        trial = advance(q0, s.q, rhs)
        del rhs
        group = advance(g0, model.group_q if s.direct else model.group_eval, model.group_rhs)
        if not model.kw:
            group = {n: turbulence_ops.project(v) for n, v in group.items()}
        s.q = s.prepare_into(trial, time=s.time + end * dt)
        model.group_q = model.prepare(s.q, group) if s.direct else group
    if check_state:
        model.validate([boundary_ops.check(q, s.p[n], s.gas) for n, q in s.q.items()])


# 对当前求解状态做一次右端项求值，收集各壁面的诊断。


def collect(solver, *, profile_requests=()):
    solver.compute_rhs()
    if solver.model is None or 'mu_t' not in solver.model.sample.work:
        raise ValueError('diagnostics requires an active k-omega group')
    surfaces = []
    profiles = []
    for name, m in solver.model.models.items():
        geo = solver.assembly.geometry[name]
        regions = solver.bc[name].regions
        grid = geo.grid
        for i, r in enumerate(regions):
            if r.type != 'wall':
                continue
            at = bc_plan.face_slice(grid, r, padded=False)
            padded = bc_plan.face_slice(grid, r)
            xyz = geo.coordinates[at]
            dx = geo.coordinates[bc_plan.face_slice(grid, r, 1, False)] - xyz
            values = turbulence_ops.wall_quantities(
                np.asarray(m.work['gradients'][:3][(slice(None), *at)]),
                np.asarray(solver.p[name][(0, *padded[1:])]),
                np.asarray(m.work['mu'][at[1:]]),
                geo.area_vectors[r.axis][padded],
                dx,
            )
            surfaces.append(
                dict(
                    block=name,
                    region=i,
                    face=r.face,
                    start=list(r.start),
                    stop=list(r.stop),
                    fields=dict(values, coordinates=xyz.copy()),
                )
            )
    lookup = {(row['block'], row['region']): row['fields'] for row in surfaces}
    for request in profile_requests:
        name, i = request['block'], request['region']
        if (name, i) not in lookup:
            raise ValueError('Profile must select an existing wall region')
        geo = solver.assembly.geometry[name]
        r = solver.bc[name].regions[i]
        m = solver.model.models[name]
        tangents = request['tangential_indices']
        if any(not a <= v < b for a, b, v in zip(r.start, r.stop, tangents)):
            raise ValueError('Profile tangential indices must be inside the selected wall region')
        local = tuple(v - a for v, a in zip(tangents, r.start))
        wall = {
            k: np.asarray(v[(..., *local)], dtype=solver.dtype) for k, v in lookup[name, i].items()
        }
        dim = 2 - r.axis
        count = request.get('count', geo.grid.shape[dim])
        at = list(tangents)
        at.insert(dim, slice(None, None, -1) if r.side else slice(None))

        def line(x):
            return np.asarray(x[(..., *at)][..., :count])

        core = geo.grid.interior
        # 原剖面接口要求 k 和 omega。先在主机取网格线，保留单分量组的越界判决。
        scalars = line(m.work['k'][(slice(None), *core)])
        profile = turbulence_ops.wall_profile(
            line(geo.coordinates),
            line(solver.p[name][(slice(1, 4), *core)]),
            scalars[0],
            scalars[1],
            line(m.work['mu_t']),
            line(m.work['mu']),
            wall,
        )
        profiles.append(
            dict(
                block=name, region=i, tangential_indices=list(tangents), count=count, fields=profile
            )
        )
    return dict(
        mode=solver.options['mode'],
        time=solver.time,
        step=solver.step_count,
        walls=surfaces,
        profiles=profiles,
    )
