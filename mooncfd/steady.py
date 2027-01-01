"""稳态迭代、BDF2 和隐式线性更新。"""

from dataclasses import dataclass, field, replace
from functools import partial
from operator import index
from types import SimpleNamespace
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

from . import advance as stepping
from . import backend as runtime_backend
from . import bc as boundary_ops
from . import config as settings_api
from . import exchange as exchanges
from . import flux as flux_ops
from . import turbulence as turbulence_ops
from . import variables as flow_vars
from . import viscous as viscous_ops
from . import wmles


# 直接单块隐式方法共享的几何、约束投影、谱半径和候选求值。
class Domain(NamedTuple):
    geo: object
    viscous: object
    gas: object
    plan: object
    field: object
    diffusion_factor: object
    model: object


def device_controls(driver, controls):
    """按实际标量和尺度内容缓存本次控制量，续算、截断步及变 CFL 仍会更新。"""
    key = tuple(v.tobytes() for v in controls)
    if getattr(driver, '_control_values', None) != key:
        driver._device_controls = jax.device_put(controls)
        driver._control_values = key
    return driver._device_controls


def diffusion_factor(s):
    gas = s.configuration.physics
    value = s.dtype(max(4.0 / 3.0, gas.gamma / gas.prandtl))
    if getattr(s, '_diffusion_factor', None) != value:
        s._diffusion_device = jax.device_put(value)
        s._diffusion_factor = value
    return s._diffusion_device


def direct_domain(s, time):
    b = s.bc['block']
    model = None
    if s.model is not None:
        model = turbulence_ops.arguments(s)
    return Domain(
        s.geo['block'],
        s.vg['block'],
        s.gas,
        b.plan,
        b.at_time(time),
        diffusion_factor(s),
        model,
    )


def project_hydro(q, faces, gas, conservative):
    if not faces.node.shape[0]:
        return q

    # faces 按 FACES 和同面声明顺序排列。即使角点未被选为边界写入者，
    # 残差也按每个入射区域依次投影。无区域的补齐项不 scatter。
    def apply(flat, row):
        ids, kind, normal, temperature = row
        v = jnp.take(flat, ids, axis=1, mode='clip')
        normal = normal / flow_vars.sqrt(jnp.where(kind == 1, flow_vars.dot(normal, normal), 1.0))
        momentum = v[1:4] - normal * flow_vars.dot(v[1:4], normal)
        energy = jnp.where((kind == 0) & (temperature > 0), gas.cv * temperature * v[0], v[4])
        m = jnp.where(kind == 0, 0.0, jnp.where(kind == 1, momentum, v[1:4]))
        result = jnp.stack((v[0], *m, energy))
        result = jnp.where((kind > 1) & ~conservative, 0.0, result)
        dst = jnp.where(kind >= 0, ids, jnp.int32(2147483647))
        return flat.at[:, dst].set(result, mode='drop', wrap_negative_indices=False), None

    rows = (faces.node, faces.kind, faces.normal, faces.temperature)
    return lax.scan(apply, q.reshape(5, -1), rows)[0].reshape(q.shape)


def direct_project(v, data):
    q = project_hydro(v[:5], data.plan.faces, data.gas, data.plan.conservative)
    if data.model is None:
        return q

    return jnp.concatenate((q, turbulence_ops.project_increment(v[5:], data.model.boundary.rows)))


def valid_state(q, gas):
    t = flow_vars.primitive(q[:5], gas)[4]
    ok = jnp.all(jnp.isfinite(q)) & jnp.all((q[0] > 0) & (t > 0) & jnp.isfinite(t))
    return ok & jnp.all(q[5:] >= 0) if q.shape[0] > 5 else ok


def reference_rate(p, reference, gas, axis, spacing):
    # 两个八点面模板的并集。先用该节点的 J 归一，再取九点最大值。
    area, jac, _ = reference
    v = (
        abs(flow_vars.dot(area, p[1:4]))
        + flow_vars.sqrt(p[4]) / gas.mach * flow_vars.sqrt(flow_vars.dot(area, area))
    ) / jac
    widths = [1, 1, 1]
    widths[2 - axis] = 9
    v = lax.reduce_window(v, 0.0, lax.max, tuple(widths), (1, 1, 1), 'VALID')
    interior = [slice(4, -4)] * 3
    interior[2 - axis] = slice(None)
    return v[tuple(interior)] / spacing


def local_timestep(q, p, data, spec, cfl, eddy=None, bounds=None):
    geo, gas = data.geo, data.gas
    h = (p.shape[-1] - q.shape[-1]) // 2
    velocity = q[1:4] / q[0]
    temp = (q[4] / q[0] - 0.5 * flow_vars.dot(velocity, velocity)) / gas.cv
    sound = flow_vars.sqrt(temp) / gas.mach
    rate = jnp.zeros_like(q[0])
    squared = jnp.zeros_like(rate)
    for i in range(3):
        a = geo.area[i, :, h:-h, h:-h, h:-h]
        norm = flow_vars.sqrt(flow_vars.dot(a, a))
        spacing = geo.spacing[i]
        if spec.flux == 'REFERENCE_LF':
            if h < 4:
                raise ValueError('Reference flux CFL requires four halo nodes')
            rate += reference_rate(flow_vars.trim(p, h), data.plan.reference[i], gas, i, spacing)
        else:
            s = abs(flow_vars.dot(a, velocity)) + sound * norm
            if spec.flux == 'LF':
                bound = flux_ops.speed(p, geo.area[i], gas) if bounds is None else bounds[i]
                s = jnp.maximum(s, bound)
            if spec.flux == 'SW':
                s = jnp.where(
                    gas.epsilon != 0, flow_vars.sqrt(s * s + gas.epsilon * gas.epsilon), s
                )
            rate += s * geo.inverse / spacing
        if data.viscous is not None:
            k = norm * geo.inverse / spacing
            squared += k * k
    if data.viscous is not None:
        mu = gas.mu0 * temp * flow_vars.sqrt(temp) / (gas.sutherland + temp)
        nu = mu / q[0] * data.diffusion_factor
        if eddy is not None:
            nu += eddy
        rate += 2.0 * nu * squared
    return cfl / rate


def prepare_direct(q, data):
    hydro, p, error = boundary_ops.direct_prepare(q[:5], data.plan, data.field, data.gas)
    if data.model is not None:
        hydro = jnp.concatenate((hydro, turbulence_ops.pin(data, hydro, p, q[5:])))
    return hydro, p, error


def evaluate_direct(candidate, data, spec):
    # 无组的 trial 是首遍 prepare_into，RHS 内部再准备一次。带组时
    # 直接提交原始候选给 compute_rhs，并读取边界一致的 eval_q/group_eval。
    trial = candidate
    error = jnp.int32(0)
    if data.model is None:
        trial, _, error = prepare_direct(candidate, data)
    return rhs_at(trial, data, spec, error)


def rhs_at(trial, data, spec, error):
    rhs, p, mass, bad, q, marks = stepping.direct_rhs(
        trial[:5],
        data.geo,
        data.viscous if data.model is None else None,
        data.gas,
        data.plan,
        data.field,
        spec,
    )
    work = None
    if data.model is not None:
        q, rhs, work = turbulence_ops.evaluate_group(data, q, p, trial[5:], mass, rhs)
        trial = q
    return trial, q, p, rhs, work, boundary_ops.first_error(error, bad)


def max_norm(scaled):
    # advance._norm 在合并主量和组之前拒绝非有限分量。
    # 部分后端的最大值归约会跳过 NaN，先将非有限分量映射到无穷范数。
    return jnp.max(jnp.where(jnp.isfinite(scaled), abs(scaled), jnp.inf), initial=0.0)


def state_norm(v, scales):
    return max_norm(v.reshape(v.shape[0], -1) / scales[:, None])


def total(v, scales):
    r = v.reshape(v.shape[0], -1) / scales[:, None]
    return jnp.sum(r * r)


@jax.jit
def scales(q):
    return jnp.maximum(1.0, jnp.max(abs(q), axis=(1, 2, 3)))


# 单进程多块隐式装配。索引、几何、候选场和时变边界全部由调用者传入。
@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class Layout:
    names: tuple = field(metadata={'static': True})
    signs: tuple = field(metadata={'static': True})
    openings: tuple = field(metadata={'static': True})
    merged: bool = field(metadata={'static': True})
    deferred: bool = field(metadata={'static': True})
    publication: tuple
    halo: tuple
    shell: tuple
    owners: tuple
    faces: tuple
    exterior: object
    owned: dict
    constraints: dict
    metrics: dict
    mach_ref: object
    transverse: object
    check: object


class Blocks(NamedTuple):
    layout: Layout
    domains: dict
    primitive: dict
    prepared: object


def layout(s):
    owned = {n: np.ones(g.inverse.size, bool) for n, g in s.geo.items()}
    for route in s.mesh.ownership.publications:
        owned[route.target][route.destination] = False
    active = {n: jax.device_put(np.flatnonzero(v).astype(np.int32)) for n, v in owned.items()}
    constraints = {}
    openings = []
    for n, b in s.bc.items():
        # 区域切线投影须按声明顺序，不能按面号重新排序。
        openings.append(
            tuple(r.face_index for r in b.regions if r.type not in ('wall', 'slip', 'symmetry'))
        )
        ids = [i for i, r in enumerate(b.regions, 1) if r.type in ('wall', 'slip', 'symmetry')]
        face = b.plan.faces
        rows = []
        for i in ids:
            index, site = np.where(np.asarray(face.region) == i)
            if not len(index):
                continue
            row = int(index[0])
            kind = jnp.where(face.region[row] == i, face.kind[row], jnp.int32(-1))
            rows.append((face.node[row], kind, face.normal[row], face.temperature[row]))
        constraints[n] = tuple(jnp.stack(x) for x in zip(*rows)) if rows else None
    d = None if s.model is None else s.model.dynamic
    return Layout(
        tuple(s.geo),
        tuple(s.assembly.boundary.signs[n] for n in s.geo),
        tuple(openings),
        s.merged,
        s.deferred,
        exchanges.routes(s.publication),
        exchanges.routes(s.halo),
        tuple(map(exchanges.routes, s.shell)),
        tuple(map(exchanges.routes, s.owners)),
        tuple(map(exchanges.routes, s.face_plans)),
        exchanges.routes(d.exterior) if d is not None else None,
        active,
        constraints,
        s.metrics,
        s.mach_ref,
        np.bool_(s.shock_transverse_hll),
        np.bool_(s.donor_checks),
    )


def _numbered(layout):
    """JIT 只接收块序号。保留装配顺序、路由顺序和所有原设备数组。"""
    rank = {n: i for i, n in enumerate(layout.names)}

    def plan(rows):
        return tuple(replace(r, source=rank[r.source], target=rank[r.target]) for r in rows)

    def fields(values):
        return {rank[n]: v for n, v in values.items()}

    return replace(
        layout,
        names=tuple(rank.values()),
        publication=plan(layout.publication),
        halo=plan(layout.halo),
        shell=tuple(map(plan, layout.shell)),
        owners=tuple(map(plan, layout.owners)),
        faces=tuple(map(plan, layout.faces)),
        exterior=None if layout.exterior is None else plan(layout.exterior),
        owned=fields(layout.owned),
        constraints=fields(layout.constraints),
        metrics=fields(layout.metrics),
    )


def viscous_layout(vg):
    # 界面通量循环内保留 CD2 面修正的 z,y,x 布局。XLA 的四维转置在
    # RTX 5070 Ti 上可能选择需要 128 KiB 共享内存的 Triton 内核。
    if vg is None or not vg.edges:
        return vg
    edges = tuple(
        viscous_ops.ZYXEdge(*(jnp.moveaxis(v, -1, -1 - i) for v in edge))
        for i, edge in enumerate(vg.edges)
    )
    return vg._replace(edges=edges)


def domain(s, time):
    if not hasattr(s, 'implicit_layout'):
        s.implicit_layout = layout(s)
        s.numbered_layout = _numbered(s.implicit_layout)
        # 分裂通量已按轴重构，沿用其逐行布局，避免在回写时反向转置五个分量。
        s.implicit_viscous = (
            {n: viscous_layout(vg) for n, vg in s.vg.items()}
            if s.spec.flux in settings_api.INTERFACE_FLUXES
            else s.vg
        )
    factor = diffusion_factor(s)
    fields = {n: b.plan.faces.field for n, b in s.bc.items()}
    for i in range(6):
        for n, b in s.bc.items():
            fields[n] = b.at_time(time, face=i, values=fields[n])
    parts = {
        n: Domain(
            s.geo[n],
            s.implicit_viscous[n],
            s.gas,
            b.plan,
            fields[n],
            factor,
            None if s.model is None else turbulence_ops.arguments(s, n),
        )
        for n, b in s.bc.items()
    }
    return Blocks(s.implicit_layout, parts, s.p, np.bool_(s.stamp == time))


def synchronize(dt, data):
    out = dict(dt)
    for row in data.layout.publication:
        a, b = out[row.source], out[row.target]
        target = b.reshape(b.shape[0], -1)

        def one(source, pair):
            si, di = pair
            # 尾片填充不能改变源块第 0 点。双精度只在参与归约的节点按 fminf 取小。
            shared = di != runtime_backend.extent(target, 1)
            val = jnp.take(target, di, axis=1, mode='clip')
            if a.dtype == jnp.float64:
                owner = jnp.take(source, si, axis=1, mode='clip')
                val = jnp.fmin(owner.astype(jnp.float32), val.astype(jnp.float32)).astype(a.dtype)
                selected = jnp.where(shared, si, runtime_backend.extent(source, 1))
                source = source.at[:, selected].set(
                    jnp.inf, mode='drop', wrap_negative_indices=False
                )
            reduced = source.at[:, si].min(
                jnp.where(shared, val, jnp.inf), wrap_negative_indices=False
            )
            return reduced, None

        reduced, _ = lax.scan(one, a.reshape(a.shape[0], -1), row.indices)
        out[row.source] = reduced.reshape(a.shape)
    return exchanges.copy(data.layout.publication, out)[0]


def project(values, data, *, groups=True):
    plan = data.layout.publication
    q = exchanges.copy(plan, {n: v[:5] for n, v in values.items()})[0]
    q = exchanges.copy(
        plan,
        {
            n: boundary_ops.apply_nodes(
                v,
                data.domains[n].plan.nodes,
                data.domains[n].gas,
                increment=True,
                conservative_open=data.domains[n].plan.conservative,
            )
            for n, v in q.items()
        },
    )[0]
    for n, d in data.domains.items():
        rules = data.layout.constraints[n]
        if rules is not None:
            f = SimpleNamespace(**dict(zip(('node', 'kind', 'normal', 'temperature'), rules)))
            q[n] = project_hydro(q[n], f, d.gas, jnp.bool_(True))
        if d.model is not None:
            g = values[n][5:]
            if groups:
                g = turbulence_ops.project_increment(g, d.model.boundary.rows)
            q[n] = jnp.concatenate((q[n], g))
    return q


def owned(v, ids):
    return jnp.take(v.reshape(v.shape[0], -1), ids, axis=1, mode='clip')


class GroupEvaluation:
    prepare = turbulence_ops.Coupling.prepare
    exchange_shell = turbulence_ops.Coupling.exchange_shell

    def __init__(self, owner, data):
        self.owner = owner
        self.flux_signs = dict(zip(data.layout.names, data.layout.signs))
        self.models = {n: SimpleNamespace(**d.model._asdict()) for n, d in data.domains.items()}
        first = next(iter(self.models.values()))
        self.kw = first.delta is None
        self.name = 'kw' if self.kw else 'sgs'
        self.constants = first.constants
        self.heat = first.heat
        self.wall_factor = first.wall_factor
        self.couplings = {}
        self.wall_stencils = {
            n: m.wall.stencil for n, m in self.models.items() if m.wall is not None
        }
        self.dynamic = None
        if first.dynamic is not None:
            self.dynamic = Dynamic(
                owner=owner,
                models=self.models,
                rows={n: m.dynamic[0] for n, m in self.models.items()},
                floor_power=first.dynamic[1],
                mixed=first.dynamic[2] is not None,
                exterior=data.layout.exterior,
            )

    def inlet(self, m):
        return m.inlet

    def evaluate(self, rhs, q, candidate):
        result = turbulence_ops.Coupling.evaluate(self, rhs, q, candidate)
        self.work = {}
        for n, m in self.models.items():
            w = m.work
            if self.kw:
                self.work[n] = turbulence_ops.Work(
                    w['eddy_diffusivity'], w['diffusivity'], w['implicit_source']
                )
                continue
            failed = jnp.bool_(False)
            if m.wall is not None:
                result[n], failed = wmles.wall_rhs(
                    m.wall, self.owner.p[n], result[n], self.wall_faces[n]
                )
            self.work[n] = turbulence_ops.SGSWork(
                w.get('Ck', m.constants['Ck']), w.get('Ce', m.constants['Ce']), failed
            )
        return result


class Dynamic(SimpleNamespace):
    exchange = turbulence_ops.Dynamic.exchange
    evaluate = turbulence_ops.Dynamic.evaluate


class Evaluation:
    """只在追踪单次求值时存在，复用显式求值的生产、交换、散度和闭合顺序。"""

    direct = False
    shared = True
    stamp = None

    def __init__(self, data, spec):
        plan = data.layout
        self.domains = data.domains
        self.spec = spec
        self.publication, self.owners, self.halo, self.shell = (
            plan.publication,
            plan.owners,
            plan.halo,
            plan.shell,
        )
        self.merged, self.deferred = plan.merged, plan.deferred
        self.face_plans = plan.faces
        self.is_interface = spec.flux in settings_api.INTERFACE_FLUXES
        self.characteristic = spec.characteristic
        self.metrics, self.mach_ref, self.shock_transverse_hll = (
            plan.metrics,
            plan.mach_ref,
            plan.transverse,
        )
        self.check = plan.check
        self.geo = {n: data.domains[n].geo for n in plan.names}
        self.vg = {n: data.domains[n].viscous for n in plan.names}
        self.gas = data.domains[plan.names[0]].gas
        self.options = dict(viscous=self.vg[plan.names[0]] is not None)
        self.bc = {}
        for n, opening in zip(plan.names, plan.openings):
            d = data.domains[n]
            h = (d.geo.area.shape[-1] - d.geo.inverse.shape[-1]) // 2
            self.bc[n] = SimpleNamespace(
                plan=d.plan,
                field=d.field,
                grid=SimpleNamespace(halo=h),
                regions=tuple(SimpleNamespace(face_index=i, type='open') for i in opening),
            )
        self.model = (
            GroupEvaluation(self, data) if data.domains[plan.names[0]].model is not None else None
        )
        self.error = jnp.int32(0)
        self.counts = jnp.zeros(2, jnp.uint32)

    def add_counts(self, num):
        self.counts += num.astype(jnp.uint32)

    def report(self, error, boundary):
        self.error = boundary_ops.first_error(self.error, error)

    exchange = exchanges.exchange_candidate


def prepare(q, data, spec):
    ctx = Evaluation(data, spec)
    ctx.q = q
    boundary_ops.refresh(ctx, 0.0, report=ctx.report)
    return ctx.q, ctx.p, ctx.error


def evaluate(x, data, spec, *, steady, base):
    ctx = Evaluation(data, spec)
    hydro = {n: v[:5] for n, v in x.items()}
    if not steady and ctx.model is None:
        hydro, _, first = prepare(hydro, data, spec)
    else:
        first = jnp.int32(0)
    if steady:
        q, p, error = lax.cond(
            base & data.prepared,
            lambda: (hydro, data.primitive, jnp.int32(0)),
            lambda: prepare(hydro, data, spec),
        )
    else:
        q, p, error = prepare(hydro, data, spec)
    ctx.q, ctx.p = q, p
    groups = None if ctx.model is None else {ctx.model.name: {n: v[5:] for n, v in x.items()}}
    rhs = stepping.multiblock_rhs(ctx, 0.0, groups, report=ctx.report)
    result = boundary_ops.first_error(first, boundary_ops.first_error(error, ctx.error))
    if ctx.model is None:
        return q if steady else hydro, p, rhs, {n: None for n in x}, result, ctx.counts
    m = ctx.model
    if not m.kw:
        failed = jnp.any(jnp.stack([v.failed for v in m.work.values()]))
        result = jnp.where(failed, jnp.int32(-206), result)
    return (
        {n: jnp.concatenate((q[n], m.group_eval[n])) for n in x},
        p,
        {n: jnp.concatenate((rhs[n], m.group_rhs[n])) for n in x},
        m.work,
        result,
        ctx.counts,
    )


def state(s):
    if s.model is None:
        return s.q
    return {n: jnp.concatenate((q, s.model.group_q[n])) for n, q in s.q.items()}


def pack(values, data):
    return jnp.concatenate(
        [values[n].reshape(values[n].shape[0], -1) for n in data.layout.names], axis=1
    )


def unpack(x, data):
    result = {}
    start = 0
    for n in data.layout.names:
        g = data.domains[n].geo.inverse
        result[n] = x[:, start : start + g.size].reshape(x.shape[0], *g.shape)
        start += g.size
    return result


def reduced(x, data):
    return [owned(q, data.layout.owned[n]) for n, q in unpack(x, data).items()]


def multi_projection(x, data):
    return pack(project(unpack(x, data), data), data)


def norms(x, scale, data):
    rows = [v / scale[:, None] for v in reduced(x, data)]
    maximum = jnp.max(jnp.stack([max_norm(v) for v in rows]))
    sums = jnp.stack([jnp.stack([jnp.sum(v[:5] ** 2), jnp.sum(v[5:] ** 2)]) for v in rows])
    return maximum, sums


def multi_direction(q, delta, component, scale, fd, data, steady):
    if q.shape[0] == 5:
        size = state_norm(delta, scale) if steady else norms(delta, scale, data)[0]
        return delta, size, fd / jnp.where(size > 0, size, 1.0)
    values = unpack(q, data)
    changes = unpack(delta, data)
    parts = {}
    sizes = []
    steps = []
    for n, x in values.items():
        v = changes[n]
        if q.shape[0] == 7:
            d, norm, h = turbulence_ops.direction(x, v, component, fd)
        else:
            d = jnp.where((jnp.arange(6) < 5)[:, None, None, None] == (component == 0), v, 0.0)
            a = x.reshape(6, -1)
            rms = jnp.maximum(
                1.0,
                jnp.sqrt(
                    jnp.sum(a * a, axis=1, keepdims=True)
                    / runtime_backend.extent(a, 1).astype(a.dtype)
                ),
            )
            norm = jnp.max(abs(d.reshape(6, -1)) / jnp.maximum(abs(a), rms))
            h = fd / jnp.where(norm > 0, norm, 1.0)
        parts[n] = d
        sizes.append(norm)
        steps.append(jnp.where(norm > 0, h, jnp.inf))
    size = jnp.max(jnp.stack(sizes))
    return pack(parts, data), size, jnp.where(size > 0, jnp.min(jnp.stack(steps)), fd)


def local_step(q, p, work, data, spec, c):
    bounds = None
    if spec.flux == 'LF':
        bounds = tuple(
            jnp.max(
                jnp.stack(
                    [flux_ops.speed(p[n], d.geo.area[i], d.gas) for n, d in data.domains.items()]
                )
            )
            for i in range(3)
        )
    steps = {}
    for n, d in data.domains.items():
        w = work[n]
        eddy = None if w is None else w.eddy
        dt = local_timestep(q[n][:5], p[n], d, spec, c.cfl, eddy, bounds)[None]
        if w is not None:
            dt = jnp.concatenate((dt, turbulence_ops.local_step(q[n][:5], d, w, c.cfl)))
        steps[n] = dt
    return pack(synchronize(steps, data), data)


def linear_update(s, action, control, data, steady):
    if steady:
        dx = expand(s.dt) * (s.defect + action) - s.delta
        blocks = unpack(dx, data)
        # 参考在逐块写主量线性缺陷的循环内部调用全域投影。
        partials = jax.tree.map(jnp.zeros_like, blocks)
        for n in data.layout.names:
            partials[n] = blocks[n]
            partials = project(partials, data, groups=False)
            if dx.shape[0] > 5:
                d = data.domains[n]
                partials[n] = jnp.concatenate(
                    (
                        partials[n][:5],
                        turbulence_ops.project_increment(blocks[n][5:], d.model.boundary.rows),
                    )
                )
        linear = pack(partials, data)
        delta = s.delta + control.inner * expand(s.inverse) * linear
    else:
        rate = expand(s.rate)
        coeff = control.a + rate / control.cfl
        diagonal = coeff + rate
        if s.delta.shape[0] > 5:
            g = s.current[5:]
            relative = jnp.where(g > 0, abs(s.defect[5:]) / jnp.where(g > 0, g, 1.0), 0.0)
            diagonal = jnp.concatenate(
                (diagonal[:5], (diagonal[5:] if rate.shape[0] > 1 else diagonal) + relative)
            )
            if rate.shape[0] == 1:
                diagonal = jnp.concatenate(
                    (jnp.broadcast_to(diagonal[:1], s.current[:5].shape), diagonal[1:])
                )
        delta = s.delta + control.relaxation / diagonal * (s.defect - coeff * s.delta + action)
    return multi_projection(delta, data)


class MultiIteration(NamedTuple):
    current: object
    primitive: object
    rhs: object
    defect: object
    rate: object
    dt: object
    inverse: object
    action: object
    delta: object
    initial_sums: object
    final_sums: object
    initial: object
    last: object
    merit: object
    outer: object
    sweep: object
    component: object
    retries: object
    backtracks: object
    evaluations: object
    probes: object
    probe_retries: object
    cached: object
    done: object
    converged: object
    error: object
    counts: object
    first_h: object
    first_direction: object
    first_action: object
    first_delta: object
    first_rate: object
    trajectory: object


@partial(jax.jit, static_argnames=('spec', 'steady'))
def iterate_multiblock(values, previous, data, c, spec, steady):
    q = pack(values, data)
    prior = pack(previous, data)
    size = q.shape[0]
    ng = size - 5
    names = data.layout.names
    gas = data.domains[names[0]].gas
    if steady:
        scales = c.scales
    else:
        scales = jnp.maximum(jnp.max(abs(q[:5]), axis=1), 1.0)
        if ng:
            free = pack(
                {
                    n: turbulence_ops.project_increment(v[5:], data.domains[n].model.boundary.rows)
                    for n, v in values.items()
                },
                data,
            )
            scales = jnp.concatenate((scales, jnp.maximum(1.0e-6, jnp.max(abs(free), axis=1))))
    zero = jnp.zeros_like(q)
    i = jnp.int32(0)
    f = jnp.zeros((), q.dtype)
    no = jnp.bool_(False)
    sums = jnp.zeros((len(names), 2), q.dtype)
    field = zero[: 3 if ng == 2 else 1]
    counts = jnp.zeros(2, jnp.uint32)
    initial = MultiIteration(
        q,
        data.primitive,
        zero,
        zero,
        field,
        field,
        field,
        zero,
        zero,
        sums,
        sums,
        f,
        f,
        f,
        i,
        i - 1,
        i,
        i,
        i,
        i,
        i,
        i,
        no,
        no,
        no,
        i,
        counts,
        jnp.zeros(ng + 1, q.dtype),
        zero,
        zero,
        zero,
        field,
        jnp.zeros((256, 5), q.dtype),
    )
    nodes = sum(runtime_backend.extent(x, 0) for x in data.layout.owned.values())

    def body(s):
        base = s.sweep < 0
        probe = ~base & (s.sweep < c.sweeps)
        reuse = no if steady else probe & c.reuse & s.cached & (s.component == 0)
        d, norm, h = multi_direction(s.current, s.delta, s.component, scales, c.fd, data, steady)
        damping = jnp.ldexp(jnp.ones((), q.dtype), -s.retries)
        h *= damping
        attempt = update(s.current, s.delta, damping * c.relaxation if steady else damping)
        candidate = jnp.where(base, q, jnp.where(probe, s.current + h * d, attempt))
        active = probe & ~reuse & (norm != 0)
        bad = active & (~jnp.isfinite(norm) | ((h <= 0) & (ng > 0)))
        valid = valid_state(candidate, gas) if steady else admissible(candidate, gas, c.floor)
        allowed = base | ((s.retries < c.attempts) & valid & ~bad)
        need = allowed & (~probe | active)

        def run():
            current, p, rhs, work, error, num = evaluate(
                unpack(candidate, data), data, spec, steady=steady, base=base
            )
            x = pack(current, data)
            r = pack(rhs, data)
            if steady:
                r = multi_projection(r, data)
                _, parts = norms(r, scales, data)

                def setup():
                    defect = pack(project(unpack(r, data), data, groups=False), data)
                    dt = local_step(current, p, work, data, spec, c)
                    inv = jnp.full_like(dt[:1], c.diagonal)
                    if ng:
                        g = x[5:]
                        rel = jnp.where(g > 0, abs(defect[5:]) / jnp.where(g > 0, g, 1.0), 0.0)
                        inv = jnp.concatenate((inv, 1.0 / (1.0 + c.cfl + dt[1:] * rel)))
                    return defect, dt, inv

                defect, dt, inv = lax.cond(base, setup, lambda: (s.defect, s.dt, s.inverse))
                return x, p, r, defect, dt, inv, s.rate, parts, f, f, error, num
            if ng:
                r = lax.cond(probe, lambda: multi_projection(r, data), lambda: r)

            def measure():
                defect = multi_projection(
                    r - c.a * (x - q) + jnp.where(c.c != 0, c.c * (prior - q), 0.0), data
                )
                maximum, parts = norms(defect, scales, data)
                rates = pack(
                    {n: spectral(current[n], data.domains[n], work[n], True) for n in names},
                    data,
                )
                rms = jnp.sqrt(jnp.sum(parts) / (size * nodes).astype(q.dtype))
                return defect, rates, parts, c.dt * maximum, c.dt * rms

            defect, rate, parts, last, merit = lax.cond(
                probe, lambda: (s.defect, s.rate, sums, f, f), measure
            )
            return x, p, r, defect, s.dt, s.inverse, rate, parts, last, merit, error, num

        x, p, r, defect, dt, inv, rate, parts, last, merit, error, num = lax.cond(
            need,
            run,
            lambda: (
                s.current,
                s.primitive,
                s.rhs,
                s.defect,
                s.dt,
                s.inverse,
                s.rate,
                sums,
                f,
                f,
                i,
                counts,
            ),
        )

        def sweep():
            ok = ~active | (need & (error == 0))
            complete = ok & (reuse | (s.component == ng))
            first = (s.outer == 0) & (s.sweep == 1) & ok
            start = jnp.where((s.component == 0) & ~reuse, zero, s.action)
            action = start + jnp.where(active, (r - s.rhs) / jnp.where(active, h, 1.0), 0.0)
            new = lax.cond(
                complete, lambda: linear_update(s, action, c, data, steady), lambda: s.delta
            )
            exhausted = ~ok & (s.retries + 1 >= c.attempts)
            code = jnp.where(
                bad,
                jnp.int32(-102 if steady else -202),
                jnp.where(exhausted, jnp.int32(-101 if steady else -201), i),
            )
            fatal = (error == -32) | (error == -206) | ((error != 0) & (not steady and not ng))
            return s._replace(
                delta=new,
                action=jnp.where(ok, action, s.action),
                sweep=s.sweep + complete.astype(i.dtype),
                component=jnp.where(complete, i, s.component + ok.astype(i.dtype)),
                retries=jnp.where(ok, i, s.retries + 1),
                cached=s.cached | (active & ok),
                probes=s.probes + (active & ok).astype(i.dtype),
                probe_retries=s.probe_retries + (~ok).astype(i.dtype),
                first_h=s.first_h.at[s.component].set(
                    jnp.where(first & active, h, s.first_h[s.component])
                ),
                first_direction=jnp.where(first, s.delta, s.first_direction),
                first_action=jnp.where(first & complete, action, s.first_action),
                first_delta=jnp.where((s.outer == 0) & complete, new, s.first_delta),
                error=jnp.where(fatal, error, code),
            )

        def assess():
            if steady:

                def init():
                    return s._replace(
                        current=x,
                        primitive=p,
                        rhs=defect,
                        defect=defect,
                        dt=dt,
                        inverse=inv,
                        sweep=i,
                        initial_sums=parts,
                        error=error,
                    )

                def trial():
                    ok = allowed & (error == 0) & jnp.all(jnp.isfinite(parts))
                    exhausted = ~ok & (s.retries + 1 >= c.attempts)
                    return s._replace(
                        current=jnp.where(ok, x, s.current),
                        done=ok,
                        final_sums=parts,
                        retries=s.retries + 1,
                        backtracks=s.backtracks + (~ok).astype(i.dtype),
                        error=jnp.where(
                            error == -32, error, jnp.where(exhausted, jnp.int32(-103), i)
                        ),
                    )

                return lax.cond(base, init, trial)
            scale0 = jnp.where(base, last, s.initial)
            converged = last <= c.atol + c.rtol * scale0
            good = base | (allowed & (converged | (merit <= (1.0 - 1.0e-4 * damping) * s.merit)))
            outer = jnp.where(base, i, s.outer + 1)
            limit = outer >= c.maximum
            evaluated = s.evaluations + need.astype(i.dtype)

            def accept():
                row = jnp.stack((last, merit, s.backtracks, evaluated, s.probes)).astype(q.dtype)
                return s._replace(
                    current=x,
                    primitive=p,
                    rhs=r,
                    defect=defect,
                    rate=rate,
                    outer=outer,
                    sweep=i,
                    component=i,
                    retries=i,
                    delta=zero,
                    action=zero,
                    cached=no,
                    initial=scale0,
                    last=last,
                    merit=merit,
                    converged=converged,
                    done=converged | limit,
                    evaluations=evaluated,
                    trajectory=s.trajectory.at[outer % 256].set(row),
                    first_rate=jnp.where(base, rate, s.first_rate),
                    error=jnp.where(limit & ~converged & c.require, jnp.int32(-204), i),
                )

            def reject():
                return s._replace(
                    retries=s.retries + 1,
                    backtracks=s.backtracks + 1,
                    evaluations=evaluated,
                    error=jnp.where(s.retries + 1 >= c.attempts, jnp.int32(-203), i),
                )

            out = lax.cond(good, accept, reject)
            return out._replace(
                error=jnp.where(
                    error != 0, error, jnp.where(~jnp.isfinite(last), jnp.int32(-205), out.error)
                )
            )

        out = lax.cond(probe, sweep, assess)
        return out._replace(counts=s.counts + num)

    return lax.while_loop(lambda s: ~s.done & (s.error == 0), body, initial)


def execute(driver, c, *, steady, end):
    s = driver.solver
    data = domain(s, end)
    q = state(s)
    previous = q
    if not steady and driver.previous_dt:
        previous = (
            driver.previous
            if s.model is None
            else {
                n: jnp.concatenate((v, driver.previous_groups[n]))
                for n, v in driver.previous.items()
            }
        )
    names = data.layout.names

    def fields(values):
        return {i: values[n] for i, n in enumerate(names)}

    numbered = Blocks(
        s.numbered_layout, fields(data.domains), fields(data.primitive), data.prepared
    )
    it = iterate_multiblock(fields(q), fields(previous), numbered, c, s.spec, steady)
    it = it._replace(primitive={n: it.primitive[i] for i, n in enumerate(names)})
    driver.iteration = it
    flux_ops.add_counts(s, it.counts)
    return data, it


def accept_bdf(driver, data, it):
    s = driver.solver
    driver.previous = s.q
    result = unpack(it.current, data)
    s.q = {n: v[:5] for n, v in result.items()}
    s.p = it.primitive
    if s.model is not None:
        driver.previous_groups = s.model.group_q
        s.model.group_q = s.model.prepare(s.q, {n: v[5:] for n, v in result.items()})
    s.stamp = None


@jax.jit
def multi_relative_change(group, previous, indices):
    num = den = 0.0
    for x, before, ids in zip(group, previous, indices):
        change = owned(x - before, ids)
        accepted = owned(x, ids)
        num += jnp.sum(change * change, axis=1)
        den += jnp.sum(accepted * accepted, axis=1)
    floor = 1.0e-30 if num.dtype == jnp.float32 else 1.0e-300
    return jnp.max(jnp.sqrt(num / jnp.maximum(den, floor)))


def accept_steady(driver, data, it):
    s = driver.solver
    result = unpack(it.current, data)
    s.q = boundary_ops.prepare_into(s, {n: v[:5] for n, v in result.items()}, time=s.time)
    change = None
    if s.model is not None:
        old = s.model.group_q
        s.model.group_q = {n: v[5:] for n, v in result.items()}
        s.model.prepare(s.q, s.model.group_q)
        # 原 JAX 字典按键序展平，保留组更新相对变化的累加顺序。
        names = sorted(old)
        args = (
            tuple(values[n] for n in names) for values in (s.model.group_q, old, data.layout.owned)
        )
        change = float(multi_relative_change(*args))
    n = sum(len(ids) for ids in data.layout.owned.values())

    def totals(parts):
        a = np.asarray(parts)
        return [sum(map(float, v)) for v in a.T]

    return n, n * it.current.shape[0], totals(it.initial_sums), totals(it.final_sums), change


# 单卡稳态 DP-LUR。一次 step 提交一次外迭代，所有 RHS 共用循环体。
class Controls(NamedTuple):
    cfl: object
    diagonal: object
    fd: object
    relaxation: object
    inner: object
    sweeps: object
    attempts: object
    scales: object


class Iteration(NamedTuple):
    trial: object
    defect: object
    dt: object
    inverse: object
    delta: object
    action: object
    sweep: object
    component: object
    retries: object
    backtracks: object
    probe_retries: object
    probes: object
    initial: object
    final: object
    first_direction: object
    first_action: object
    first_h: object
    error: object
    done: object


def parts(projected, scales):
    hydro = total(projected[:5], scales[:5])
    group = total(projected[5:], scales[5:]) if projected.shape[0] > 5 else 0.0
    return jnp.stack((hydro, group))


def diagonal(data, spec, controls, trial, q, p, defect, work):
    eddy = None if work is None else work.eddy
    dt = local_timestep(q, p, data, spec, controls.cfl, eddy)[None]
    inverse = jnp.full_like(dt, controls.diagonal)
    if work is not None:
        group_dt = turbulence_ops.local_step(trial[:5], data, work, controls.cfl)
        positive = trial[5:] > 0
        relative = jnp.where(positive, abs(defect[5:]) / jnp.where(positive, trial[5:], 1.0), 0.0)
        group_inverse = 1.0 / (1.0 + controls.cfl + group_dt * relative)
        dt = jnp.concatenate((dt, group_dt))
        inverse = jnp.concatenate((inverse, group_inverse))
    return dt, inverse


def expand(field):
    if field.shape[0] == 1:
        return field
    return jnp.concatenate((jnp.broadcast_to(field[:1], (5, *field.shape[1:])), field[1:]))


def direction(trial, delta, component, controls):
    if trial.shape[0] == 5:
        size = state_norm(delta, controls.scales)
        return delta, size, controls.fd / jnp.where(size > 0, size, 1.0)

    return turbulence_ops.direction(trial, delta, component, controls.fd)


def update(trial, delta, damping):
    hydro = trial[:5] + damping * delta[:5]
    if trial.shape[0] == 5:
        return hydro

    return jnp.concatenate((hydro, turbulence_ops.positive_update(trial[5:], delta[5:], damping)))


@partial(jax.jit, static_argnames=('spec',))
def iterate(q0, data, controls, spec):
    """sweep=-1 建基态，0..sweeps-1 做内扫，余下为有限性回溯。

    每次只推进当前方向的一次尝试。零方向不求 RHS，也不占探针计数。
    """
    zeros = jnp.zeros_like(q0)
    count = q0.shape[0] - 4
    field = zeros[:count]
    sums = jnp.zeros(2, q0.dtype)
    i = jnp.int32(0)
    initial = Iteration(
        q0,
        zeros,
        field,
        field,
        zeros,
        zeros,
        i - 1,
        i,
        i,
        i,
        i,
        i,
        sums,
        sums,
        zeros,
        zeros,
        jnp.zeros(count, q0.dtype),
        i,
        jnp.bool_(False),
    )

    def body(s):
        base = s.sweep < 0
        probe = ~base & (s.sweep < controls.sweeps)
        d, size, h = direction(s.trial, s.delta, s.component, controls)
        scale = jnp.ldexp(jnp.ones((), q0.dtype), -s.retries)
        h *= scale
        candidate = jnp.where(
            base,
            q0,
            jnp.where(
                probe, s.trial + h * d, update(s.trial, s.delta, controls.relaxation * scale)
            ),
        )
        active = probe & (size != 0)
        bad_direction = active & (~jnp.isfinite(size) | ((h <= 0) & (count > 1)))
        allowed = base | (
            (s.retries < controls.attempts) & ~bad_direction & valid_state(candidate, data.gas)
        )

        def evaluate(_):
            trial, q, p, rhs, work, error = evaluate_direct(candidate, data, spec)
            residual = direct_project(rhs, data)
            dt, inverse = lax.cond(
                base,
                lambda: diagonal(data, spec, controls, trial, q, p, residual, work),
                lambda: (s.dt, s.inverse),
            )
            return trial, residual, dt, inverse, parts(residual, controls.scales), error

        trial, residual, dt, inverse, totals, error = lax.cond(
            allowed & (~probe | active),
            evaluate,
            lambda _: (s.trial, s.defect, s.dt, s.inverse, sums, i),
            None,
        )

        def setup():
            return s._replace(
                trial=trial,
                defect=residual,
                dt=dt,
                inverse=inverse,
                initial=totals,
                sweep=i,
                error=error,
            )

        def sweep():
            ok = ~active | (allowed & (error == 0))
            next_component = s.component + 1
            complete = ok & (next_component == count)
            action = s.action + jnp.where(
                active, (residual - s.defect) / jnp.where(active, h, 1.0), 0.0
            )
            linear = direct_project(expand(s.dt) * (s.defect + action) - s.delta, data)
            delta = direct_project(s.delta + controls.inner * expand(s.inverse) * linear, data)
            first = (s.sweep == 1) & ok
            failure = jnp.where(bad_direction, jnp.int32(-102), jnp.int32(-101))
            failed = bad_direction | (~ok & (s.retries + 1 >= controls.attempts))
            return s._replace(
                delta=jnp.where(complete, delta, s.delta),
                action=jnp.where(complete, zeros, jnp.where(ok, action, s.action)),
                sweep=s.sweep + complete.astype(i.dtype),
                component=jnp.where(complete, i, jnp.where(ok, next_component, s.component)),
                retries=jnp.where(ok, i, s.retries + 1),
                probe_retries=s.probe_retries + (~ok).astype(i.dtype),
                probes=s.probes + (active & (allowed | (count > 1))).astype(i.dtype),
                first_direction=jnp.where(first, s.delta, s.first_direction),
                first_action=jnp.where(first & complete, action, s.first_action),
                first_h=s.first_h.at[s.component].set(
                    jnp.where(first & active, h, s.first_h[s.component])
                ),
                error=jnp.where(error == -32, error, jnp.where(failed, failure, i)),
            )

        def attempt():
            ok = allowed & (error == 0) & jnp.all(jnp.isfinite(totals))
            failed = ~ok & (s.retries + 1 >= controls.attempts)
            # 无组 prepare_into 后提交 next，带组直接提交尚未钉定的 probe。
            return s._replace(
                trial=trial if count == 1 else candidate,
                final=totals,
                done=ok,
                retries=s.retries + 1,
                backtracks=s.backtracks + (~ok).astype(i.dtype),
                error=jnp.where(error == -32, error, jnp.where(failed, jnp.int32(-103), i)),
            )

        out = lax.cond(base, setup, lambda: lax.cond(probe, sweep, attempt))
        # 回溯必须始终从同一基态出发。
        return out._replace(trial=jnp.where(base | out.done, out.trial, s.trial))

    return lax.while_loop(lambda s: ~s.done & (s.error == 0), body, initial)


class SteadySolver:
    def __init__(self, solver):
        self.solver = s = solver
        self.method_name, self.parameters = settings_api.select_parameters(
            s.options['time_method'],
            s.options['method_parameters'],
            mode='steady',
            dtype=s.dtype,
            **s.steady_controls,
        )
        if not s.direct and self.method_name != settings_api.LUSGS_METHOD:
            raise NotImplementedError('Multiblock steady requires LU_SGS')
        if s.model is not None and not s.model.kw:
            raise NotImplementedError('Group sgs declares no steady scalar-budget contract')
        if self.method_name != settings_api.LUSGS_METHOD:
            raise NotImplementedError('STEADY_RK3 的当地 CFL 伪时间步未移植（生产未用）')
        self.window = None
        self.window_residual = 0.0
        self.window_backtracks = 0
        self.diagnostics = {}
        self.persistent = {
            k: np.zeros(n, s.dtype)
            for k, n in (('progress', 5), ('scales', 5), ('cfl', 1), ('hydro_part', 2))
        }
        if s.model is not None:
            self.group_name = s.model.name
            suffix = '' if s.direct else '_' + self.group_name
            self.group_scales = 'group_scales' + suffix
            self.group_progress = 'group_progress' + suffix
            self.persistent[self.group_scales] = np.zeros(2, s.dtype)
            self.persistent[self.group_progress] = np.zeros(3, s.dtype)
        self.initialized = False

    def initialize(self):
        s = self.solver
        state = self.persistent

        def global_scales(q):
            return np.maximum.reduce([np.asarray(scales(v)) for v in q.values()])

        state['scales'][:] = global_scales(s.q)
        state['cfl'][0] = self.parameters['cfl']
        if s.model is not None:
            state[self.group_scales][:] = global_scales(s.model.group_q)
        self.initialized = True

    def controls(self):
        from operator import index

        par, dtype = self.parameters, self.solver.dtype
        cfl = float(self.persistent['cfl'][0])
        scales = self.persistent['scales']
        if self.solver.model is not None:
            scales = np.concatenate((scales, self.persistent[self.group_scales]))
        return Controls(
            dtype(cfl),
            dtype(1.0 / (1.0 + cfl)),
            dtype(par['fd_epsilon']),
            dtype(par['relaxation']),
            dtype(par['inner_relaxation']),
            np.int32(index(par['inner_sweeps'])),
            np.int32(index(par['max_backtracks'])),
            scales,
        )

    def _adapt(self, residual, backtracks):
        p = self.parameters
        if not p['cfl_adapt']:
            return
        if self.window is None:
            self.window = 0
            self.window_residual = residual
            self.window_backtracks = 0
        self.window += 1
        self.window_backtracks += backtracks
        if self.window < p['cfl_window']:
            return
        current = float(self.persistent['cfl'][0])
        if residual < self.window_residual and not self.window_backtracks:
            current = min(p['cfl_max'], p['cfl_up'] * current)
        else:
            floor = p['cfl'] * 0.1
            if self.solver.direct:
                floor = max(floor, 1e-12)
            if not self.window_backtracks and p['cfl_residual_floor'] is not None:
                floor = max(floor, min(current, p['cfl_residual_floor']))
            current = max(floor, p['cfl_down'] * current)
        self.persistent['cfl'][0] = current
        self.window = 0
        self.window_residual = residual
        self.window_backtracks = 0

    def _group_status(self):
        p = self.parameters
        values = self.persistent[self.group_progress]
        entry = p['group_tolerances'].get(self.group_name, {})
        limit = entry.get('atol', p['atol']) + entry.get('rtol', p['rtol']) * float(values[0])
        change = entry.get('update')
        return dict(
            residual=float(values[1]),
            initial_residual=float(values[0]),
            residual_tolerance=limit,
            update=float(values[2]),
            update_tolerance=change,
            converged=float(values[1]) <= limit and (change is None or float(values[2]) <= change),
        )

    def status(self):
        a = self.persistent['progress']
        iterations = int(a[0])
        converged = bool(a[4])
        limit = iterations >= self.parameters['max_steps']
        result = dict(
            iterations=iterations,
            residual=float(a[2]) if a[3] else None,
            initial_residual=float(a[1]) if a[3] else None,
            converged=converged,
            finished=converged or limit,
            stop_reason='converged' if converged else 'iteration_limit' if limit else None,
            mode='steady',
        )
        if not self.solver.direct:
            return result
        if self.solver.model is not None and a[3]:
            hydro = self.persistent['hydro_part']
            result.update(
                group_convergence=self._group_status(),
                hydro_residual=float(hydro[1]),
                hydro_initial_residual=float(hydro[0]),
            )
        if self.parameters['cfl_adapt']:
            result['cfl'] = float(self.persistent['cfl'][0])
        return result

    def step(self):
        if not self.initialized:
            self.initialize()
        if self.status()['finished']:
            return 0
        s, par, state = self.solver, self.parameters, self.persistent
        controls = device_controls(self, self.controls())
        if s.direct:
            data = direct_domain(s, s.time)
            q0 = s.q['block']
            if s.model is not None:
                q0 = jnp.concatenate((q0, s.model.group_q['block']))
            it = self.iteration = iterate(q0, data, controls, s.spec)
        else:
            data, it = execute(self, controls, steady=True, end=s.time)
        names = ('error', 'backtracks') + (
            ('initial', 'final') if s.direct else ('initial_sums', 'final_sums')
        )
        it = it._replace(**jax.device_get({k: getattr(it, k) for k in names}))
        code = int(it.error)
        if code == -101:
            raise exchanges.InvalidStateError('DP-LUR found no admissible Jacobian perturbation')
        if code == -102:
            raise exchanges.InvalidStateError(
                'Nonfinite DP-LUR increment' if s.model is None else 'No positive directional probe'
            )
        if code == -103:
            raise exchanges.InvalidStateError(
                f'Steady DP-LUR found no admissible finite update after {par["max_backtracks"]} attempts at CFL={float(controls.cfl)}'
            )
        boundary_ops.verify(code if s.direct or code < 0 else code & 511, next(iter(s.bc.values())))
        if s.direct:
            q, p, bad = commit(it.trial, data)
            boundary_ops.verify(bad, s.bc['block'])
            n = q[0].size
            size = q.size
            initial, final = np.asarray(it.initial), np.asarray(it.final)
            change = None if s.model is None else float(relative_change(q[5:], q0[5:]))
        else:
            n, size, initial, final, change = accept_steady(self, data, it)
        stats = state['progress']
        hydro = state['hydro_part']
        if not stats[3]:
            stats[1] = ((float(initial[0]) + float(initial[1])) / size) ** 0.5
            if not np.isfinite(stats[1]) and s.model is not None:
                raise exchanges.InvalidStateError('Nonfinite steady residual norm')
            stats[3] = 1
            hydro[0] = (float(initial[0]) / (5 * n)) ** 0.5
        residual = ((float(final[0]) + float(final[1])) / size) ** 0.5
        hydro1 = (float(final[0]) / (5 * n)) ** 0.5
        hydro[1] = hydro1
        converged = hydro1 <= par['atol'] + par['rtol'] * float(hydro[0])
        if s.model is not None:
            values = state[self.group_progress]
            if not stats[0]:
                values[0] = (float(initial[1]) / (2 * n)) ** 0.5
            group1 = (float(final[1]) / (2 * n)) ** 0.5
            values[1] = group1
            values[2] = change
            condition = self._group_status()
            converged &= group1 <= condition['residual_tolerance']
            if condition['update_tolerance'] is not None:
                converged &= float(values[2]) <= condition['update_tolerance']
        if s.direct:
            if s.model is not None:
                s.model.group_q = s.model.group_eval = {'block': q[5:]}
            s.q = {'block': q[:5]}
            s.p = {'block': p}
        stats[0] += 1
        stats[2] = residual
        stats[4] = float(converged)
        backtracks = int(it.backtracks)
        self._adapt(residual, backtracks)
        self.diagnostics = dict(
            backtracks=backtracks,
            damping=par['relaxation'] * 0.5**backtracks,
            residual=residual,
            cfl=float(state['cfl'][0]),
            algorithm='steady_dplur',
            rhs_evaluations=2 + par['inner_sweeps'],
        )
        s.step_count += 1
        every = s.configuration.state_check_every
        if s.direct and every and s.step_count % every == 0:
            if not bool(boundary_ops.check(s.q['block'], p, s.gas)):
                raise exchanges.InvalidStateError('Invalid accepted state')
            if s.model is not None:
                s.model.validate()
        return 1


commit = jax.jit(prepare_direct)


@jax.jit
def relative_change(group, reference):
    delta = group - reference
    numerator = jnp.sum(delta * delta, axis=(1, 2, 3))
    denominator = jnp.sum(group * group, axis=(1, 2, 3))
    floor = 1e-30 if group.dtype == jnp.float32 else 1e-300
    return jnp.max(
        jnp.sqrt(jnp.where(denominator > 0, numerator / jnp.maximum(denominator, floor), 0.0))
    )


# 直接单块 BDF1 启动、变步长 BDF2 和 DP-LUR 双时间推进。
class BDFControls(NamedTuple):
    dt: object
    a: object
    c: object
    cfl: object
    relaxation: object
    fd: object
    floor: object
    atol: object
    rtol: object
    sweeps: object
    maximum: object
    attempts: object
    require: object
    reuse: object
    endpoints: object


class BDFIteration(NamedTuple):
    current: object
    rhs: object
    defect: object
    rate: object
    delta: object
    action: object
    outer: object
    sweep: object
    component: object
    retries: object
    backtracks: object
    evaluations: object
    probes: object
    probe_retries: object
    cached: object
    raw_checked: object
    initial: object
    last: object
    merit: object
    converged: object
    done: object
    error: object
    first_rate: object
    first_direction: object
    first_h: object
    first_action: object
    first_delta: object
    trajectory: object


@jax.jit
def projection_error(data):
    q = jnp.zeros((5, *data.geo.inverse.shape), data.geo.inverse.dtype)

    def one(i, maximum):
        basis = jnp.zeros_like(q).at[i].set(1.0)

        def apply(v):
            return project_hydro(v, data.plan.faces, data.gas, data.plan.conservative)

        first = apply(basis)
        return jnp.maximum(maximum, jnp.max(abs(apply(first) - first)))

    return lax.fori_loop(0, 5, one, jnp.zeros((), q.dtype))


def admissible(q, gas, floor):
    rho = jnp.maximum(q[0], floor)
    v = q[1:4] / rho
    temperature = (q[4] / rho - 0.5 * flow_vars.dot(v, v)) / gas.cv
    return (
        jnp.all(jnp.isfinite(q))
        & jnp.all((q[0] > floor) & (temperature > floor))
        & jnp.all(q[5:] >= 0)
    )


def spectral(q, data, work, endpoints):
    g, gas = data.geo, data.gas
    h = (g.area.shape[-1] - q.shape[-1]) // 2
    area = g.area[..., h:-h, h:-h, h:-h]
    velocity = q[1:4] / q[0]
    temp = (q[4] / q[0] - 0.5 * flow_vars.dot(velocity, velocity)) / gas.cv
    sound = flow_vars.sqrt(temp) / gas.mach
    if data.viscous is not None:
        nu = (
            gas.mu0
            * temp
            * flow_vars.sqrt(temp)
            / (gas.sutherland + temp)
            / q[0]
            * data.diffusion_factor
        )
    rate = jnp.zeros_like(temp)
    metric = jnp.zeros_like(temp)
    for i, c in enumerate(area):
        spacing = g.spacing[i]
        squared = flow_vars.dot(c, c)
        k = flow_vars.sqrt(squared) * g.inverse / spacing
        rate += abs(flow_vars.dot(c, velocity)) * g.inverse / spacing + sound * k
        if data.viscous is not None:
            rate += 2.0 * nu * k * k
        if work is not None:
            metric += squared * (g.inverse / spacing) ** 2
    rate = jnp.maximum(jnp.where(endpoints, 2.0 * rate, rate), 1.0e-12)
    if work is None:
        return rate[None]
    if q.shape[0] == 6:
        root = flow_vars.sqrt(q[5] / q[0])
        delta = data.model.delta
        diffusion = 2.0 * (work.ck * delta * root) * data.model.factor * metric
        sink = 1.5 * work.ce * root / delta
        return (rate + (diffusion + sink))[None]

    rate += 2.0 * work.eddy * metric
    group = turbulence_ops.diffusion_bound(q, data, work.diffusivity) + work.source
    for i, c in enumerate(area):
        group += abs(flow_vars.dot(c, velocity)) * g.inverse / g.spacing[i]
    return jnp.concatenate((rate[None], group))


def bdf_scales(q, data):
    hydro = scales(q[:5])
    if data.model is None:
        return hydro

    free = (
        turbulence_ops.project_increment(q[5:], data.model.boundary.rows)
        if q.shape[0] == 7
        else q[5:]
    )
    return jnp.concatenate((hydro, jnp.maximum(1.0e-6, jnp.max(abs(free), axis=(1, 2, 3)))))


def linear_step(s, action, c, data):
    rate = expand(s.rate)
    coefficient = c.a + rate / c.cfl
    diagonal = coefficient + rate
    if s.current.shape[0] == 7:
        group = s.current[5:]
        relative = jnp.where(group > 0, abs(s.defect[5:]) / jnp.where(group > 0, group, 1.0), 0.0)
        diagonal = diagonal.at[5:].add(relative)
    return direct_project(
        s.delta + c.relaxation / diagonal * (s.defect - coefficient * s.delta + action), data
    )


def residual(q, rhs, accepted, previous, scale, c, data):
    defect = rhs - c.a * (q - accepted)
    defect += jnp.where(c.c != 0, c.c * (previous - accepted), 0.0)
    defect = direct_project(defect, data)
    size = state_norm(defect, scale)
    total = jnp.sum(parts(defect, scale))
    count = runtime_backend.extent(q.reshape(-1), 0).astype(q.dtype)
    return defect, c.dt * size, c.dt * flow_vars.sqrt(total / count)


@partial(jax.jit, static_argnames=('spec',))
def iterate_bdf(accepted, previous, data, c, spec):
    """一个 RHS 调用点。sweep=-1 初始求值，扫毕后以同一基态回溯。"""
    scale = bdf_scales(accepted, data)
    kw = accepted.shape[0] == 7
    sgs = accepted.shape[0] == 6
    hydro = data.model is None
    count = 3 if kw else 1
    zero = jnp.zeros_like(accepted)
    i = jnp.int32(0)
    f = jnp.zeros((), accepted.dtype)
    no = jnp.bool_(False)
    # 记录最近 256 轮的缺陷和累计计数。记录容量不限制伪时间步数。
    history = jnp.zeros((256, 5), accepted.dtype)
    initial = BDFIteration(
        accepted,
        zero,
        zero,
        zero[:count],
        zero,
        zero,
        i,
        i - 1,
        i,
        i,
        i,
        i,
        i,
        i,
        no,
        no,
        f,
        f,
        f,
        no,
        no,
        i,
        zero[:count],
        zero,
        jnp.zeros(count, accepted.dtype),
        zero,
        zero,
        history,
    )

    def body(s):
        base = s.sweep < 0
        inner = ~base & (s.sweep < c.sweeps)
        reuse = inner & c.reuse & s.cached & (s.component == 0)
        if kw:
            d, size, h = turbulence_ops.direction(s.current, s.delta, s.component, c.fd)
        else:
            d = s.delta
            size = state_norm(d, scale)
            h = c.fd / jnp.where(size > 0, size, 1.0)
        damping = jnp.ldexp(jnp.ones((), accepted.dtype), -s.retries)
        h *= damping
        trial = s.current + damping * s.delta
        if kw:
            trial = update(s.current, s.delta, damping)
        candidate = jnp.where(base, accepted, jnp.where(inner, s.current + h * d, trial))
        active = inner & ~reuse & (size != 0)
        bad = active & (~jnp.isfinite(size) | (kw & (h <= 0)))
        check = admissible(candidate, data.gas, c.floor)
        valid = base | ((s.retries < c.attempts) & jnp.where(inner & kw, True, check))
        need = valid & (~inner | active) & ~bad
        # 无组更新先求原候选 RHS，再边界化并重新求值。参考两次只计一次。
        raw = hydro & ~base & ~inner & ~s.raw_checked

        def evaluate(_):
            if hydro:
                q, err = lax.cond(raw, lambda: (candidate, i), lambda: prepare(candidate))
            elif sgs:
                q, err = lax.cond(inner, lambda: prepare(candidate), lambda: (candidate, i))
            else:
                q, err = candidate, i
            current, _, _, rhs, work, error = rhs_at(q, data, spec, err)
            if sgs:
                error = jnp.where(work.failed, jnp.int32(-206), error)

            def measure():
                defect, last, merit = residual(current, rhs, accepted, previous, scale, c, data)
                rate = spectral(current, data, work, c.endpoints)
                return defect, rate, last, merit

            defect, rate, last, merit = lax.cond(
                inner | raw, lambda: (s.defect, s.rate, f, f), measure
            )
            return current, rhs, defect, rate, last, merit, error

        def prepare(q):
            value, _, err = prepare_direct(q, data)
            return value, err

        current, rhs, defect, rate, last, merit, error = lax.cond(
            need, evaluate, lambda _: (s.current, s.rhs, s.defect, s.rate, f, f, i), None
        )

        def sweep():
            ok = ~active | (need & (error == 0))
            end = ok & (reuse | (s.component + 1 == count))
            old = jnp.where((s.component == 0) & ~reuse, zero, s.action)
            action = old + jnp.where(active, (rhs - s.rhs) / jnp.where(active, h, 1.0), 0.0)
            delta = linear_step(s, action, c, data)
            first = (s.outer == 0) & (s.sweep == 1) & ok
            exhausted = ~ok & (s.retries + 1 >= c.attempts)
            code = jnp.where(bad, jnp.int32(-202), jnp.where(exhausted, jnp.int32(-201), i))
            return s._replace(
                delta=jnp.where(end, delta, s.delta),
                action=jnp.where(ok, action, s.action),
                cached=s.cached | (active & ok),
                sweep=s.sweep + end.astype(i.dtype),
                component=jnp.where(end, i, s.component + ok.astype(i.dtype)),
                retries=jnp.where(ok, i, s.retries + 1),
                probe_retries=s.probe_retries + (~ok).astype(i.dtype),
                probes=s.probes + (active & ok).astype(i.dtype),
                error=jnp.where((error == -32) | ((error != 0) & (not kw)), error, code),
                first_direction=jnp.where(first, s.delta, s.first_direction),
                first_h=s.first_h.at[s.component].set(
                    jnp.where(first & active, h, s.first_h[s.component])
                ),
                first_action=jnp.where(first & end, action, s.first_action),
                first_delta=jnp.where((s.outer == 0) & end, delta, s.first_delta),
            )

        def assess():
            scale0 = jnp.where(base, last, s.initial)
            tolerance = c.atol + c.rtol * scale0
            converged = last <= tolerance
            good = base | (valid & (converged | (merit <= (1.0 - 1.0e-4 * damping) * s.merit)))
            outer = jnp.where(base, i, s.outer + 1)
            limit = outer >= c.maximum
            evaluated = s.evaluations + need.astype(i.dtype)
            row = jnp.stack((last, merit, s.backtracks, evaluated, s.probes)).astype(accepted.dtype)
            history = s.trajectory.at[outer % 256].set(row)

            def accept():
                failed = limit & ~converged & c.require
                return s._replace(
                    current=current,
                    rhs=rhs,
                    defect=defect,
                    rate=rate,
                    outer=outer,
                    sweep=i,
                    component=i,
                    retries=i,
                    raw_checked=no,
                    first_rate=jnp.where(base, rate, s.first_rate),
                    delta=zero,
                    action=zero,
                    cached=no,
                    initial=scale0,
                    last=last,
                    merit=merit,
                    converged=converged,
                    done=converged | limit,
                    evaluations=evaluated,
                    trajectory=history,
                    error=jnp.where(failed, jnp.int32(-204), i),
                )

            def reject():
                exhausted = s.retries + 1 >= c.attempts
                return s._replace(
                    retries=s.retries + 1,
                    raw_checked=no,
                    backtracks=s.backtracks + (s.retries < c.attempts).astype(i.dtype),
                    evaluations=evaluated,
                    error=jnp.where(exhausted, jnp.int32(-203), i),
                )

            out = lax.cond(good, accept, reject)
            out = lax.cond(raw & need, lambda: s._replace(raw_checked=jnp.bool_(True)), lambda: out)
            fault = jnp.where(error != 0, error, jnp.where(~jnp.isfinite(last), jnp.int32(-205), i))
            return out._replace(error=jnp.where(fault != 0, fault, out.error))

        return lax.cond(inner, sweep, assess)

    return lax.while_loop(lambda s: ~s.done & (s.error == 0), body, initial)


class BDF2DPLUR:
    def __init__(self, s):
        self.solver = s
        self.parameters = settings_api.bdf2_parameters(s.options['method_parameters'], s.dtype)
        if (
            s.direct
            and s.bc['block'].regions
            and float(projection_error(direct_domain(s, s.time))) > 5.0e-13
        ):
            raise NotImplementedError(
                'BDF2_DPLUR requires idempotent wall/corner constraints; nonorthogonal slip corners need a coupled projector'
            )
        self.previous = None
        self.previous_groups = None
        self.previous_dt = 0.0
        self.diagnostics = {}

    def step(self, dt, *, time=None):
        s, par = self.solver, self.parameters
        end = (s.time if time is None else time) + dt
        a, _, c = settings_api.bdf2_coefficients(dt, self.previous_dt)
        control = BDFControls(
            s.dtype(dt),
            s.dtype(a),
            s.dtype(c),
            *(
                s.dtype(par[k])
                for k in ('pseudo_cfl', 'relaxation', 'fd_epsilon', 'state_floor', 'atol', 'rtol')
            ),
            *(
                np.int32(index(par[k]))
                for k in ('inner_sweeps', 'max_pseudo_steps', 'max_backtracks')
            ),
            np.bool_(par['require_convergence']),
            np.bool_(par['probe_reuse']),
            np.bool_(not s.direct or bool(s.bc['block'].regions)),
        )
        control = device_controls(self, control)
        if s.direct:
            data = direct_domain(s, end)
            accepted = s.q['block']
            if s.model is not None:
                accepted = jnp.concatenate((accepted, s.model.group_q['block']))
            previous = accepted
            if self.previous_dt:
                previous = (
                    self.previous
                    if s.model is None
                    else jnp.concatenate((self.previous, self.previous_groups))
                )
            it = self.iteration = iterate_bdf(accepted, previous, data, control, s.spec)
        else:
            data, it = execute(self, control, steady=False, end=end)
        # 先统一发起诊断量的异步回读。整场和完整迭代历史始终留在设备。
        names = (
            'error',
            'outer',
            'evaluations',
            'last',
            'initial',
            'converged',
            'backtracks',
            'merit',
            'probes',
            'done',
        )
        it = it._replace(**jax.device_get({k: getattr(it, k) for k in names}))
        code = int(it.error)
        self.diagnostics = dict(
            pseudo_steps=int(it.outer),
            rhs_evaluations=int(it.evaluations),
            scaled_defect=float(it.last),
            initial_defect=float(it.initial),
            converged=bool(it.converged),
            startup=self.previous_dt == 0.0,
            physical_dt=dt,
            backtracks=int(it.backtracks),
            rms_defect=float(it.merit),
            probe_evaluations=int(it.probes),
            accepted_unconverged=bool(it.done) and not bool(it.converged) and not code,
        )
        if code == -201:
            raise exchanges.InvalidStateError('No admissible matrix-free perturbation')
        if code == -206:
            raise wmles.WallModelFailure(
                'WMLES coupling rejects failed wall model output before touching the RHS'
            )
        if code == -202 or code == -205:
            raise exchanges.InvalidStateError('Nonfinite implicit increment or defect')
        if code == -203:
            # 回溯用尽时参考只更新本轮的 RHS 与回溯计数，探针数仍是轮首快照。
            self.diagnostics['probe_evaluations'] = int(it.trajectory[int(it.outer) % 256, 4])
            raise exchanges.InvalidStateError(
                'No admissible residual-decreasing pseudo-time update '
                f'(BDF2 defect {float(it.last):.6g} at pseudo step {int(it.outer)})'
            )
        if code == -204:
            raise exchanges.InvalidStateError(
                f'BDF2_DPLUR physical defect not converged: {float(it.last):.6g} after '
                f'{par["max_pseudo_steps"]} pseudo steps'
            )
        boundary_ops.verify(code if s.direct or code < 0 else code & 511, next(iter(s.bc.values())))
        if s.direct:
            q, p, err = commit(it.current, data)
            boundary_ops.verify(err, s.bc['block'])
            self.previous = s.q['block']
            if s.model is not None:
                self.previous_groups = s.model.group_q['block']
                s.model.group_q = s.model.group_eval = {'block': q[5:]}
            s.q = {'block': q[:5]}
            s.p = {'block': p}
        else:
            accept_bdf(self, data, it)
        self.previous_dt = dt
        s.time = end
        s.step_count += 1
        return dt
