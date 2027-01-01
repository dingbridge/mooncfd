"""WMLES 壁面采样、平衡壁模求解及显式和隐式壁面通量耦合。"""

import warnings
from dataclasses import dataclass, field
from functools import partial
from operator import mul, truediv

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

from . import backend as runtime_backend
from . import bc as boundary_ops
from . import grid as mesh_grid
from . import variables as flow_vars
from . import viscous as viscous_ops


# 等温壁与外层 KSGS 的耦合。装配时确定壁柱，求值时只采样当前候选态。
def columns(grid, regions):
    faces = {}
    for r in regions:
        if r.type != 'wall':
            continue
        t = r.parameters['temperature']
        if t <= 0:
            raise ValueError(f'WMLES supports isothermal walls only ({r.name} on {r.face})')
        if grid.shape[2 - r.axis] < 4:
            raise ValueError(f'WMLES wall face {r.face} needs axis depth >= 4')
        wall = faces.setdefault((r.face, r.axis, r.side), {})
        for i in range(r.start[0], r.stop[0]):
            for j in range(r.start[1], r.stop[1]):
                if wall.setdefault((i, j), t) != t:
                    raise ValueError(
                        f'Overlapping wall regions with different temperatures on {r.face}'
                    )
    return faces


def geometry(solver, name, parameters, roots):
    geo = solver.assembly.geometry[name]
    vg = solver.vg[name]
    g, dtype = geo.grid, solver.dtype
    walls = columns(g, solver.bc[name].regions)
    if not walls:
        return {}
    xyz = geo.coordinate_authority if geo.conservative is None else geo.conservative.authority
    xyz = np.asarray(xyz, dtype=dtype).reshape(3, -1)
    inv = geo.inverse_jacobian[g.interior].ravel()
    requested = parameters['exchange_height']
    cells = parameters['exchange_cells']
    rows = []
    for (face, axis, high), wall in sorted(walls.items()):
        dim = 2 - axis
        depth = g.shape[dim]
        sign = -1 if high else 1
        pairs = sorted(wall)
        if not pairs:
            continue
        count = len(pairs)
        base = np.insert(np.array(pairs, np.int64), dim, depth - 1 if high else 0, axis=1)
        ids = np.ravel_multi_index(tuple(base.T), g.shape)
        if solver.direct:
            owners = zip(np.zeros(count, int), ids)
        else:
            owners = zip(*mesh_grid.resolve_owners(solver.mesh, name, tuple(base.T)))
        for root in owners:
            if roots.setdefault(root, axis) != axis:
                raise ValueError(
                    'WMLES does not support a wall corner shared by differently oriented wall faces'
                )
        padded = np.ravel_multi_index(tuple((base + g.halo).T), g.padded_shape)
        stride = int(np.prod(g.padded_shape[dim + 1 :]))
        q = depth - 1 if high else 1
        left = padded - (stride if high else 0)
        right = left + stride
        stencil = left[:, None] + np.arange(-3, 5)[None, :] * stride
        weights = np.asarray(vg.weights[axis])[:, q]
        # 对齐参考的设备 gather 再拷到主机的分量优先布局。np.dot 的三项
        # 归约顺序受步幅影响，临界高度相差 1 ulp 就可能选到下一层。
        gathered = np.asarray(vg.curl[axis]).reshape(3, -1)[:, stencil.ravel()]
        areas = np.ascontiguousarray(gathered).reshape(3, count, 8).transpose(1, 2, 0)
        face_vector = np.einsum('k,nkj->nj', weights, areas)
        magnitude = np.linalg.norm(face_vector, axis=1)
        if not (np.isfinite(magnitude) & (magnitude > 0)).all():
            raise ValueError(f'WMLES wall face {face}: degenerate face-area vector')
        normal = sign * face_vector / magnitude[:, None]
        metrics = geo.area_vectors[axis].reshape(3, -1)[:, padded].T
        if not (np.sum(sign * normal * metrics, axis=1) > 0).all():
            raise ValueError(
                f'WMLES wall face {face}: face normal disagrees with the metric area orientation'
            )
        exchange = np.empty(count, np.int64)
        heights = np.empty(count, dtype)
        for i, node in enumerate(padded):
            for layer in range(1, depth - 1):
                point = node + sign * layer * stride
                h = float(np.dot(xyz[:, point] - xyz[:, node], normal[i]))
                if h > 0 and (layer == cells if requested is None else h >= requested):
                    exchange[i], heights[i] = point, h
                    break
            else:
                raise ValueError(
                    f'WMLES wall face {face}: no admissible exchange node (cells={cells}, height={requested}, axis depth={depth})'
                )
        free = base.copy()
        free[:, dim] += sign
        free_ids = np.ravel_multi_index(tuple(free.T), g.shape)
        rows.append(
            dict(
                wall=ids,
                free=free_ids,
                axis=np.full(count, axis),
                q=np.full(count, q),
                p0=left,
                left=left,
                right=right,
                inv_free=inv[free_ids],
                side=np.full(count, -sign),
                spacing=np.full(count, geo.spacing[axis], dtype),
                exchange_padded=exchange,
                heights=heights,
                n_hat=normal,
                area_n=sign * magnitude,
                temperature=np.array([wall[p] for p in pairs], dtype),
                stencil=stencil,
                weights=np.broadcast_to(weights, (count, 8)),
                areas=areas,
                delta=(xyz[:, right] - xyz[:, left]).T,
            )
        )
    if not rows:
        return {}
    data = {key: np.concatenate([r[key] for r in rows]) for key in rows[0]}
    if np.unique(data['free']).size != len(data['free']):
        raise ValueError('WMLES layout has a free node serving two wall faces')
    return boundary_ops.device(data, dtype)


@jax.jit
def sample_wall(p, exchange):
    state = jnp.take(p.reshape(5, -1), exchange, axis=1, mode='clip')
    return state[1:4].T, state[0], state[4]


@jax.jit
def face_flux(sampled, p, heat, wall):
    # 先按壁面模板采样，只在取出的八个节点上展开对称应力。
    (stencil, *_), weights, areas, delta = wall
    samples, fields = sampled
    values = viscous_ops.stress_rows(samples)
    projected = sum(values[j] * areas[:, :, j] for j in range(3))
    result = sum(projected[:, :, k] * weights[:, k] for k in range(8))
    if fields is None:
        return result
    pair = stencil[:, 3:5]
    state = jnp.take(p.reshape(5, -1)[1:], pair, axis=1, mode='clip')
    avg = 0.5 * (fields[:, :, 0] + fields[:, :, 1])
    error = state[:, :, 1] - state[:, :, 0]
    for j in range(3):
        error -= avg[j:12:3] * delta[:, j]
    a = 0.5 * (areas[:, 3] + areas[:, 4]).T
    aa = sum(v * v for v in a)
    ad = sum(a[j] * delta[:, j] for j in range(3))
    dot = sum(a[j] * error[j] for j in range(3))
    correction = avg[12] * (aa * error[:3] + a * dot / 3.0) / ad
    work = sum(0.5 * (state[j, :, 0] + state[j, :, 1]) * correction[j] for j in range(3))
    return result + jnp.stack((*correction, work + heat * avg[12] * error[3] * aa / ad))


@jax.jit
def replace_flux(rhs, current, normal, area, tau, heat, free, side, inverse, spacing, sgs=None):
    if sgs is not None:
        current = current + sgs
    normal_flux = sum(current[j] * normal[:, j] for j in range(3))
    tangent = current[:3] - normal.T * normal_flux
    change = jnp.stack((*(area * tau.T - tangent), area * heat.ravel() - current[3]))
    update = side * inverse * change / spacing
    result = (
        rhs.reshape(5, -1)
        .at[1:, free]
        .add(update, mode='drop', wrap_negative_indices=False, unique_indices=True)
        .reshape(rhs.shape)
    )
    return result if sgs is None else (result, current)


@jax.jit
def finite_solution(tau, heat, shear):
    return jnp.all(jnp.isfinite(tau)) & jnp.all(jnp.isfinite(heat)) & jnp.all(jnp.isfinite(shear))


class WallCoupling:
    def __init__(self, solver, name, parameters, roots):
        self.block, self.owner = name, solver
        self.parameters = parameters
        data = geometry(solver, name, parameters, roots)
        self.count = len(data.get('free', ()))
        self.__dict__.update(data)
        self.last_solution = None
        self.model = EquilibriumWallModel(
            solver.configuration.physics,
            **{
                k: v
                for k, v in parameters.items()
                if k not in ('exchange_cells', 'exchange_height')
            },
        )
        self.f_molecular = self.f_sgs = self.f_current = jnp.zeros((4, self.count), solver.dtype)

    def solve(self, primitive):
        v, rho, temperature = sample_wall(primitive, self.exchange_padded)
        sol = self.model.solve(v, self.n_hat, rho, temperature, self.heights, self.temperature)
        return self.accept(sol)

    def accept(self, sol):
        outputs = (sol.status, sol.tau, sol.q_wall, sol.tau_wall)
        verified = getattr(sol, '_verified', None)
        if verified is None or any(a is not b for a, b in zip(outputs, verified)):
            status = np.asarray(sol.status)
            bad = np.flatnonzero(status)
            if bad.size or not bool(finite_solution(sol.tau, sol.q_wall, sol.tau_wall)):
                text = ', '.join(f'#{i}={_STATUS_TEXT[int(status[i])]}' for i in bad[:8])
                raise WallModelFailure(
                    f'WMLES coupling rejects failed wall model output before touching the RHS: {bad.size or "nonfinite"} of {self.count} samples on block {self.block}: {text}'
                )
        self.last_solution = sol
        return sol

    @property
    def face_stencil(self):
        return (self.stencil, self.wall, self.free, self.side), self.weights, self.areas, self.delta

    def audit_part(self, stress, energy, grad, viscosity, heat, p):
        """独立诊断可指定扰动后的应力、梯度和黏度。"""
        s, n = self.owner, self.block
        h = (p.shape[-1] - viscosity.shape[-1]) // 2
        tensor = viscous_ops.pack_tensor(
            stress, energy, grad, viscosity, s.vg[n], s.bc[n].plan.periodic, h
        )
        return face_flux(
            viscous_ops.sample_tensor(tensor, self.stencil), p, heat, self.face_stencil
        )

    def apply(self, rhs, primitive, *, tau_wall=None, q_wall=None):
        if not self.count:
            return rhs
        if tau_wall is None or q_wall is None:
            sol = self.solve(primitive)
            tau_wall, q_wall = sol.tau_wall, sol.q_wall
        result, self.f_current = replace_flux(
            rhs,
            self.f_molecular,
            self.n_hat,
            self.area_n,
            tau_wall,
            q_wall,
            self.free,
            self.side,
            self.inv_free,
            self.spacing,
            self.f_sgs,
        )
        return result


@jax.jit
def replay(stress, energy, grad, viscosity, vg, indices, p):
    h = (p.shape[-1] - viscosity.shape[-1]) // 2
    return viscous_ops.pack_tensor(stress, energy, grad, viscosity, vg, indices, h, compact=False)


def build(solver, models, parameters):
    roots = {}
    plans = {}
    for n, m in models.items():
        m.wall_parameters = parameters
        m.coupling = plans[n] = WallCoupling(solver, n, parameters, roots)
    if not any(c.count for c in plans.values()):
        raise ValueError('WMLES requires at least one isothermal wall region')
    solver.wmles_couplings = plans
    return plans


# 隐式试步只传递壁面模板、静态节点数和当前阶段需要的物性参数。
@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class Wall:
    stencil: tuple
    geometry: object
    parameters: object
    nodes: int = field(metadata={'static': True})


def wall_arguments(w):
    model = w.model
    values = dict(
        coefficient=model.mu_coefficient,
        sb=model.sutherland,
        cp=model.cp,
        pr=model.prandtl,
        prt=model.prt,
        kappa=model.kappa,
        aplus=model.a_plus,
        fixed=model.constant_viscosity or 0.0,
        power=model.grid_power,
        tol=model.tolerance,
    )
    params = {k: model.dtype(v) for k, v in values.items()}
    params['max_iter'] = np.int32(model.max_iterations)
    keys = (
        'exchange_padded',
        'n_hat',
        'heights',
        'temperature',
        'area_n',
        'free',
        'side',
        'inv_free',
        'spacing',
    )
    return Wall(w.face_stencil, {k: getattr(w, k) for k in keys}, params, model.nodes)


def wall_rhs(wall, p, rhs, faces):
    g = wall.geometry
    v, rho, t = sample_wall(p, g['exchange_padded'])
    sol = equilibrium(
        v, g['n_hat'], rho, t, g['heights'], g['temperature'], wall.parameters, wall.nodes, False
    )
    failed = jnp.any(sol['status'] != 0)
    for key in ('tau', 'tau_wall', 'q_wall'):
        failed |= ~jnp.all(jnp.isfinite(sol[key]))

    current = faces[0] + faces[1]
    result = replace_flux(
        rhs,
        current,
        g['n_hat'],
        g['area_n'],
        sol['tau_wall'],
        sol['q_wall'].ravel(),
        g['free'],
        g['side'],
        g['inv_free'],
        g['spacing'],
    )
    return result, failed


# 静止等温壁的平衡壁模。批内各样本分别停止迭代、回溯和重试。
class WallModelFailure(RuntimeError):
    """壁模打靶失败，消息中列出样本和状态。"""


_STATUS_TEXT = {
    0: 'converged',
    1: 'max_iterations_exhausted',
    2: 'nonfinite_intermediate',
    3: 'nonphysical_integration',
    4: 'newton_no_admissible_step',
    8: 'degenerate_input',
}


@dataclass
class WallModelSolution:
    tau: object
    tau_wall: object
    q_wall: object
    u_t: object
    normal: object
    iterations: object
    status: object
    exchange_height: object
    profiles: dict | None = None
    retries: object = None

    def summary(self):
        host = np.asarray(self.status)
        counts = {text: int((host == k).sum()) for k, text in _STATUS_TEXT.items()}
        return dict(
            count=host.size,
            **counts,
            max_iterations_used=int(self.iterations.max()) if host.size else 0,
        )


def viscosity(t, params, div=truediv, root=flow_vars.sqrt):
    c, sb, fixed = params['coefficient'], params['sb'], params['fixed']
    return jnp.where(fixed > 0, fixed, div(c * root(t * t * t), sb + t))


def _trajectory(tau, flux, h, tw, temperature, rho, params, profiles, *, mosaic=False):
    """打靶与剖面共用 RK4、单精度补偿和每个区间末的物性检查。"""
    single = tau.dtype == jnp.float32
    root = jnp.sqrt if mosaic else flow_vars.sqrt
    six = 6.0 if mosaic else lax.optimization_barrier(jnp.asarray(6.0, tau.dtype))
    cp, pr, prt = params['cp'], params['pr'], params['prt']
    kappa, aplus = params['kappa'], params['aplus']

    # 双精度设备核的 Pr、Pr_t 和 A+ 沿壁柱不变。每列各算一次倒数，
    # 省去每段四个斜率的重复除法。单精度保留原除法的舍入次序。
    scale = truediv
    if mosaic and not single:
        pr, prt, aplus = 1.0 / pr, 1.0 / prt, 1.0 / aplus
        scale = mul

    def rates(y, u, t):
        mu = viscosity(t, params, root=root)
        rt = root((rho * temperature / t) * tau)
        damp = 1.0 - jnp.exp(scale(-(y * rt / mu), aplus))
        mut = jnp.where(kappa > 0.0, kappa * y * rt * damp * damp, 0.0)
        return tau / (mu + mut), (flux - u * tau) / (cp * (scale(mu, pr) + scale(mut, prt)))

    def rk4(u, t, interval):
        s0, s1 = interval
        y, dy = s0 * h, (s1 - s0) * h
        half = 0.5 * dy
        a, b = rates(y, u, t)
        c, d = rates(y + half, u + half * a, t + half * b)
        e, f = rates(y + half, u + half * c, t + half * d)
        g, i = rates(y + dy, u + dy * e, t + dy * f)
        # FP32 以舍入后的 1/6 乘 dy。非二进制整倍的
        # 交换高度下，直接除 6 会在首区间造成 1 ulp，进而改变重试分支。
        factor = dy * jnp.float32(1.0 / 6.0) if single else dy / six
        return factor * (a + 2.0 * c + 2.0 * e + g), factor * (b + 2.0 * d + 2.0 * f + i)

    def kahan(value, increment, error):
        corrected = increment - error
        updated = value + corrected
        return updated, (updated - value) - corrected

    def advance(carry, interval):
        u, thermal, ok, cu, ct = carry
        du, dt = rk4(u, tw + thermal if single else thermal, interval)
        if single:
            # 避免小温升反复加到壁温上，速度和温差各自保留补偿项。
            u, cu = kahan(u, du, cu)
            thermal, ct = kahan(thermal, dt, ct)
            t = tw + thermal
        else:
            u, t = u + du, thermal + dt
            thermal = t
        # Mosaic 采用有序比较，同时排除 NaN、无穷大和非正温度。
        ok = ok & (abs(u) < jnp.inf) & (t < jnp.inf) & (t > 0)
        trace = (jnp.broadcast_to(interval[1] * h, tau.shape), u, t) if profiles else None
        return (u, thermal, ok, cu, ct), trace

    zero = jnp.zeros_like(tau)
    start_t = zero if single else jnp.broadcast_to(tw, tau.shape)
    error = zero if single else None
    start = (zero, start_t, jnp.ones_like(tau, bool), error, error)
    return start, advance


def integrate(tau, flux, h, tw, temperature, rho, nodes, params, profiles=False, *, shooting=False):
    """仅 FP32 打靶内部返回温差。默认端点和所有剖面仍为绝对温度。"""
    single = tau.dtype == jnp.float32
    difference = single and shooting
    if tau.size and runtime_backend.use_mosaic():
        return _wall_trajectory(
            tau, flux, h, tw, temperature, rho, nodes, params, profiles, difference=difference
        )

    start, advance = _trajectory(tau, flux, h, tw, temperature, rho, params, profiles)
    (u, thermal, ok, _, _), trace = lax.scan(advance, start, (nodes[:-1], nodes[1:]))
    t = tw + thermal if single and not difference else thermal
    return (u, t, ok), trace


def _wall_trajectory(tau, flux, h, tw, temperature, rho, nodes, params, profiles, *, difference):
    """每个线程独立积分一列，差商批次映射到第二个网格维度。"""
    from .mosaic import LAYOUT, PARAMS, WIDTH, lanes, mg, read, write

    n, steps = h.size, nodes.size - 1
    rows = tau.size // n
    data = jax.ShapeDtypeStruct((rows, n), tau.dtype)
    outputs = (data, data, jax.ShapeDtypeStruct((rows, n), jnp.int32))
    if profiles:
        outputs += (jax.ShapeDtypeStruct((steps, rows, n), tau.dtype),) * 3
    keys = ('cp', 'pr', 'prt', 'kappa', 'aplus', 'coefficient', 'sb', 'fixed')

    @mg.kernel(
        grid=((n + WIDTH - 1) // WIDTH, rows),
        grid_names=('block', 'row'),
        compiler_params=PARAMS,
        out_type=outputs,
    )
    def wall_rk4(
        stress, heat, height, wall, temp, density, grid, constants, u_out, t_out, ok_out, *traces
    ):
        row = lax.axis_index('row')
        raw = lax.axis_index('block') * WIDTH + lanes()
        i, valid = jnp.minimum(raw, n - 1), raw < n
        twall = read(wall, i)
        model = {k: x[()] for k, x in zip(keys, constants)}
        start, advance = _trajectory(
            read(stress.at[row], i),
            read(heat.at[row], i),
            read(height, i),
            twall,
            read(temp, i),
            read(density, i),
            model,
            profiles,
            mosaic=True,
        )

        # fori_loop 的初值和每次迭代结果需使用相同的逐线程布局。
        start = jax.tree.map(lambda x: mg.layout_cast(x, LAYOUT), start)

        def step(j, carry):
            state, trace = advance(carry, (grid[j], grid[j + 1]))
            if profiles:
                for dst, value in zip(traces, trace):
                    write(dst.at[j, row], i, value, valid)
            return state

        u, thermal, ok, _, _ = lax.fori_loop(jnp.int32(0), jnp.int32(steps), step, start)
        t = twall + thermal if tau.dtype == jnp.float32 and not difference else thermal
        write(u_out.at[row], i, u, valid)
        write(t_out.at[row], i, t, valid)
        write(ok_out.at[row], i, ok.astype(jnp.int32), valid)

    u, t, ok, *traces = wall_rk4(
        tau.reshape(rows, n),
        flux.reshape(rows, n),
        h.ravel(),
        tw.ravel(),
        temperature.ravel(),
        rho.ravel(),
        nodes,
        tuple(params[k] for k in keys),
    )
    trace = tuple(x.reshape(steps, *tau.shape) for x in traces) if profiles else None
    return (u.reshape(tau.shape), t.reshape(tau.shape), ok.reshape(tau.shape).astype(bool)), trace


def molecular_guess(speed, h, tw, temperature, initial, params):
    # 用速度作积分变量。32 个中点的分子黏度只用于第二次打靶的起点。
    pr, cp = params['pr'], params['cp']
    b = 0.5 * speed + cp * (temperature - tw) / (pr * speed)

    def midpoint(j, carry):
        s, ok = carry
        u = (j.astype(speed.dtype) + 0.5) * speed / 32.0
        t = tw + (pr / cp) * (b * u - 0.5 * u * u)
        return s + viscosity(t, params), ok & (t > 0) & jnp.isfinite(t)

    s, ok = lax.fori_loop(0, 32, midpoint, (jnp.zeros_like(speed), speed > 1.0e-12))
    tau = s * speed / (32.0 * h)
    flux = b * tau
    ok = ok & jnp.isfinite(tau) & jnp.isfinite(flux) & (tau >= 0)
    return jnp.where(ok, tau, initial[0]), jnp.where(ok, flux, initial[1])


def shoot(inputs, guess, targets, scales, params, active):
    """两参数差商 Newton。只接受切应力非负、全轨迹有效的试探步。"""
    speed, temperature = targets
    su, st, stau, sf = scales
    tol = params['tol']
    single = speed.dtype == jnp.float32
    epsilon = 1.0e-4 if single else 1.0e-6
    singular = 1.0e-30 if single else 1.0e-300

    # 差商和收敛判据与打靶端点使用同一温标。
    tw = inputs[1]
    target_t = temperature - tw if single else temperature

    def endpoint(tau, flux):
        return integrate(tau, flux, *inputs, params, shooting=True)[0]

    def status(ue, te, valid, used):
        converged = (abs(ue - speed) <= tol * su) & (abs(te - target_t) <= tol * st)
        return jnp.where(
            ~valid, 3, jnp.where(converged, 0, jnp.where(used >= params['max_iter'], 1, -1))
        ).astype(jnp.int32)

    tau, flux = guess
    ue, te, ok = endpoint(tau, flux)
    used = active.astype(jnp.int32)
    code = jnp.where(active, status(ue, te, ok, used), jnp.int32(8))

    def newton(carry):
        tau, flux, ue, te, used, code = carry
        et = epsilon * jnp.maximum(tau, stau)
        ef = epsilon * jnp.maximum(abs(flux), sf)
        us, ts, valid = endpoint(jnp.stack((tau + et, tau)), jnp.stack((flux, flux + ef)))
        a11, a21 = (us[0] - ue) / et, (ts[0] - te) / et
        a12, a22 = (us[1] - ue) / ef, (ts[1] - te) / ef
        det = a11 * a22 - a12 * a21
        r1, r2 = ue - speed, te - target_t
        dt = -(a22 * r1 - a12 * r2) / det
        df = -(-a21 * r1 + a11 * r2) / det
        finite = jnp.isfinite(det) & (abs(det) > singular) & jnp.isfinite(dt) & jnp.isfinite(df)
        code = jnp.where((code < 0) & ~(valid[0] & valid[1]), jnp.int32(3), code)
        code = jnp.where((code < 0) & ~finite, jnp.int32(2), code)

        def search(test):
            k, step, pending, values = test
            tn, fn = tau + step * dt, flux + step * df
            un, temp, good = endpoint(tn, fn)
            accept = pending & (tn >= 0.0) & good
            values = tuple(jnp.where(accept, y, x) for x, y in zip(values, (tn, fn, un, temp)))
            return k + 1, step * 0.5, pending & ~accept, values

        _, _, pending, values = lax.while_loop(
            lambda t: (t[0] < 10) & jnp.any(t[2]),
            search,
            (jnp.int32(0), jnp.asarray(1.0, speed.dtype), code < 0, (tau, flux, ue, te)),
        )
        code = jnp.where(pending, jnp.int32(4), code)
        used = used + (code < 0).astype(jnp.int32)
        code = jnp.where(
            code < 0, status(values[2], values[3], jnp.ones_like(code, bool), used), code
        )
        return *values, used, code

    result = lax.while_loop(lambda x: jnp.any(x[-1] < 0), newton, (tau, flux, ue, te, used, code))
    tau, flux, ue, te, used, code = result
    return tau, flux, ue, tw + te if single else te, used, code


def dot(a, b):
    return a[:, 0] * b[:, 0] + a[:, 1] * b[:, 1] + a[:, 2] * b[:, 2]


@partial(jax.jit, static_argnames=('count', 'profiles', 'diagnostics'))
def equilibrium(
    velocity, normal, rho, temperature, h, tw, params, count, profiles, diagnostics=False
):
    lengths = flow_vars.sqrt(dot(normal, normal))
    unit = normal / lengths[:, None]
    mu = viscosity(tw, params)
    valid = (lengths > 1.0e-12) & jnp.isfinite(lengths) & jnp.isfinite(mu)
    if diagnostics:
        checks = input_checks(velocity, normal, rho, temperature, h, tw)
        # 任一输入不合法时整批跳过打靶。主机按原次序报告首错，不提交重试计数。
        valid &= jnp.all(checks)
    lam = params['cp'] * (mu / params['pr'])
    tangential = velocity - dot(velocity, unit)[:, None] * unit
    speed = flow_vars.sqrt(dot(tangential, tangential))
    direction = jnp.where((speed > 0)[:, None], tangential / speed[:, None], 0.0)
    delta = temperature - tw
    tau0 = mu * speed / h
    flux0 = lam * delta / h + 0.5 * tau0 * speed
    scales = (
        jnp.maximum(speed, 1.0e-12),
        abs(delta) + mu * speed * speed / (2.0 * lam) + 1.0e-12,
        jnp.maximum(tau0, 1.0e-12),
        jnp.maximum(lam * abs(delta) / h, 1.0e-12),
    )
    n = lax.optimization_barrier(jnp.asarray(count, velocity.dtype))
    nodes = (jnp.arange(count + 1, dtype=velocity.dtype) / n) ** params['power']
    inputs = (h, tw, temperature, rho, nodes)

    def attempt(state):
        k, previous_t, previous_f, used, code, retries = state
        pending = (code >= 1) & (code <= 4)
        initial = (tau0, flux0)
        guess = lax.cond(
            k == 0,
            lambda: initial,
            lambda: molecular_guess(speed, h, tw, temperature, initial, params),
        )
        t, f, _, _, iters, result = shoot(
            inputs, guess, (speed, temperature), scales, params, pending
        )
        keep = pending & ((k == 0) | (result == 0))
        retries = jnp.where(
            (k == 1) & pending, jnp.where(result == 0, jnp.int32(1), jnp.int32(2)), retries
        )
        return (
            k + 1,
            jnp.where(keep, t, previous_t),
            jnp.where(keep, f, previous_f),
            used + jnp.where(keep, iters, 0),
            jnp.where(keep, result, code),
            retries,
        )

    empty = jnp.zeros_like(speed, dtype=jnp.int32)
    start = (
        jnp.int32(0),
        jnp.zeros_like(speed),
        jnp.zeros_like(speed),
        empty,
        jnp.where(valid, jnp.int32(1), jnp.int32(8)),
        empty,
    )
    _, tau, flux, used, code, retries = lax.while_loop(
        lambda x: (x[0] < 2) & jnp.any((x[4] >= 1) & (x[4] <= 4)), attempt, start
    )
    prof = None
    if profiles:
        _, trace = integrate(tau, flux, *inputs, params, profiles=True)
        zeros = jnp.zeros_like(tw)
        prof = {
            key: jnp.where(
                (code == 0)[:, None], jnp.concatenate((first[:, None], values.T), axis=1), 0.0
            )
            for key, first, values in zip(('y', 'U', 'T'), (zeros, zeros, tw), trace)
        }
    fields = dict(
        tau=tau,
        tau_wall=tau[:, None] * direction,
        q_wall=flux,
        u_t=jnp.where(valid[:, None], tangential, 0.0),
        normal=unit,
        iterations=used,
        status=code,
        exchange_height=h,
        profiles=prof,
        retries=retries,
    )
    if not diagnostics:
        return fields
    # 保留各柱的状态和重试明细供查询。正常路径只回读定长诊断。
    finite = jnp.all(jnp.isfinite(tau)) & jnp.all(jnp.isfinite(flux))
    finite &= jnp.all(jnp.isfinite(fields['tau_wall']))
    summary = jnp.stack(
        (
            jnp.sum(retries == 1, dtype=jnp.int32),
            jnp.sum(retries == 2, dtype=jnp.int32),
            jnp.any(code != 0),
            finite,
        )
    )
    return fields, jnp.concatenate((checks.astype(jnp.int32), summary))


_tolerance_warned = False


@jax.jit
def input_checks(v, n, rho, t, h, tw):
    # 一次回读按参数顺序排列的十项判据。长度检查仍在主机完成。
    finite = [jnp.all(jnp.isfinite(x)) for x in (v, n)]
    for x in (rho, t, h, tw):
        finite.extend((jnp.all(jnp.isfinite(x)), jnp.all(x > 0)))
    return jnp.stack(finite)


def positive_batch(value, name, count, dtype):
    x = jnp.asarray(value, dtype=dtype)
    if x.shape != (count,):
        raise ValueError(f'{name} must be a length-{count} 1-D array, got shape {x.shape}')
    if not bool(jnp.all(jnp.isfinite(x))):
        raise ValueError(f'{name} contains non-finite values')
    if not bool(jnp.all(x > 0)):
        raise ValueError(f'{name} must be strictly positive')
    return x


class EquilibriumWallModel:
    def __init__(
        self,
        physics,
        *,
        kappa=0.4,
        a_plus=17.0,
        prt=0.9,
        nodes=128,
        grid_power=2.0,
        max_iterations=50,
        tolerance=1.0e-10,
        constant_viscosity=None,
        raise_on_failure=True,
    ):
        self.physics = physics
        self.dtype = np.float64 if jax.config.x64_enabled else np.float32
        self.nodes, self.max_iterations = int(nodes), int(max_iterations)
        self.kappa = float(kappa)
        if not np.isfinite(self.kappa) or self.kappa < 0:
            raise ValueError('kappa must be finite and >= 0 (0 = molecular limit)')

        def positive(x, name):
            x = float(x)
            if not np.isfinite(x) or x <= 0:
                raise ValueError(f'{name} must be finite and > 0')
            return x

        self.a_plus = positive(a_plus, 'a_plus')
        self.prt = positive(prt, 'prt')
        if self.nodes < 8:
            raise ValueError('nodes must be >= 8')
        self.grid_power = positive(grid_power, 'grid_power')
        if self.max_iterations < 1:
            raise ValueError('max_iterations must be >= 1')
        self.tolerance = positive(tolerance, 'tolerance')
        if self.dtype == np.float32 and self.tolerance < 1.0e-6:
            global _tolerance_warned
            if not _tolerance_warned:
                _tolerance_warned = True
                warnings.warn(
                    f'FP32: WMLES wall-model tolerance={self.tolerance:g} 低于 FP32 经验下限,已抬到 1e-06',
                    RuntimeWarning,
                    stacklevel=2,
                )
            self.tolerance = 1.0e-6
        self.constant_viscosity = (
            None
            if constant_viscosity is None
            else positive(constant_viscosity, 'constant_viscosity')
        )
        self.raise_on_failure = bool(raise_on_failure)
        self.mu_coefficient = float(physics.viscosity_coefficient)
        self.sutherland = float(physics.sutherland_temperature)
        self.cp = float(physics.cp)
        self.prandtl = float(physics.prandtl)
        self.batch_retried_ok = self.batch_retried_failed = 0
        self.retried_ok_total = self.retried_failed_total = self.retry_events = 0
        self._retry_warned = False
        self._parameter_key = None

    def solve(self, velocity, normal, rho_h, T_h, exchange_height, T_wall, *, profiles=False):
        fields, summary = self.submit(
            velocity, normal, rho_h, T_h, exchange_height, T_wall, profiles=profiles
        )
        return self.solution(fields, np.asarray(summary))

    def submit(self, velocity, normal, rho_h, T_h, exchange_height, T_wall, *, profiles=False):
        v, n = (jnp.asarray(x, dtype=self.dtype) for x in (velocity, normal))
        if v.ndim != 2 or v.shape[1] != 3:
            raise ValueError(f'velocity must have shape (n, 3), got {v.shape}')
        if n.shape != v.shape:
            raise ValueError(f'normal must have shape {v.shape}, got {n.shape}')
        count = len(v)
        keys = ('rho_h', 'T_h', 'exchange_height', 'T_wall')
        data = [jnp.asarray(x, self.dtype) for x in (rho_h, T_h, exchange_height, T_wall)]
        if any(x.shape != (count,) for x in data):
            # 输入形状错误时仍按接口的原先顺序抛出首项错误。
            for key, x in [('velocity', v), ('normal', n)]:
                if not bool(jnp.all(jnp.isfinite(x))):
                    raise ValueError(f'{key} contains non-finite values')
            for key, x in zip(keys, data):
                positive_batch(x, key, count, self.dtype)
        constants = dict(
            coefficient=self.mu_coefficient,
            sb=self.sutherland,
            cp=self.cp,
            pr=self.prandtl,
            prt=self.prt,
            kappa=self.kappa,
            aplus=self.a_plus,
            fixed=self.constant_viscosity or 0.0,
            power=self.grid_power,
            tol=self.tolerance,
        )
        key = (*constants.values(), self.max_iterations)
        if key != self._parameter_key:
            params = {k: self.dtype(value) for k, value in constants.items()}
            params['max_iter'] = np.int32(self.max_iterations)
            self._parameters = jax.device_put(params)
            self._parameter_key = key
        return equilibrium(v, n, *data, self._parameters, self.nodes, profiles, True)

    def solution(self, fields, report):
        count = len(fields['status'])
        keys = ('rho_h', 'T_h', 'exchange_height', 'T_wall')
        for key, finite in zip(('velocity', 'normal'), report[:2]):
            if not finite:
                raise ValueError(f'{key} contains non-finite values')
        for key, (finite, positive) in zip(keys, report[2:-4].reshape(-1, 2)):
            if not finite:
                raise ValueError(f'{key} contains non-finite values')
            if not positive:
                raise ValueError(f'{key} must be strictly positive')
        self.batch_retried_ok, self.batch_retried_failed, failed, finite = map(int, report[-4:])
        if self.batch_retried_ok or self.batch_retried_failed:
            self.retried_ok_total += self.batch_retried_ok
            self.retried_failed_total += self.batch_retried_failed
            self.retry_events += 1
            if not self._retry_warned:
                self._retry_warned = True
                warnings.warn(
                    f'wall-model shooting retried with molecular initialization (batch: {self.batch_retried_ok} ok / {self.batch_retried_failed} unresolved of {count} samples; cumulative totals on the core object)',
                    RuntimeWarning,
                )
        if self.raise_on_failure and failed:
            host = np.asarray(fields['status'])
            bad = np.flatnonzero(host)
            text = ', '.join(f'#{i}={_STATUS_TEXT[int(host[i])]}' for i in bad[:8])
            raise WallModelFailure(
                f'equilibrium wall model failed for {bad.size} of {count} samples: {text}'
            )
        sol = WallModelSolution(**fields)
        if not failed and finite:
            # JAX 数组不可变。仅在原对象仍未被外部替换时可复用这次校验。
            sol._verified = (sol.status, sol.tau, sol.q_wall, sol.tau_wall)
        return sol
