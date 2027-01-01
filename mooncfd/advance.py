"""右端项求值与显式时间推进。"""

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

from . import bc as boundary_ops
from . import config as settings_api
from . import flux as flux_ops
from . import variables as flow_vars
from . import viscous as viscous_ops


# 单块 SSPRK3 共用的 RHS 和各阶段更新。
def rhs(p, geo, vg, gas, plan, inlet):
    inv = flux_ops.inviscid_rhs(p, geo, gas, inlet)
    visc = viscous_ops.viscous_rhs(p, geo, vg, gas, plan)
    return boundary_ops.publish(jnp.concatenate((inv[:1], inv[1:] + visc)))


def combine(q0, q, r, dt, coeff):
    return coeff[0] * q0 + coeff[1] * (q + dt * r)


def stages(dtype):
    return jnp.stack([jnp.stack([jnp.asarray(x, dtype) for x in pair]) for pair in RK_COEFFICIENTS])


# 单块编译入口。控制器只取接受步的两个截面。
def sample(p, plan):
    core = p[:, 4:-4, 4:-4, 4:-4]
    plane = lax.dynamic_index_in_dim(core, plan.recycle, axis=3, keepdims=False)
    wall = jnp.stack((core[0, :, 0], core[1, :, 1], core[3, :, 1]))
    return plane, wall


@jax.jit
def initialize(p, gas, plan, field):
    q, _, valid = boundary_ops.prepare_state(flow_vars.conservative(p, gas), gas, plan, field)
    return settings_api.FlowState(q), valid


@jax.jit
def auxiliaries(state, gas, plan, field):
    q, p = boundary_ops.prepare(state.q, gas, plan, field)
    return q, p, *flow_vars.properties(p[:, 4:-4, 4:-4, 4:-4], gas)


@jax.jit
def minimum_density(state):
    return jnp.min(state.q[0])


@jax.jit
def first_rhs(state, geo, vg, gas, plan, field):
    _, p = boundary_ops.prepare(state.q, gas, plan, field)
    return rhs(p, geo, vg, gas, plan, field)


@partial(jax.jit, donate_argnums=(0,))
def periodic_step(state, geo, vg, gas, plan, field, dt):
    q0 = state.q

    def stage(carry, coeff):
        q, valid = carry
        q, p, ok = boundary_ops.prepare_state(q, gas, plan, field)
        rate = rhs(p, geo, vg, gas, plan, field)
        trial = combine(q0, q, rate, dt, coeff)
        return (trial, valid & ok), None

    (trial, valid), _ = lax.scan(stage, (q0, jnp.asarray(True)), stages(q0.dtype))
    q, p, ok = boundary_ops.prepare_state(trial, gas, plan, field)
    valid &= ok & jnp.isfinite(q).all() & (q[4] > 0).all()
    # 故障时原有接受态仍可用，不再读取已捐出的输入。
    result = settings_api.FlowState(jnp.where(valid, q, q0))
    # 每步在主机判定接受状态。随计算提交标量回读，样本仍只在控制器更新时读取。
    if jax.default_backend() == 'gpu':
        valid = jax.device_put(valid, jax.memory.Space.Host)
    return result, valid, sample(p, plan)


# 显式阶段更新与多块右端项。


STAGES = ((0.0, 1.0), (1.0, 0.5), (0.5, 1.0))


RK_COEFFICIENTS = ((0.0, 1.0), (0.75, 0.25), (1 / 3, 2 / 3))


def stage_inputs(s, dt):
    """同一步的各组、各块共用步长，截断步和续算仍取本次实际值。"""
    if not hasattr(s, '_rk_coefficients'):
        s._rk_coefficients = jax.device_put(tuple(np.asarray(c, s.dtype) for c in RK_COEFFICIENTS))
        s._rk_dt = None
    if s._rk_dt != dt:
        s._step_size = jax.device_put(s.dtype(dt))
        s._rk_dt = dt
    return s._step_size, s._rk_coefficients


@partial(jax.jit, static_argnums=(5,))
def update(q0, q, rhs, dt, coeff, multiblock=False):
    value = combine(q0, q, rhs, dt, coeff)
    if q.dtype == jnp.float32:
        # 生成树的多块 ElementwiseKernel 在阶段二融合 0.75*q0 与加法。
        # 用同一 SSPRK3 的增量式，避免先将 0.75*q0 单独舍入。当两个状态
        # 同号且相差不超过两倍，差值精确，乘 1/4 后只在最终加法舍入。
        incremental = coeff[0] == jnp.float32(1 / 3)
        if multiblock:
            incremental |= coeff[0] == jnp.float32(0.75)
        value = jnp.where(incremental, q0 + coeff[1] * ((q + dt * rhs) - q0), value)
    return value


def local_marks(p, geo, gas, plan, spec, routes):
    style, degree, smooth = spec.hybrid
    x, stats = flux_ops.raw(p, geo, gas, plan.sensor, style, degree)
    mean = flux_ops.normalization([stats]) if style == 1 else None
    error = jnp.int32(0)
    if mean is not None:
        error = jnp.where((mean >= 0) & jnp.isfinite(mean), error, jnp.int32(-32))
    data = flux_ops.extend(x, mean, plan, smooth)
    for k in range(1 + int(smooth)):
        if k:
            data = flux_ops.smooth_field(data, plan)
        if routes is not None:
            for indices in routes.shell:
                data, error = boundary_ops.self_exchange(data, indices, routes.check, error)
    return flux_ops.mark(data, plan.sensor, style), error


def local_rhs(p, geo, vg, gas, plan, spec, routes=None, marks=None):
    rhs = None
    mass = []
    counts = jnp.zeros(2, jnp.int32)
    error = jnp.int32(0)
    if spec.hybrid and marks is None:
        marks, error = local_marks(p, geo, gas, plan, spec, routes)
    if marks is None:
        marks = (None,) * 3
    for i in range(3):
        if i:
            # 前一轴的散度已消费面通量后，下一轴才需要其工作区。
            p, rhs = jax.lax.optimization_barrier((p, rhs))
        pair = slice(2 * i, 2 * i + 2)
        boundary_area = None
        if spec.flux == 'REFERENCE_LF':
            faces, bad = flux_ops.reference_flux(
                flow_vars.trim(p, (p.shape[-1] - geo.inverse.shape[-1]) // 2),
                plan.reference[i],
                gas,
                plan.reconstruction[pair] if plan.faces.node.shape[0] else None,
                plan.endpoints[pair],
                i,
                spec,
                marks[i],
                True,
            )
            error = boundary_ops.first_error(error, bad)
        elif spec.flux in settings_api.INTERFACE_FLUXES:
            faces, num = flux_ops.interface_faces(
                p, geo, gas, routes.metrics, routes.mach_ref, i, spec, routes.transverse
            )
            counts += num
            boundary_area = flux_ops.end_area(routes.metrics[i])
        else:
            alpha = flux_ops.speed(p, geo.area[i], gas) if spec.flux == 'LF' else None
            faces = flux_ops.produce(
                p,
                geo,
                gas,
                plan.reconstruction[pair],
                i,
                spec.characteristic,
                spec.scheme,
                spec.scaled,
                alpha,
                marks[i],
                spec.hybrid[0] if spec.hybrid else 0,
            )
        if routes is not None:
            faces, error = boundary_ops.self_exchange(faces, routes.faces[i], routes.check, error)
        rhs, snap = flux_ops.finish(
            rhs,
            p,
            geo,
            gas,
            faces,
            None if spec.flux == 'REFERENCE_LF' else plan.endpoints[pair],
            plan.conservative,
            i,
            boundary_area,
        )
        mass.append(snap)
    if vg is not None:
        p, rhs = jax.lax.optimization_barrier((p, rhs))
        tensor = viscous_ops.tensor(p, geo, vg, gas, plan.periodic, compact=True)
        if routes is not None:
            tensor, error = boundary_ops.self_exchange(tensor, routes.halo, routes.check, error)
        rhs = viscous_ops.add_viscous(rhs, tensor, geo, vg, p, gas)
    if routes is not None:
        rhs, error = boundary_ops.self_exchange(rhs, routes.publication, routes.check, error)
    return rhs, tuple(mass), error, counts


@partial(jax.jit, static_argnames=('spec',))
def direct_rhs(q, geo, vg, gas, plan, field, spec, marks=None):
    eval_q, p, error = boundary_ops.direct_prepare(q, plan, field, gas)
    if spec.hybrid and marks is None:
        marks, bad = local_marks(p, geo, gas, plan, spec, None)
        error = boundary_ops.first_error(error, bad)
    rhs, mass, bad, _ = local_rhs(p, geo, vg, gas, plan, spec, marks=marks)
    error = boundary_ops.first_error(error, bad)
    return rhs, p, mass, error, eval_q, marks


@partial(jax.jit, static_argnames=('spec',), donate_argnums=(0, 10))
def whole_step(q0, geo, vg, gas, plan, fields, dt, do_check, spec, routes=None, prepared=None):
    marks = None
    initial_error = jnp.int32(0)
    if spec.hybrid and routes is None:
        marks, initial_error = local_marks(prepared, geo, gas, plan, spec, None)

    # 纯索引延拓不写 q，也不会引入边界错误。下阶段直接由 q 生成 p。
    pad_only = routes is None and not plan.faces.node.shape[0]

    def stage(carry, inputs):
        q, p, error, _, counts = carry
        coeff, trial, commit = inputs
        if trial is None:
            trial = plan.faces.field
        if commit is None:
            commit = plan.faces.field
        if routes is None:
            _, p, bad = boundary_ops.direct_prepare(q, plan, trial, gas)
            error = boundary_ops.first_error(error, bad)
        rhs, mass, bad, num = local_rhs(p, geo, vg, gas, plan, spec, routes, marks)
        q = update(q0, q, rhs, dt, coeff, routes is not None)
        if pad_only:
            p, invalid = None, jnp.int32(0)
        elif routes is None:
            q, p, invalid = boundary_ops.direct_prepare(q, plan, commit, gas)
        else:
            q, p, invalid = boundary_ops.local_refresh(q, commit, plan, gas, routes)
        return (
            q,
            p,
            boundary_ops.first_error(error, boundary_ops.first_error(bad, invalid)),
            mass,
            counts + num,
        ), None

    if pad_only:
        prepared = None
    elif prepared is None:
        shape = (5, *(idx.shape[0] for idx in plan.periodic[::-1]))
        prepared = jnp.zeros(shape, q0.dtype)
    mass = tuple(
        jnp.zeros(tuple(n + (d == 2 - i) for d, n in enumerate(q0.shape[1:])), q0.dtype)
        for i in range(3)
    )
    (q, p, error, mass, counts), _ = jax.lax.scan(
        stage,
        (q0, prepared, initial_error, mass, jnp.zeros(2, jnp.int32)),
        (stages(q0.dtype), *fields),
    )
    if pad_only:
        p = boundary_ops.convert(q, gas, plan.periodic)
    status = jnp.where(do_check & ~boundary_ops.check(q, p, gas), jnp.int32(128), jnp.int32(0))
    flag = jnp.where(error == 0, status, error)
    if jax.default_backend() == 'gpu':
        # 步末一定要在主机判错。让同一可执行程序提交回读，避免另起一次传输。
        flag = jax.device_put(flag, jax.memory.Space.Host)
    return jnp.where(error == 0, q, q0), p, mass, flag, counts


def multiblock_rhs(self, time, groups=None, *, report=None):
    if report is None:
        boundary_ops.refresh(self, time)
    rhs = {n: None for n in self.q}
    mass = {n: [] for n in rhs}

    if self.is_interface:
        mach, transverse = self.mach_ref, self.shock_transverse_hll
        if report is None:
            # 面积和曲率仅依赖已装配的网格。显式调度只在首用时求端点，
            # Mach 或横向 HLL 设置变化后下一次求值即更新设备实参。
            if not hasattr(self, '_boundary_area'):
                self._boundary_area = {
                    n: tuple(flux_ops.end_area(m) for m in metrics)
                    for n, metrics in self.metrics.items()
                }
            key = (mach, transverse)
            if key != self._riemann_options:
                self._riemann_data = jax.device_put((mach, np.bool_(transverse)))
                self._riemann_options = key
            mach, transverse = self._riemann_data

    self.marks = (
        flux_ops.multiblock(self, report=report)
        if self.spec.hybrid
        else {n: (None,) * 3 for n in rhs}
    )

    def produce(axis, local=False):
        if self.spec.flux == 'REFERENCE_LF':
            rows = {}
            pair = slice(2 * axis, 2 * axis + 2)
            for n, b in self.bc.items():
                plan = b.plan
                rows[n], error = flux_ops.reference_flux(
                    flow_vars.trim(self.p[n], b.grid.halo),
                    plan.reference[axis],
                    self.gas,
                    plan.reconstruction[pair],
                    plan.endpoints[pair],
                    axis,
                    self.spec,
                    self.marks[n][axis],
                    compact=self.shared,
                )
                (boundary_ops.verify if report is None else report)(error, b)
            return rows
        if self.is_interface:
            rows = {}
            for n, g in self.geo.items():
                if report is None:
                    plan = self.bc[n].plan
                    consume = None
                    if local:
                        consume = (
                            rhs[n],
                            plan.endpoints[2 * axis : 2 * axis + 2],
                            plan.conservative,
                            self._boundary_area[n][axis],
                        )
                    rows[n], self.counts, self.counts_high = flux_ops.counted_faces(
                        self.p[n],
                        g,
                        self.gas,
                        self.metrics[n],
                        mach,
                        axis,
                        self.spec,
                        transverse,
                        self.counts,
                        self.counts_high,
                        consume,
                    )
                    if not self.shared:
                        rows[n] = jnp.concatenate((rows[n], jnp.zeros_like(rows[n])))
                    continue
                rows[n], num = flux_ops.interface_faces(
                    self.p[n],
                    g,
                    self.gas,
                    self.metrics[n],
                    mach,
                    axis,
                    self.spec,
                    transverse,
                )
                if not self.shared:
                    # 保留诊断接口中恒为零的负支。
                    rows[n] = jnp.concatenate((rows[n], jnp.zeros_like(rows[n])))
                self.add_counts(num)
            return rows
        alpha = None
        if self.spec.flux == 'LF':
            alpha = jnp.max(
                jnp.stack(
                    [flux_ops.speed(self.p[n], g.area[axis], self.gas) for n, g in self.geo.items()]
                )
            )
        pair = slice(2 * axis, 2 * axis + 2)
        calculate = flux_ops.local_axis if local else flux_ops.produce
        return {
            n: calculate(
                self.p[n],
                g,
                self.gas,
                self.bc[n].plan.reconstruction[pair],
                axis,
                self.characteristic,
                self.spec.scheme,
                self.spec.scaled,
                alpha,
                self.marks[n][axis],
                self.spec.hybrid[0] if self.spec.hybrid else 0,
                *(
                    (rhs[n], self.bc[n].plan.endpoints[pair], self.bc[n].plan.conservative)
                    if local
                    else ()
                ),
            )
            for n, g in self.geo.items()
        }

    def finish(i, rows):
        faces = self.exchange(self.face_plans[i], rows, consume=True)
        accumulate = flux_ops.finish_owned if report is None else flux_ops.finish
        for n, g in self.geo.items():
            plan = self.bc[n].plan
            rhs[n], snap = accumulate(
                rhs[n],
                self.p[n],
                g,
                self.gas,
                faces[n],
                None if self.spec.flux == 'REFERENCE_LF' else plan.endpoints[2 * i : 2 * i + 2],
                plan.conservative,
                i,
                (
                    (
                        self._boundary_area[n][i]
                        if report is None
                        else flux_ops.end_area(self.metrics[n][i])
                    )
                    if self.is_interface
                    else None
                ),
            )
            mass[n].append(snap)
        return faces

    if self.deferred:
        pending = [produce(i) for i in range(3)]
        self.faces = [finish(i, rows) for i, rows in enumerate(pending)]
    else:
        self.faces = []
        for i in range(3):
            if (
                report is None
                and self.shared
                and not self.face_plans[i]
                and self.spec.flux != 'REFERENCE_LF'
            ):
                for n, (value, snap) in produce(i, True).items():
                    rhs[n] = value
                    mass[n].append(snap)
                continue
            rows = finish(i, produce(i))
            if not self.shared:
                self.faces.append(rows)
            del rows
    self.mass = mass
    if self.model is not None:
        rhs = self.model.evaluate(rhs, self.q, groups)
    elif self.options['viscous']:
        tensors = self.exchange(
            self.halo,
            {
                n: viscous_ops.tensor(
                    self.p[n], g, self.vg[n], self.gas, self.bc[n].plan.periodic, compact=True
                )
                for n, g in self.geo.items()
            },
            consume=True,
        )
        add = viscous_ops.add_viscous_owned if report is None else viscous_ops.add_viscous
        rhs = {
            n: add(rhs[n], tensors.pop(n), g, self.vg[n], self.p[n], self.gas)
            for n, g in self.geo.items()
        }
    return self.exchange(self.publication, rhs, consume=self.model is None)
