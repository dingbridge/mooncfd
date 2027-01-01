"""多设备稳态和 BDF2 隐式推进。管理局部时间步、候选场与全局收敛判据。"""

from collections import defaultdict
from copy import copy
from dataclasses import dataclass, replace
from functools import partial
from itertools import combinations
from math import prod
from operator import index
from types import SimpleNamespace
from typing import NamedTuple
from weakref import proxy

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import Mesh, NamedSharding
from jax.sharding import PartitionSpec as P

from . import bc as boundary_ops
from . import bc_plan
from . import config as settings_api
from . import distributed_exchange as transfer
from . import exchange as exchanges
from . import grid as mesh_grid
from . import steady as implicit_ops
from . import turbulence as turbulence_ops
from . import wmles
from .distributed_bc import fields_at_time
from .distributed_flux import evaluate_sensor, hydro_rhs


# 多设备 DP-LUR。候选场留在各块，所有设备共用一次接受或回溯判决。
def _pair(rows):
    return tuple({n: v[i] for n, v in rows.items()} for i in range(2))


def _state(s, q, g):
    return q if g is None else blocks(s, join, q, g)


def global_scales(s, *, free=False):
    parts = []
    for names in s.groups:
        rows = tuple(
            (
                s.q[n],
                None if s.model is None else s.model.group_q[n],
                s.implicit.projection[n],
            )
            for n in names
        )
        parts.append(scales(rows, free))
    return reduce(s, parts)


def _partials(s, field, scale, groups=None, initial=None):
    parts = []
    steady = s.mode == "steady"
    for i, names in enumerate(s.groups):
        rows = tuple(
            (
                field[n],
                s.implicit.owned[n],
                None if groups is None else groups[n],
                None if groups is None else s.model.group_q[n],
            )
            for n in names
        )
        parts.append(norms(rows, scale, steady, None if initial is None else initial[i]))
    return parts


def _implicit_directions(s, x, delta, scales, fd, steady):
    parts = []
    for names in s.groups:
        rows = tuple((x[n], delta[n], s.implicit.owned[n]) for n in names)
        parts.append(directions(rows, scales, fd, steady))
    reduced = reduce(s, parts)
    count = next(iter(x.values())).shape[0] - 4
    size = reduced[:count]
    steps = fd / np.where(size > 0, size, s.dtype(1.0))
    if reduced.size > count:
        steps[1:] = -reduced[count:]
    return zip(size, steps)


def _candidate(s, x, delta, corrections, floor, damping, component=None):
    values, valid = {}, []
    for rank, names in enumerate(s.groups):
        rows = tuple((x[n], delta[n], corrections[n]) for n in names)
        fields, ok = attempt(rows, s.params[rank].gas, floor, damping, component)
        values.update(zip(names, fields))
        valid.append(ok)
    return values if all(jax.device_get(valid)) else None


def _context(s):
    # 试步使用临时场和独立模型工作区。刷新可以捐赠候选数组，历史直到接受后才滚动。
    ctx = copy(s)
    ctx.sensor = copy(s.sensor)
    if s.model is not None:
        ctx.model = copy(s.model)
        ctx.model.owner = proxy(ctx)
        ctx.model.models = {n: copy(m) for n, m in s.model.models.items()}
        ctx.model.clear_work()
    return ctx


def _work(s):
    if s.model is None:
        return dict.fromkeys(s.q)
    result = {}
    for i, names in enumerate(s.groups):
        for n in names:
            w = s.model.models[n].work
            if s.model.kw:
                result[n] = turbulence_ops.Work(
                    w["eddy_diffusivity"], w["diffusivity"], w["implicit_source"]
                )
            else:
                c = s.model.constants[i]
                result[n] = turbulence_ops.SGSWork(w.get("Ck", c["Ck"]), w.get("Ce", c["Ce"]), None)
    return result


class _Step:
    def __init__(self, driver, c, steady, end):
        self.s = s = driver.solver
        self.c, self.steady, self.end = c, steady, end
        self.floor = None if steady else c.floor
        self.scale = c.scales if steady else global_scales(s, free=True)
        self.q = _state(s, s.q, None if s.model is None else s.model.group_q)
        self.previous = self.q
        if not steady and driver.previous_dt:
            self.previous = _state(s, driver.previous, driver.previous_groups)
        self.fields = fields_at_time(s.bc, s.assembly.placement, end)
        self.empty = dict.fromkeys(s.q)
        self.need_initial = steady and not driver.persistent["progress"][3]
        self.initial_parts = None
        self.it = SimpleNamespace(
            initial_sums=None,
            error=0,
            backtracks=0,
            probes=0,
            accepted_probes=0,
            evaluations=0,
            outer=0,
            done=False,
            converged=False,
        )

    def _flow(self, ctx, candidate, base, frozen):
        s = self.s
        if frozen:
            ctx.q, ctx.p, ctx.mass, rhs, before, after = frozen
            if ctx.is_interface:
                for rank, counts in enumerate(s.counts):
                    s.counts[rank] = repeat_interface(counts, before[rank], after[rank])
            groups = {ctx.model.name: blocks(s, group, candidate)}
            _, prepared = ctx.model.exchange((), groups)
            return ctx.q, rhs, prepared
        twice = not self.steady and ctx.model is None and s.implicit.second_pass
        groups = None
        if not (base and self.steady and s.stamp == self.end):
            if ctx.model is None and not base:
                ctx.q = dict(candidate)
            else:
                ctx.q, g = _pair(blocks(s, split, candidate))
            if ctx.model is not None:
                groups = {ctx.model.name: g}
            ctx.refresh(self.end, fields=self.fields, synchronized=True, core_only=twice)
        elif ctx.model is not None:
            groups = {ctx.model.name: s.model.group_q}
        hydro = ctx.q
        if twice:
            # A 的纯主量 BDF2 以首遍约束结果构造时间项，以第二遍求原始量和 RHS。
            ctx.q, _ = _pair(blocks(s, split, hydro))
            ctx.refresh(self.end, fields=self.fields, synchronized=True)
        ctx.mass, ctx.faces = {}, []
        ctx.marks, ctx.alpha = evaluate_sensor(ctx)
        before = tuple(ctx.counts)
        rhs, prepared = hydro_rhs(ctx, groups)
        if frozen is not None:
            # k 和 ω 方向的主量相同。复用主量约束、halo、传感器、质量通量和散度。
            frozen.extend((ctx.q, ctx.p, ctx.mass, rhs, before, tuple(ctx.counts)))
        return hydro, rhs, prepared

    def evaluate(self, candidate, *, base=False, probe=False, frozen=None):
        s, c = self.s, self.c
        ctx = _context(s)
        hydro, rhs, prepared = self._flow(ctx, candidate, base, frozen)
        if ctx.model is not None:
            rhs = ctx.model.evaluate(rhs, prepared, publish=False)
        elif s.exchange.check:
            s.publish_rhs.validate(rhs)
        del prepared
        layout = s.implicit
        ctx.mass, ctx.faces, ctx.marks = {}, [], {}
        work = _work(ctx) if not probe and (not self.steady or base) else None
        if self.steady and base:
            bounds = ctx.alpha if ctx.alpha is not None else (None,) * len(s.groups)
            dt = blocks(
                s,
                local_dt,
                hydro,
                ctx.p,
                layout.domains,
                work,
                args=(c.cfl,),
                ranked=bounds,
                spec=(s.spec,),
            )
            dt = synchronize(layout.sync, dt, ctx.model, s.exchange.check)
        elif ctx.model is not None:
            ctx.model.group_rhs = ctx.model.group_rate.apply(
                ctx.model.group_rhs, s.exchange.check, consume=True
            )
        g = None if ctx.model is None else ctx.model.group_eval
        if ctx.model is not None:
            rhs = _state(s, rhs, ctx.model.group_rhs)
            ctx.model.clear_work()
        # 主量投影只在同一点耦合。副本不进残差归约，下一次线性扫掠的
        # 根投影会覆盖副本，因此中间 RHS 和缺陷均无需发布主量。
        if self.steady or (probe and ctx.model is not None):
            rhs = blocks(s, _implicit_project, rhs, layout.projection)
        if probe:
            return rhs
        x = _state(s, hydro, g)
        value = SimpleNamespace(current=x)
        if self.steady:
            if base:
                value.dt = dt
                value.defect, value.inverse = _pair(
                    blocks(
                        s,
                        steady_diagonal,
                        x,
                        rhs,
                        value.dt,
                        layout.projection,
                        args=(c.diagonal, c.cfl),
                    )
                )
                value.rhs = value.defect
                # 初始残差仅用于首次提交时的收敛判决，留在各卡等候试步一起求和。
                if self.need_initial:
                    self.initial_parts = _partials(s, rhs, self.scale)
            else:
                rows = _partials(s, rhs, self.scale, g, self.initial_parts)
                parts = reduce(s, rows, "sum")
                if self.initial_parts is not None:
                    width = 1 if g is None else 2
                    self.it.initial_sums = parts[-width:]
                    self.initial_parts = None
                    parts = parts[:-width]
                value.sums = parts[:2]
                if g is not None:
                    num, den = np.split(parts[2:], 2)
                    floor = 1.0e-30 if s.dtype == np.float32 else 1.0e-300
                    value.change = float(np.sqrt(num / np.maximum(den, floor)).max())
        else:
            value.primitive, value.rhs = ctx.p, rhs
            value.defect = blocks(
                s,
                defect,
                rhs,
                x,
                self.q,
                self.previous,
                layout.projection,
                args=(c.a, c.c),
            )
            value.rate = blocks(s, implicit_ops.spectral, x, layout.domains, work, spec=(True,))
            maximum, total = reduce(s, _partials(s, value.defect, self.scale), "max_sum")
            size = len(self.scale) * layout.nodes
            value.last = c.dt * maximum
            value.merit = c.dt * np.sqrt(total / s.dtype(size))
        return value

    def probe(self, value, delta):
        s, c, it = self.s, self.c, self.it
        action = self.empty
        frozen = [] if s.model is not None and s.model.kw else None
        directions = _implicit_directions(s, value.current, delta, self.scale, c.fd, self.steady)
        for component, (norm, h) in enumerate(directions):
            if norm == 0:
                continue
            for retry in range(c.attempts):
                step = np.ldexp(h, -retry)
                if not np.isfinite(norm) or (s.model is not None and step <= 0):
                    it.error = -102 if self.steady else -202
                    return None
                candidate = _candidate(
                    s,
                    value.current,
                    delta,
                    self.corrections,
                    self.floor,
                    step,
                    np.int32(component),
                )
                if candidate is None:
                    continue
                try:
                    rhs = self.evaluate(candidate, probe=True, frozen=frozen if component else None)
                except exchanges.InvalidStateError:
                    if not self.steady and s.model is None:
                        raise
                    continue
                action = blocks(s, add_action, rhs, value.rhs, action, args=(step,))
                it.probes += 1
                break
            else:
                it.error = -101 if self.steady else -201
                return None
        return action

    def sweep(self, value):
        s, c = self.s, self.c
        if c.sweeps <= 0:
            self.corrections = dict.fromkeys(s.q, ())
            return blocks(s, jax.numpy.zeros_like, value.current)
        delta = action = self.empty
        if self.steady:
            rate, inv = value.dt, value.inverse
            params = c.inner, None, None
        else:
            rate, inv = value.rate, self.empty
            params = c.relaxation, c.a, c.cfl
        for i in range(c.sweeps):
            if i and (self.steady or not c.reuse or action is self.empty):
                action = self.probe(value, delta)
                if action is None:
                    return None
            h, g = _pair(
                blocks(
                    s,
                    linear,
                    value.current,
                    delta,
                    value.defect,
                    action,
                    rate,
                    inv,
                    s.implicit.projection,
                    args=params,
                )
            )
            # 复用方向差商时，中间增量只在下一轮本地逐点更新时使用。
            if self.steady or not c.reuse or action is self.empty or i + 1 == c.sweeps:
                h = s.exchange.publication.apply(h, consume=True)
            delta, self.corrections = _pair(
                blocks(s, finish_delta, h, g, s.implicit.projection, s.implicit.tangent)
            )
        return delta

    def assess(self, value, *, base=False, damping=None):
        c, it = self.c, self.it
        it.evaluations += 1
        if base:
            it.initial = value.last
        converged = value.last <= c.atol + c.rtol * it.initial
        if not np.isfinite(value.last):
            it.error = -205
        elif not (
            base or converged or value.merit <= (1 - self.s.dtype(1.0e-4) * damping) * it.merit
        ):
            return False
        it.outer += int(not base)
        it.last, it.merit, it.converged = value.last, value.merit, converged
        it.accepted_probes = it.probes
        it.done = converged or it.outer >= c.maximum
        if not it.error and it.done and not converged and c.require:
            it.error = -204
        return True

    def run(self):
        s, c, it = self.s, self.c, self.it
        value = self.evaluate(self.q, base=True)
        if not self.steady:
            self.assess(value, base=True)
        while not it.error and not it.done:
            delta = self.sweep(value)
            if it.error:
                break
            candidate = None
            for retry in range(c.attempts):
                damping = s.dtype(0.5**retry)
                candidate = _candidate(
                    s,
                    value.current,
                    delta,
                    self.corrections,
                    self.floor,
                    damping * c.relaxation if self.steady else damping,
                )
                if candidate is not None:
                    try:
                        trial = self.evaluate(candidate)
                    except exchanges.InvalidStateError:
                        if not self.steady:
                            raise
                    else:
                        if self.steady:
                            if np.isfinite(trial.sums).all():
                                it.final_sums, it.change = (
                                    trial.sums,
                                    getattr(trial, "change", None),
                                )
                                it.done = True
                                value = trial
                                break
                        elif self.assess(trial, damping=damping):
                            value = trial
                            break
                        del trial
                it.backtracks += 1
            else:
                if c.attempts <= 0:
                    it.backtracks += 1
                it.error = -103 if self.steady else -203
            del delta, candidate
        if not it.error:
            it.current = value.current
            if not self.steady:
                it.primitive = value.primitive
        return it


def _accepted(s, it, steady):
    ctx = _context(s)
    ctx.q, g = _pair(blocks(s, split, it.current))
    if steady:
        ctx.refresh(s.time, synchronized=True)
    else:
        ctx.p = it.primitive
    prepared = None
    if ctx.model is not None:
        prepared = ctx.model.pin.apply(ctx.model._pinned(g), s.exchange.check, consume=True)
    jax.block_until_ready((ctx.q, ctx.p, prepared))
    return ctx.q, ctx.p, g, prepared


def accept_bdf(driver, it):
    s = driver.solver
    q, p, _, prepared = _accepted(s, it, False)
    driver.previous = s.q
    if s.model is not None:
        driver.previous_groups = s.model.group_q
        s.model.group_q = s.model.group_eval = prepared
    s.q, s.p, s.stamp = q, p, None
    del it.current, it.primitive


def accept_steady(driver, it):
    s = driver.solver
    q, p, g, prepared = _accepted(s, it, True)
    if s.model is not None:
        s.model.group_q, s.model.group_eval = g, prepared
    s.q, s.p, s.stamp = q, p, s.time
    n = s.implicit.nodes
    size = n * next(iter(it.current.values())).shape[0]
    del it.current
    return n, size, it.initial_sums, it.final_sums, it.change


# 多设备隐式步的统一判决、BDF2 历史和稳态收敛窗口。
class SteadySolver(implicit_ops.SteadySolver):
    def initialize(self):
        scales = global_scales(self.solver)
        state = self.persistent
        state["scales"][:] = scales[:5]
        if self.solver.model is not None:
            state[self.group_scales][:] = scales[5:]
        state["cfl"][0] = self.parameters["cfl"]
        self.initialized = True

    def step(self):
        if not self.initialized:
            self.initialize()
        if self.status()["finished"]:
            return 0
        s, par, state = self.solver, self.parameters, self.persistent
        controls = self.controls()
        self.iteration = None
        it = self.iteration = _Step(self, controls, steady=True, end=s.time).run()
        code = int(it.error)
        if code == -101:
            raise exchanges.InvalidStateError("DP-LUR found no admissible Jacobian perturbation")
        if code == -102:
            raise exchanges.InvalidStateError(
                "Nonfinite DP-LUR increment" if s.model is None else "No positive directional probe"
            )
        if code == -103:
            raise exchanges.InvalidStateError(
                "Steady DP-LUR found no admissible finite update after "
                f"{par['max_backtracks']} attempts at CFL={float(controls.cfl)}"
            )
        boundary_ops.verify(code if code < 0 else code & 511)
        n, size, initial, final, change = accept_steady(self, it)

        # A 的整体残差用于调节 CFL，停止条件分别看主量、组残差和组更新。
        stats, hydro = state["progress"], state["hydro_part"]
        if not stats[3]:
            stats[1] = (sum(map(float, initial)) / size) ** 0.5
            if not np.isfinite(stats[1]) and s.model is not None:
                raise exchanges.InvalidStateError("Nonfinite steady residual norm")
            stats[3] = 1
            hydro[0] = (float(initial[0]) / (5 * n)) ** 0.5
        residual = (sum(map(float, final)) / size) ** 0.5
        hydro1 = (float(final[0]) / (5 * n)) ** 0.5
        hydro[1] = hydro1
        converged = hydro1 <= par["atol"] + par["rtol"] * float(hydro[0])
        if s.model is not None:
            values = state[self.group_progress]
            if not stats[0]:
                values[0] = (float(initial[1]) / (2 * n)) ** 0.5
            group1 = (float(final[1]) / (2 * n)) ** 0.5
            values[1] = group1
            values[2] = change
            condition = self._group_status()
            converged &= group1 <= condition["residual_tolerance"]
            if condition["update_tolerance"] is not None:
                converged &= float(values[2]) <= condition["update_tolerance"]
        stats[0] += 1
        stats[2] = residual
        stats[4] = float(converged)
        backtracks = int(it.backtracks)
        self._adapt(residual, backtracks)
        self.diagnostics = {
            "backtracks": backtracks,
            "damping": par["relaxation"] * 0.5**backtracks,
            "residual": residual,
            "cfl": float(state["cfl"][0]),
            "algorithm": "steady_dplur",
            "rhs_evaluations": 2 + par["inner_sweeps"],
        }
        s.step_count += 1
        return 1


class BDF2DPLUR(implicit_ops.BDF2DPLUR):
    def step(self, dt, *, time=None):
        s, par = self.solver, self.parameters
        end = (s.time if time is None else time) + dt
        a, _, c = settings_api.bdf2_coefficients(dt, self.previous_dt)
        control = implicit_ops.BDFControls(
            s.dtype(dt),
            s.dtype(a),
            s.dtype(c),
            *(
                s.dtype(par[k])
                for k in (
                    "pseudo_cfl",
                    "relaxation",
                    "fd_epsilon",
                    "state_floor",
                    "atol",
                    "rtol",
                )
            ),
            *(
                np.int32(index(par[k]))
                for k in ("inner_sweeps", "max_pseudo_steps", "max_backtracks")
            ),
            np.bool_(par["require_convergence"]),
            np.bool_(par["probe_reuse"]),
            np.bool_(True),
        )
        self.iteration = None
        it = self.iteration = _Step(self, control, steady=False, end=end).run()
        code = int(it.error)
        self.diagnostics = {
            "pseudo_steps": int(it.outer),
            "rhs_evaluations": int(it.evaluations),
            "scaled_defect": float(it.last),
            "initial_defect": float(it.initial),
            "converged": bool(it.converged),
            "startup": self.previous_dt == 0.0,
            "physical_dt": dt,
            "backtracks": int(it.backtracks),
            "rms_defect": float(it.merit),
            # 回溯耗尽时使用最近一次已接受伪步的探针数。
            "probe_evaluations": int(it.accepted_probes if code == -203 else it.probes),
            "accepted_unconverged": bool(it.done) and not bool(it.converged) and not code,
        }
        if code == -201:
            raise exchanges.InvalidStateError("No admissible matrix-free perturbation")
        if code in (-202, -205):
            raise exchanges.InvalidStateError("Nonfinite implicit increment or defect")
        if code == -203:
            raise exchanges.InvalidStateError(
                "No admissible residual-decreasing pseudo-time update "
                f"(BDF2 defect {float(it.last):.6g} at pseudo step {int(it.outer)})"
            )
        if code == -204:
            raise exchanges.InvalidStateError(
                f"BDF2_DPLUR physical defect not converged: {float(it.last):.6g} after "
                f"{par['max_pseudo_steps']} pseudo steps"
            )
        boundary_ops.verify(code if code < 0 else code & 511)
        accept_bdf(self, it)
        self.previous_dt = dt
        s.time = end
        s.step_count += 1
        return dt


# 隐式块内算子。按设备组合调用，各块保留自身的三维形状。
class _Faces(NamedTuple):
    node: object
    kind: object
    normal: object
    temperature: object


class _Model(NamedTuple):
    boundary: object
    delta: object
    factor: object
    tables: tuple


class _Plan(NamedTuple):
    periodic: tuple
    reference: tuple


class _Projection(NamedTuple):
    gas: object
    nodes: tuple
    conservative: object
    faces: object
    rows: object
    repeats: object


@jax.jit
def _constraints(f, rows, regions):
    kind = jnp.where(f.region[rows] == regions[:, None], f.kind[rows], jnp.int32(-1))
    return _Faces(f.node[rows], kind, f.normal[rows], f.temperature[rows])


def _model(s, n, placement):
    if s.model is None:
        return None
    m = s.model.models[n]
    tables, factor = (), None
    if s.model.kw:
        block = s.mesh.blocks[n]
        g = block.grid
        for i in range(3):
            ids, w = turbulence_ops.stencil(
                g.shape[2 - i],
                g.halo,
                s.configuration.schemes.viscous,
                True,
                float(block.spacing[i]),
            )
            tables += (placement.upload(n, (ids, w.astype(s.dtype, copy=False))),)
    else:
        par = m.parameters
        factor = placement.upload(
            n,
            s.dtype(
                max(
                    4 / 3,
                    s.configuration.physics.gamma / par["Prt"],
                    1 / par["sigma_k"],
                )
            ),
        )
    return _Model(m.boundary, m.delta, factor, tables)


def _incidents(bc, name, ids):
    """共享点处的固壁投影，按区域声明顺序。只遍历接口带。"""
    shape = bc.mesh.blocks[name].grid.shape
    xyz = np.unravel_index(ids, shape)
    for r in bc.regions[name]:
        if r.type not in bc_plan.SOLID_TYPES:
            continue
        axis, side = divmod(r.face_index, 2)
        dim = 2 - axis
        hit = xyz[dim] == (shape[dim] - 1 if side else 0)
        for a, start, stop in zip(xyz[:dim] + xyz[dim + 1 :], r.start, r.stop):
            hit &= (a >= start) & (a < stop)
        if hit.any():
            yield r, np.flatnonzero(hit)


class ImplicitLayout:
    def __init__(self, graph, layout, bc, steady):
        placement = layout.placement
        self.second_pass = not layout.conservative or any(
            r.type in bc_plan.SOLID_TYPES for regions in bc.regions.values() for r in regions
        )
        self.incidents = {n: [] for n in graph.blocks}
        self.tangent = {n: [] for n in graph.blocks}
        for row in graph.ownership.publications:
            owner = list(_incidents(bc, row.owner, row.source))
            affected = np.zeros(row.source.size, bool)
            for _, hit in _incidents(bc, row.target, row.destination):
                affected[hit] = True
            for _, hit in owner:
                affected[hit] = True
            if affected.any():
                ids = np.flatnonzero(affected)
                grid = graph.blocks[row.owner].grid
                source = mesh_grid._padded_indices(row.source[ids], grid)
                rows = [(r, np.searchsorted(ids, hit)) for r, hit in owner]
                self.incidents[row.owner].append((row.target, row.destination[ids], source, rows))
        self.sync = build(graph, placement) if steady else None
        self.sharding = NamedSharding(Mesh(placement.devices, ("rank",)), P("rank"))
        self.owned, self.nodes = {}, 0
        replicas = {n: [] for n in graph.blocks}
        for r in graph.ownership.publications:
            replicas[r.target].append(r.destination)
        for n, b in graph.blocks.items():
            size = prod(b.grid.shape)
            self.owned[n] = None
            if replicas[n]:
                mask = np.ones(size, bool)
                for ids in replicas[n]:
                    mask[ids] = False
                active = np.flatnonzero(mask).astype(np.int32)
                self.owned[n] = placement.upload(n, active)
                size = len(active)
                del mask, active
            self.nodes += size

    def add(self, name, data, placement):
        # 共享增量先做根的节点投影，再按各块自己的入射面投影。把根的面约束
        # 在装配时交给副本，回溯可直接复用，无需随每次扫掠重复发送边角数据。
        area = data[:9].reshape(3, 3, -1)
        for target, dst, source, rows in self.incidents.pop(name):
            faces = None
            if rows:
                depth = np.zeros(dst.size, np.int32)
                for _, hit in rows:
                    depth[hit] += 1
                shape = (int(depth.max()), dst.size)
                node = np.broadcast_to(np.arange(dst.size, dtype=np.int32), shape).copy()
                kind = np.full(shape, -1, np.int32)
                normal = np.zeros((*shape, 3), data.dtype)
                temperature = np.zeros(shape, data.dtype)
                depth.fill(0)
                for r, hit in rows:
                    axis, side = divmod(r.face_index, 2)
                    at = depth[hit], hit
                    kind[at] = bc_plan._KINDS[r.type]
                    normal[at] = area[axis][:, source[hit]].T * (2 * side - 1)
                    temperature[at] = r.parameters.get("temperature", 0.0)
                    depth[hit] += 1
                faces = _Faces(node, kind, normal.swapaxes(1, 2).copy(), temperature)
            self.tangent[target].append(placement.upload(target, (dst.astype(np.int32), faces)))

    def finish(self, s):
        placement = s.assembly.placement
        physics = s.configuration.physics
        self.domains, self.projection, self.walls = {}, {}, {}
        for i, n in enumerate(s.mesh.blocks):
            b = s.bc[n]
            plan = b.plan
            rank = placement.assignment.rank_of[n]
            gas = s.params[rank].gas
            model = _model(s, n, placement)
            if s.model is not None and s.model.couplings and s.model.couplings[n].count:
                w = wmles.wall_arguments(s.model.couplings[n])
                wall = replace(w, parameters=placement.upload(n, w.parameters))
                self.walls[n] = wall
            factor, repeats = placement.upload(
                n,
                (
                    s.dtype(max(4 / 3, physics.gamma / physics.prandtl)),
                    np.int32(len(s.mesh.blocks) - i),
                ),
            )
            self.domains[n] = implicit_ops.Domain(
                s.geo[n],
                True if s.vg[n] is not None else None,
                gas,
                _Plan(plan.periodic, plan.reference),
                None,
                factor,
                model,
            )
            # 多块每个面只有一层。角点的投影顺序仍按物理区域声明次序。
            ids = [
                (b.face_rows.index(r.face_index), k)
                for k, r in enumerate(b.regions, 1)
                if r.type in ("wall", "slip", "symmetry")
            ]
            faces = None
            if ids:
                rows, regions = placement.upload(
                    n, tuple(np.asarray(v, np.int32) for v in zip(*ids))
                )
                faces = _constraints(plan.faces, rows, regions)
            self.projection[n] = _Projection(
                gas,
                plan.nodes,
                plan.conservative,
                faces,
                None if model is None else model.boundary.rows,
                repeats,
            )


@partial(jax.jit, static_argnames=("fn", "spec"))
def _implicit_batch(fn, rows, args, spec):
    return tuple(fn(*row, *args, *spec) for row in rows)


def blocks(s, fn, *fields, args=(), spec=(), ranked=None):
    result = {}
    for rank, names in enumerate(s.groups):
        rows = tuple(tuple(v[n] for v in fields) for n in names)
        params = args if ranked is None else (*args, ranked[rank])
        result.update(zip(names, _implicit_batch(fn, rows, params, spec)))
    return result


def join(q, g):
    return jnp.concatenate((q, g))


def split(x):
    return x[:5].copy(), x[5:] if x.shape[0] > 5 else None


def group(x):
    return x[5:]


@jax.jit
def repeat_interface(current, before, after):
    # 相同主量的两个组方向各计一次界面触发和回退。保留双 uint32 进位。
    lo, hi = current
    change = after[0] - before[0]
    carry = after[1] - before[1] - (after[0] < before[0]).astype(hi.dtype)
    return lo + change, hi + carry + (lo + change < lo).astype(hi.dtype)


def _nodes(q, p):
    return boundary_ops.apply_nodes(
        q, p.nodes, p.gas, increment=True, conservative_open=p.conservative
    )


def face(q, p):
    if p.faces is None:
        return q
    return implicit_ops.project_hydro(q, p.faces, p.gas, jnp.bool_(True))


def _implicit_project(x, p, groups=True):
    hydro = face(_nodes(x[:5], p), p)
    if p.rows is None:
        return hydro
    g = turbulence_ops.project_increment(x[5:], p.rows) if groups else x[5:]
    return join(hydro, g)


def defect(rhs, x, q, prior, p, a, c):
    history = jnp.where(c != 0, c * (prior - q), 0.0)
    return _implicit_project(rhs - a * (x - q) + history, p)


def local_dt(x, primitive, d, work, cfl, bounds, spec):
    eddy = None if work is None else work.eddy
    if x.dtype == jnp.float32:
        # 保留单卡温度计算的逐点除法。把标量除法改写为乘倒数时，
        # 舍入差会随下一步的方向差商放大。
        cv = jax.lax.optimization_barrier(jnp.broadcast_to(d.gas.cv, x.shape[1:]))
        d = d._replace(gas=d.gas._replace(cv=cv))
    dt = implicit_ops.local_timestep(x[:5], primitive, d, spec, cfl, eddy, bounds)[None]
    if work is not None:
        dt = join(dt, turbulence_ops.local_step(x[:5], d, work, cfl))
    return dt


def _relative_defect(g, r):
    return jnp.where(g > 0, abs(r) / jnp.where(g > 0, g, 1.0), 0.0)


def steady_diagonal(x, r, dt, p, diagonal, cfl):
    value = _implicit_project(r, p, groups=False)
    inv = jnp.full_like(dt[:1], diagonal)
    if x.shape[0] > 5:
        inv = join(inv, 1.0 / (1.0 + cfl + dt[1:] * _relative_defect(x[5:], value[5:])))
    return value, inv


def linear(x, delta, r, action, rate, inverse, p, relaxation, a, cfl):
    v = 0.0 if delta is None else delta
    total = r if action is None else r + action
    if inverse is not None:
        dx = implicit_ops.expand(rate) * total - v
        # 单卡每加入一块就对已加入的块投影一次。各点投影互不依赖，
        # 只有最终增量会被其他块读到，先在根上完成重复投影。
        hydro = dx[:5]
        if p.nodes[0].size or p.faces is not None:
            hydro = jax.lax.fori_loop(0, p.repeats, lambda _, h: face(_nodes(h, p), p), hydro)
        change = (
            hydro
            if p.rows is None
            else join(hydro, turbulence_ops.project_increment(dx[5:], p.rows))
        )
        out = v + relaxation * implicit_ops.expand(inverse) * change
    else:
        rate = implicit_ops.expand(rate)
        coeff = a + rate / cfl
        diag = coeff + rate
        if p.rows is not None:
            group = diag if rate.shape[0] == 1 else diag[5:]
            diag = join(
                jnp.broadcast_to(diag[:1], x[:5].shape), group + _relative_defect(x[5:], r[5:])
            )
        out = v + relaxation / diag * (r - coeff * v + (0.0 if action is None else action))
    g = None if p.rows is None else turbulence_ops.project_increment(out[5:], p.rows)
    return _nodes(out[:5], p), g


def finish_delta(hydro, g, p, tangent):
    corrections = []
    for ids, rules in tangent:
        root = jnp.take(hydro.reshape(5, -1), ids, axis=1, mode="clip")
        if rules is not None:
            root = implicit_ops.project_hydro(root, rules, p.gas, jnp.bool_(True))
        corrections.append((ids, root[1:]))
    h = face(hydro, p)
    return (h if g is None else join(h, g)), tuple(corrections)


def add_action(y, rhs, previous, h):
    value = (y - rhs) / h
    return value if previous is None else previous + value


def _owned(v, ids):
    v = v.reshape(v.shape[0], -1)
    return v if ids is None else jnp.take(v, ids, axis=1, mode="clip")


@partial(jax.jit, static_argnames=("free",))
def scales(rows, free):
    parts = []
    for q, g, p in rows:
        part = implicit_ops.scales(q)
        if g is not None:
            if free:
                inc = turbulence_ops.project_increment(g, p.rows)
                extra = jnp.maximum(1.0e-6, abs(inc).reshape(g.shape[0], -1).max(axis=1))
            else:
                extra = implicit_ops.scales(g)
            part = join(part, extra)
        parts.append(part)
    return jnp.max(jnp.stack(parts), axis=0)


@partial(jax.jit, static_argnames=("steady_mode",))
def norms(rows, scale, steady_mode, initial):
    parts, peaks = [], []
    for x, ids, g, old in rows:
        v = _owned(x, ids) / scale[:, None]
        if not steady_mode:
            peaks.append(implicit_ops.max_norm(v))
        sums = jnp.sum(v[:5] ** 2)[None]
        if x.shape[0] > 5:
            group = jnp.sum(v[5:] ** 2)[None]
            sums = join(sums, group) if steady_mode else sums + group
        if old is not None:
            change, current = _owned(g - old, ids), _owned(g, ids)
            sums = jnp.concatenate((sums, jnp.sum(change**2, axis=1), jnp.sum(current**2, axis=1)))
        parts.append(sums)
    totals = jnp.sum(jnp.stack(parts), axis=0)
    if initial is not None:
        totals = join(totals, initial)
    return totals if steady_mode else join(jnp.max(jnp.stack(peaks))[None], totals)


@partial(jax.jit, static_argnames=("steady_mode",))
def directions(rows, scales, fd, steady_mode):
    sizes, bounds = [], []
    for x, v, ids in rows:
        if x.shape[0] == 5:
            norm = (
                implicit_ops.state_norm(v, scales)
                if steady_mode
                else implicit_ops.max_norm(_owned(v, ids) / scales[:, None])
            )
            norm = norm[None]
        elif x.shape[0] == 7:
            pairs = [turbulence_ops.direction(x, v, jnp.int32(i), fd)[1:] for i in range(3)]
            norm, h = (jnp.stack(a) for a in zip(*pairs))
            bounds.append(jnp.where(norm[1:] > 0, -h[1:], -jnp.inf))
        else:
            a = x.reshape(6, -1)
            rms = jnp.maximum(1.0, jnp.sqrt(jnp.sum(a * a, axis=1, keepdims=True) / a.shape[1]))
            scaled = abs(v.reshape(6, -1)) / jnp.maximum(abs(a), rms)
            norm = jnp.stack((scaled[:5].max(), scaled[5:].max()))
        sizes.append(norm)
    # 只有 k、ω 另有正性界，取负后与所有方向的最大范数共用一次 MAX。
    size = jnp.stack(sizes).max(axis=0)
    return join(size, jnp.stack(bounds).max(axis=0)) if bounds else size


@jax.jit
def attempt(rows, gas, floor, damping, component):
    candidates, checks = [], []
    for x, v, corrections in rows:
        if component is None:
            y = implicit_ops.update(x, v, damping)
        else:
            if x.shape[0] > 5:
                mask = jnp.maximum(jnp.arange(x.shape[0]) - 4, 0) == component
                v = jnp.where(mask[:, None, None, None], v, 0.0)
            y = x + damping * v
        checks.append(
            implicit_ops.valid_state(y, gas)
            if floor is None
            else implicit_ops.admissible(y, gas, floor)
        )
        if corrections:
            flat = y.reshape(y.shape[0], -1)
            for ids, inc in corrections:
                before = jnp.take(x[1:5].reshape(4, -1), ids, axis=1, mode="clip")
                if component is not None:
                    inc = jnp.where(component == 0, inc, 0.0)
                flat = flat.at[1:5, ids].set(
                    before + damping * inc,
                    unique_indices=True,
                    wrap_negative_indices=False,
                )
            y = flat.reshape(y.shape)
        candidates.append(y)
    return tuple(candidates), jnp.stack(checks).all()


@partial(jax.jit, static_argnames=("mesh", "operation"))
def _implicit_reduce(data, mesh, operation):
    @partial(jax.shard_map, mesh=mesh, in_specs=P("rank"), out_specs=P())
    def combine(local):
        if operation == "sum":
            return jax.lax.psum(local[0], "rank")
        if operation == "max":
            return jax.lax.pmax(local[0], "rank")
        # BDF2 的最大缺陷与残差平方和在一次通信中归并。
        rows = jax.lax.all_gather(local, "rank", tiled=True, to="invarying")
        return join(rows[:, 0].max()[None], rows[:, 1:].sum(axis=0))

    return combine(data)


def reduce(s, parts, operation="max"):
    if len(parts) == 1:
        return np.asarray(parts[0])
    sharding = s.implicit.sharding
    data = jax.make_array_from_single_device_arrays(
        (len(parts), parts[0].size), sharding, [v[None] for v in parts]
    )
    result = _implicit_reduce(data, sharding.mesh, operation)
    return np.asarray(result.addressable_shards[0].data)


# 稳态局部时间步。共享根先在卡内取小，再在参与该根的卡间互发一次。
@dataclass(frozen=True)
class _Rank:
    names: tuple
    peers: tuple
    sites: tuple
    levels: tuple
    slots: tuple


def _levels(sites):
    # 每层每个根只出现一次，局部周期副本和同卡多块副本均参与取小。
    keys = np.concatenate([slots for _, slots in sites])
    order = np.argsort(keys, kind="stable")
    roots = keys[order]
    starts = np.flatnonzero(np.r_[True, roots[1:] != roots[:-1]])
    depth = np.arange(order.size) - np.repeat(starts, np.diff(np.r_[starts, order.size]))
    result = [order[starts].astype(np.int32)]
    for level in range(1, int(depth.max()) + 1):
        select = depth == level
        result.append((roots[select], order[select].astype(np.int32)))
    return tuple(result)


def build(graph, placement):
    """各设备只编号自己持有的共享根。边角多方共用时按根的交集配对。"""
    assignment = placement.assignment
    ranks = assignment.rank_of
    offset = [0] * assignment.size
    sites = defaultdict(list)
    peers = [defaultdict(list) for _ in offset]
    grouped = defaultdict(list)
    for row in graph.ownership.publications:
        grouped[row.owner].append(row)
    for owner, rows in grouped.items():
        root = ranks[owner]
        parts = defaultdict(list)
        for row in rows:
            parts[ranks[row.target]].append(row.source)
        parts[root] = [row.source for row in rows]
        keys = {r: np.unique(np.concatenate(v)) for r, v in parts.items()}
        sites[owner].append((keys[root], np.arange(keys[root].size) + offset[root]))
        for row in rows:
            r = ranks[row.target]
            slots = np.searchsorted(keys[r], row.source) + offset[r]
            sites[row.target].append((row.destination, slots))
        for a, b in combinations(keys, 2):
            if root in (a, b):
                common = keys[b if root == a else a]
            else:
                common = np.intersect1d(keys[a], keys[b], assume_unique=True)
            if common.size:
                peers[a][b].append(np.searchsorted(keys[a], common) + offset[a])
                peers[b][a].append(np.searchsorted(keys[b], common) + offset[b])
        for r, values in keys.items():
            offset[r] += values.size

    groups = {}
    for r, blocks in enumerate(assignment.blocks_of):
        names = tuple(n for n in blocks if n in sites)
        if not names:
            continue
        rows = tuple(
            tuple(np.concatenate(v).astype(np.int32, copy=False) for v in zip(*sites[n]))
            for n in names
        )
        slots = tuple(np.concatenate(v).astype(np.int32) for v in peers[r].values())
        tables = placement.upload(names[0], (rows, _levels(rows), slots))
        groups[r] = _Rank(names, tuple(peers[r]), *tables)
    return placement.devices, groups


def _sync_take(values, indices):
    return jnp.take(values, indices, axis=1, mode="clip")


def _merge(values, slots, incoming, dtype):
    # A 的双精度共享节点按 fminf 处理，单精度沿用 scatter-min 的 NaN 语义。
    minimum = jnp.fmin if dtype == jnp.float64 else jnp.minimum
    merged = minimum(_sync_take(values, slots), incoming)
    return values.at[:, slots].set(merged, unique_indices=True, wrap_negative_indices=False)


@jax.jit
def _sync_local(fields, sites, levels, slots):
    rows = tuple(
        _sync_take(v.reshape(v.shape[0], -1), ids).astype(jnp.float32)
        for v, (ids, _) in zip(fields, sites)
    )
    values = jnp.concatenate(rows, axis=1)
    local = _sync_take(values, levels[0])
    for dst, src in levels[1:]:
        local = _merge(local, dst, _sync_take(values, src), fields[0].dtype)
    return local, tuple(_sync_take(local, ids) for ids in slots)


@jax.jit
def _publish(fields, sites, local, slots, incoming):
    for ids, values in zip(slots, incoming):
        local = _merge(local, ids, values, fields[0].dtype)
    out = []
    for v, (ids, roots) in zip(fields, sites):
        flat = v.reshape(v.shape[0], -1)
        flat = flat.at[:, ids].set(
            _sync_take(local, roots).astype(v.dtype),
            unique_indices=True,
            wrap_negative_indices=False,
        )
        out.append(flat.reshape(v.shape))
    return tuple(out)


def synchronize(plan, dt, model, check):
    devices, groups = plan
    blocks, local, packets = {}, {}, {}
    for rank, g in groups.items():
        blocks[rank] = tuple(dt[n] for n in g.names)
        local[rank], send = _sync_local(blocks[rank], g.sites, g.levels, g.slots)
        packets.update(((rank, dst), v) for dst, v in zip(g.peers, send))
    if model is not None:
        # 局部步长不依赖已发布的组 RHS，二者在同一轮传输。
        (model.group_rhs,) = transfer.apply_many(
            ((model.group_rate, model.group_rhs),), check, consume=True, extra=packets
        )
    elif packets:
        transfer.apply_many((), extra=packets, devices=devices)
    result = dict(dt)
    for rank, g in groups.items():
        incoming = tuple(packets[src, rank] for src in g.peers)
        values = _publish(blocks[rank], g.sites, local[rank], g.slots, incoming)
        result.update(zip(g.names, values))
    return result
