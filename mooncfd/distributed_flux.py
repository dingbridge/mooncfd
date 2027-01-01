"""多设备空间离散。装配度量与传感器，按块计算主流场右端项。"""

from collections import defaultdict
from dataclasses import dataclass
from functools import partial
from math import prod
from types import SimpleNamespace
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import Mesh, NamedSharding
from jax.sharding import PartitionSpec as P

from . import bc as boundary_ops
from . import config as settings_api
from . import distributed_exchange as transfer
from . import exchange as exchanges
from . import flux as flux_ops
from . import grid as mesh_grid
from . import variables as flow_vars
from . import viscous as viscous_ops
from .distributed_bc import verify_errors


# 逐块建立空间算子的固定表。几何 halo 发布后，在各块所属设备上切出通量度量。
class OperatorBlock(NamedTuple):
    geo: mesh_grid.DeviceGeometry
    vg: viscous_ops.ViscousPlan | None
    metrics: tuple
    boundary_area: tuple
    reference: tuple
    sensor: flux_ops.Sensor | None


@partial(jax.jit, static_argnames=("halo", "node_area", "reference", "curved"))
def _extract(data, curl, halo, node_area, reference, curved):
    core = (slice(halo, -halo),) * 3
    inverse = data[(10, *core)]
    jacobian = data[(9, *core)]
    area = data[:9].reshape(3, 3, *data.shape[1:]) if node_area else None
    ref = ()
    if reference:
        # 三轴共用同一个含 halo 的雅可比，面面积复用装配时的设备数组。
        ref = (flow_vars.trim(data[9], halo), tuple(flow_vars.trim(a, halo) for a in curl))
    rows = []
    if curved is not None:
        # 与 interface.geometry 的 NumPy 布局相同，只在重构方向保留四层。
        for axis in range(3):
            sel = list(core)
            sel[2 - axis] = slice(halo - 4, inverse.shape[2 - axis] + halo + 4)
            source = curl[axis] if curved else data[3 * axis : 3 * axis + 3]
            rows.append(jnp.moveaxis(source[(slice(None), *sel)], -1 - axis, -1))
    return area, inverse, jacobian, ref, tuple(rows)


class Builder:
    def __init__(self, bc, cfg, opt, placement, dtype):
        self.bc = bc
        self.schemes = cfg.schemes
        self.placement = placement
        self.dtype = np.dtype(dtype)
        self.interface = opt["flux"] in settings_api.INTERFACE_FLUXES
        self.reference = opt["flux"] == "REFERENCE_LF"
        self.viscous = opt["viscous"]
        self.spec, self.thresholds = flux_ops.flux_spec(opt["flux"], self.schemes)
        self.node_area = bool(self.thresholds) or not (self.interface or self.reference)
        self.curved = False
        self.tables = None
        self.pending = {}

    def add(self, name, values, original_xyz, corners):
        bc = self.bc
        block = bc.mesh.blocks[name]
        if self.interface and not self.curved:
            self.curved = not mesh_grid.is_tensor_product(original_xyz, block.grid)
        device = self.placement.device_for(name)
        vg = sensor = None
        # A 的两个建表函数在返回前直接上传。限定默认设备，再显式提交并同步，
        # 使本块主机临时量在下一块读入前即可释放。
        with jax.default_device(device):
            if self.viscous:
                geo = SimpleNamespace(
                    grid=block.grid,
                    data=values["data"],
                    spacing=block.spacing,
                    conservative=SimpleNamespace(
                        authority=values["coordinates"], corner_closure=corners
                    ),
                )
                raw = viscous_ops.viscous_tables(
                    geo,
                    bc,
                    name,
                    bc.regions[name],
                    self.schemes.viscous_end_order,
                    self.schemes.viscous,
                )
                if self.tables is not None:
                    wall = None
                    if self.tables.wall is not None:
                        curl, weights = jax.tree.map(
                            lambda v: np.asarray(v, dtype=self.dtype),
                            (raw.curl, raw.weights),
                        )
                        wall = SimpleNamespace(curl=curl, weights=weights)
                        del curl, weights
                    self.tables.add(name, values, original_xyz, wall)
                    del wall
                vg = boundary_ops.device(raw, self.dtype)
                del raw
            if self.thresholds:
                context = SimpleNamespace(
                    bc=bc.mesh.blocks,
                    direct=False,
                    assembly=SimpleNamespace(boundary=bc),
                    mesh=bc.mesh,
                    dtype=self.dtype,
                )
                sensor = flux_ops.build(context, name, *self.thresholds)
            tables = jax.block_until_ready(jax.device_put((vg, sensor), device))
        self.pending[name] = tables
        # 到这里物理面、壁面和黏性表都已取完本块坐标。只上传推进实际需要的度量。
        del values["coordinates"]
        if not (self.reference or self.interface):
            del values["area"]
        if not self.reference:
            del values["faces"]
        if len(self.pending) == len(bc.mesh.blocks):
            del self.bc

    def finish(self, state):
        assembly = state.assembly
        result = {}
        for name, block in assembly.catalog.blocks.items():
            values = assembly.geometry[name]
            g = block.grid
            area, inverse, jacobian, ref, rows = _extract(
                values["data"],
                values.pop("area", ()),
                g.halo,
                self.node_area,
                self.reference,
                self.curved if self.interface else None,
            )
            spacing = self.placement.upload(name, np.asarray(block.spacing, self.dtype))
            geo = mesh_grid.DeviceGeometry(area, inverse, jacobian, spacing)
            metrics = ends = (None,) * 3
            if self.interface:
                corners = assembly.closures[name] if self.curved else ((False, False),) * 3
                weights = self.placement.upload(
                    name,
                    tuple(
                        (
                            mesh_grid.face_coefficients(
                                g.shape[2 - i], corners[i], mesh_grid.FACE_WEIGHTS
                            ).astype(self.dtype),
                            np.bool_(self.curved),
                        )
                        for i in range(3)
                    ),
                )
                metrics = tuple((row, *w) for row, w in zip(rows, weights))
                ends = tuple(flux_ops.end_area(m) for m in metrics)
            if self.reference:
                jac, curl = ref
                ref = tuple((a, jac, face) for a, face in zip(curl, values.pop("faces")))
            vg, sensor = self.pending.pop(name)
            b = state.bc[name]
            b.plan = b.plan._replace(sensor=sensor, reference=ref)
            tables = OperatorBlock(geo, vg, metrics, ends, ref, sensor)
            result[name] = jax.block_until_ready(tables)
            # 动态 SGS 在每级滤波仍需原始含 halo 的度量。其余仅用提取后的表。
            if state.model is None or state.model.dynamic is None:
                del values["data"]
        return result


# HybridAuto 在设备内按块求值。全局归一化与 LF 三向谱速共用一轮集合通信。
def _adjacent(bc, dst, di, low_only, smooth):
    """面只读一层。二阶差分传感器按左节点选模板，平滑不改物理面。"""
    g = bc.mesh.blocks[dst].grid
    xyz = tuple(p - g.halo for p in np.unravel_index(di, g.padded_shape))
    outside = sum(((p < 0) | (p >= n)).astype(np.int8) for p, n in zip(xyz, g.shape))
    use = outside == 1
    for p, n in zip(xyz, g.shape):
        use &= (p >= -1) & (p < n if low_only else p <= n)
    if smooth and use.any():
        rows = np.flatnonzero(use)
        at = tuple(p[rows].clip(0, n - 1) for p, n in zip(xyz, g.shape))
        for i, face in enumerate(mesh_grid.FACES):
            d = 2 - i // 2
            end = g.shape[d] - 1 if i % 2 else 0
            wall = bc.reconstruction_masks[dst, face][at[:d] + at[d + 1 :]]
            use[rows] &= ~((at[d] == end) & wall)
    return use


@dataclass
class Sensor:
    count: int
    checks: dict
    sharding: object = None
    smooth: object = None
    mark: object = None
    mean: tuple | None = None

    def finish(self, upload, plans):
        self.checks = {n: upload.upload(n, ids) for n, ids in self.checks.items()}
        self.smooth = plans.get("sensor-smooth")
        self.mark = plans.get("sensor-mark")
        return self


def prepare_sensors(layout, graph, bc, spec):
    style, _, smooth = spec.hybrid or (0, 0, False)
    count = 0
    if style == 1:
        # 属主数只与拓扑有关。用 Python 整数先去掉副本，避免 FP32 作业的 int32 全域计数溢出。
        count = sum(prod(g) for g in layout.core.values()) - sum(
            r.destination.size for r in graph.ownership.publications
        )
    state = Sensor(count, {})
    devices = layout.placement.devices
    if len(devices) > 1 and (count or spec.flux == "LF"):
        state.sharding = NamedSharding(Mesh(devices, ("rank",)), P("rank"))
    if not style:
        return state
    routes = {"sensor-mark": []}
    if smooth:
        routes["sensor-smooth"] = []
    donors = defaultdict(list)
    for src, dst, si, di in transfer.halo_routes(graph, bc):
        if layout.check:
            donors[src].append(si)
        for name, rows in routes.items():
            use = _adjacent(bc, dst, di, style == 2, name == "sensor-smooth")
            if use.any():
                rows.append((src, dst, si[use], di[use]))
    for name, rows in routes.items():
        layout.plans[name] = transfer.build_plan(graph, layout.placement, name, layout.padded, rows)
    # 严格模式仍检查原两轮全部供体，裁掉的行只在源卡检查，不随包发送。
    state.checks = {n: np.unique(np.concatenate(parts)) for n, parts in donors.items()}
    return state


@partial(jax.jit, static_argnames=("style", "degree", "lf"))
def _local(rows, gas, style, degree, lf):
    values, stats, speeds = [], [], []
    for p, geo, sensor in rows:
        if style:
            v, stat = flux_ops.raw(p, geo, gas, sensor, style, degree)
            values.append(v)
            if stat is not None:
                stats.append(stat)
        if lf:
            speeds.append(jnp.stack([flux_ops.speed(p, a, gas) for a in geo.area]))
    fields = []
    if stats:
        total, _, pressure, scale = zip(*stats)
        fields.append(
            jnp.stack(
                (
                    jnp.stack(total).sum(),
                    jnp.stack(pressure).max(),
                    jnp.stack(scale).max(),
                )
            )
        )
    if lf:
        fields.append(jnp.stack(speeds).max(axis=0))
    return tuple(values), jnp.concatenate(fields)[None] if fields else None


@partial(jax.jit, static_argnames=("count", "lf"))
def _reduce(rows, count, lf):
    mean = None
    if count:
        stat = (
            rows[:, 0].sum(),
            jnp.asarray(count, rows.dtype),
            rows[:, 1].max(),
            rows[:, 2].max(),
        )
        mean = flux_ops.normalization((stat,))
    return mean, rows[:, -3:].max(axis=0) if lf else None


@partial(jax.jit, static_argnames=("mesh", "count", "lf"))
def _global(data, mesh, count, lf):
    @partial(jax.shard_map, mesh=mesh, in_specs=P("rank"), out_specs=P())
    def reduce(local):
        if count:
            # 混合 SUM 与 MAX 时只收集一次每卡摘要。各卡按相同次序得出归一化分母。
            rows = jax.lax.all_gather(local, "rank", tiled=True, to="invarying")
            return _reduce(rows, count, lf)
        return None, jax.lax.pmax(local[0], "rank")

    return reduce(data)


def _collect(parts, sharding, count, lf):
    array = jax.make_array_from_single_device_arrays(
        (len(parts), parts[0].shape[1]), sharding, parts
    )
    result = _global(array, sharding.mesh, count, lf)
    return jax.tree.map(lambda v: tuple(s.data for s in v.addressable_shards), result)


class _Field(NamedTuple):
    sensor: object
    periodic: tuple


@partial(jax.jit, static_argnames=("smooth", "second"))
def _extend_sensor(rows, mean, smooth, second):
    data, checks = [], []
    for value, plan, ids in rows:
        v = (
            flux_ops.smooth_field(value, plan)
            if second
            else flux_ops.extend(value, mean, plan, smooth)
        )
        data.append(v)
        if ids is not None:
            checks.append(jnp.isfinite(jnp.take(v.ravel(), ids, mode="clip")).all())
    return tuple(data), jnp.stack(checks).all() if checks else None


@partial(jax.jit, static_argnames=("style",))
def _mark(rows, style):
    return tuple(flux_ops.mark(v, sensor, style) for v, sensor in rows)


def evaluate_sensor(solver):
    style, degree, smooth = solver.spec.hybrid or (0, 0, False)
    lf = solver.spec.flux == "LF"
    marks = {n: (None,) * 3 for n in solver.bc}
    if not (style or lf):
        return marks, None
    state = solver.sensor
    plans = {n: _Field(b.plan.sensor, b.plan.periodic) for n, b in solver.bc.items()}
    data, parts = {}, []
    for rank, names in enumerate(solver.groups):
        rows = tuple((solver.p[n], solver.geo[n], plans[n].sensor) for n in names)
        values, part = _local(rows, solver.params[rank].gas, style, degree, lf)
        data.update(zip(names, values))
        parts.append(part)
    alpha = None
    if state.count or lf:
        if len(parts) == 1:
            result = _reduce(parts[0], state.count, lf)
            state.mean, alpha = jax.tree.map(lambda v: (v,), result)
        else:
            state.mean, alpha = _collect(tuple(parts), state.sharding, state.count, lf)
        if state.mean is not None and not 0 <= float(state.mean[0]) < np.inf:
            raise ValueError("Invalid global sensor normalization")
    if not style:
        return marks, alpha
    for second in range(1 + int(smooth)):
        checks = []
        for rank, names in enumerate(solver.groups):
            rows = tuple((data[n], plans[n], state.checks.get(n)) for n in names)
            mean = None if state.mean is None or second else state.mean[rank]
            values, valid = _extend_sensor(rows, mean, smooth, bool(second))
            data.update(zip(names, values))
            if valid is not None:
                checks.append(valid)
        transfer.verify_packet(checks)
        route = state.smooth if smooth and not second else state.mark
        data = route.apply(data, consume=True)
    for names in solver.groups:
        rows = tuple((data[n], plans[n].sensor) for n in names)
        marks.update(zip(names, _mark(rows, style)))
    return marks, alpha


# 多设备空间算子。
def viscous_plan(layout, graph, scheme):
    # 散度仅沿坐标线读取相邻块。对称应力的重复项、壳层的棱角和模板外的层均不用传。
    radius = int(scheme[2:]) // 2
    routes = []
    for a, b, si, di in exchanges._route_rows(graph.halo_plan.routes):
        g = graph.blocks[b].grid
        point = np.unravel_index(di, g.padded_shape)
        depth = np.stack(
            [np.maximum(g.halo - x, x - (g.halo + n - 1)) for x, n in zip(point, g.shape)]
        )
        keep = ((depth > 0).sum(axis=0) == 1) & (depth.max(axis=0) <= radius)
        if keep.any():
            routes.append((a, b, si[keep], di[keep]))
    return transfer.build_plan(graph, layout.placement, "viscous", layout.padded, routes)


@partial(jax.jit, static_argnames=("i", "spec", "tile_points"))
def _produce(blocks, gas, alpha, mach, transverse, counts, i, spec, tile_points):
    result = []
    for p, g, masks, ends, metric, ref, marks in blocks:
        error = None
        if spec.flux == "REFERENCE_LF":
            h = (p.shape[-1] - g.inverse.shape[-1]) // 2
            value, error = flux_ops.reference_flux(
                flow_vars.trim(p, h), ref, gas, masks, ends, i, spec, marks, compact=True
            )
        elif spec.flux in settings_api.INTERFACE_FLUXES:
            value, num = flux_ops.interface_faces(p, g, gas, metric, mach, i, spec, transverse)
            counts = flux_ops.accumulate_counts(*counts, num)
        else:
            value = flux_ops.split_block(
                p,
                g,
                gas,
                masks,
                i,
                spec,
                None if alpha is None else alpha[i],
                marks,
                tile_points,
            )
        result.append((value, error))
    return tuple(result), counts


@jax.jit
def _tensors(rows, gas):
    return tuple(
        viscous_ops.tensor(p, g, vg, gas, periodic, compact=True) for p, g, vg, periodic in rows
    )


@partial(jax.jit, static_argnames=("keep",))
def _finish(rows, gas, keep):
    result = []
    for p, g, ends, policy, boundary, values, vg, t in rows:
        rhs = None
        mass = []
        saved = []
        for i, f in enumerate(values):
            pair = None if ends is None else ends[2 * i : 2 * i + 2]
            rhs, snap = flux_ops.finish(rhs, p, g, gas, f, pair, policy, i, boundary[i])
            mass.append(snap)
            if keep:
                saved.append(f if len(f) == 2 else jnp.concatenate((f, jnp.zeros_like(f))))
        if t is not None:
            rhs = viscous_ops.add_viscous(rhs, t, g, vg, p, gas)
        result.append((rhs, tuple(mass), tuple(saved)))
    return tuple(result)


def hydro_rhs(s, groups=None):
    spec, x = s.spec, s.exchange
    plans = {n: b.plan for n, b in s.bc.items()}
    pending = []
    errors = []
    for i, plan in enumerate(x.faces):
        pair = slice(2 * i, 2 * i + 2)
        fields, flags = {}, {}
        for rank, names in enumerate(s.groups):
            param = s.params[rank]
            rows = tuple(
                (
                    s.p[n],
                    s.geo[n],
                    plans[n].reconstruction[pair],
                    plans[n].endpoints[pair],
                    s.metrics[n],
                    plans[n].reference[i] if plans[n].reference else None,
                    s.marks[n][i],
                )
                for n in names
            )
            values, s.counts[rank] = _produce(
                rows,
                param.gas,
                None if s.alpha is None else s.alpha[rank],
                param.mach_ref,
                s.transverse[rank],
                s.counts[rank],
                i,
                spec,
                s.tile_points,
            )
            for n, (field, flag) in zip(names, values):
                fields[n], flags[n] = field, flag
        if spec.flux == "REFERENCE_LF":
            errors.extend((s.bc[n], flags[n]) for n in s.bc)
        pending.append((plan, fields))
    if errors:
        verify_errors(errors, s.groups, s.assembly.placement.assignment.rank_of, 0)
    molecular = s.viscous is not None and s.model is None
    if molecular:
        tensors = {}
        for rank, names in enumerate(s.groups):
            rows = tuple((s.p[n], s.geo[n], s.vg[n], plans[n].periodic) for n in names)
            tensors.update(zip(names, _tensors(rows, s.params[rank].gas)))
        pending.append((s.viscous, tensors))
    if x.check and molecular:
        # 原黏性 halo 的外层供体也必须满足有限性；在源卡核完，不增加载荷。
        x.halo.validate(tensors)
    if s.model is None:
        data = transfer.apply_many(pending, x.check, consume=True)
        prepared = None
    else:
        data, prepared = s.model.exchange(pending, groups)
    del pending, fields, values, field
    rhs = {}
    s.faces = [{} for _ in range(3)] if not s.shared else []
    for rank, names in enumerate(s.groups):
        rows = tuple(
            (
                s.p[n],
                s.geo[n],
                None if spec.flux == "REFERENCE_LF" else plans[n].endpoints,
                plans[n].conservative,
                s.boundary_area[n],
                tuple(a[n] for a in data[:3]),
                s.vg[n],
                data[3][n] if molecular else None,
            )
            for n in names
        )
        done = _finish(rows, s.params[rank].gas, not s.shared)
        for n, (r, mass, saved) in zip(names, done):
            rhs[n], s.mass[n] = r, mass
            for out, field in zip(s.faces, saved):
                out[n] = field
    return rhs, prepared


def evaluate(s, groups=None):
    rhs, prepared = hydro_rhs(s, groups)
    if s.model is not None:
        return s.model.evaluate(rhs, prepared)
    return s.publish_rhs.apply(rhs, s.exchange.check, consume=True)
