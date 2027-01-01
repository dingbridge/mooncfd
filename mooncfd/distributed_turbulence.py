"""多设备湍流组装、动态滤波与壁模耦合。各块的物理计算复用 turbulence 和 wmles。"""

from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass, replace
from functools import partial
from math import prod
from types import SimpleNamespace
from weakref import proxy
from zipfile import ZipFile

import jax
import jax.numpy as jnp
import numpy as np

from . import bc as boundary_ops
from . import config as settings_api
from . import distributed_exchange as transfer
from . import exchange as exchanges
from . import grid as mesh_grid
from . import turbulence as turbulence_ops
from . import variables as flow_vars
from . import wmles
from .distributed_bc import supports_ghost
from .distributed_io import read_region


# 动态 KSGS 的一层含棱角交换。滤波、镜像及系数求解复用单卡公式。
def _layer(grid, ids):
    xyz = np.unravel_index(ids, grid.padded_shape)
    return np.logical_and.reduce(
        [(x >= grid.halo - 1) & (x <= grid.halo + n) for x, n in zip(xyz, grid.shape)]
    )


def _mirrored(bc, name, ids):
    # 只在一条 exterior 的源恰是另一条的目的时需要区分两次发布之间的镜像。
    g = bc.mesh.blocks[name].grid
    xyz = tuple(x - g.halo for x in np.unravel_index(ids, g.padded_shape))
    hit = np.zeros(ids.size, bool)
    for patch in bc.regions[name]:
        if patch.type not in ("symmetry", "slip"):
            continue
        d = 2 - patch.axis
        use = xyz[d] == (g.shape[d] if patch.side else -1)
        tangents = [x.clip(0, n - 1) for i, (x, n) in enumerate(zip(xyz, g.shape)) if i != d]
        for x, lo, hi in zip(tangents, patch.start, patch.stop):
            use &= (lo <= x) & (x < hi)
        hit |= use
    return (
        hit
        & _layer(g, ids)
        & supports_ghost(bc, name, xyz)
        & ~transfer.contains(bc.interior_extensions, name, ids)
    )


def _exterior(bc, rows):
    # 第二遍外侧发布读镜像后的值。若源已被第一遍覆盖，追到第一遍的原始供体。
    incoming = defaultdict(list)
    for src, dst, si, di in rows:
        incoming[dst].append((src, di, si))
    for src, dst, si, di in rows:
        keep = np.ones(si.size, bool)
        for owner, keys, values in incoming[src]:
            pos = np.searchsorted(keys, si).clip(max=keys.size - 1)
            at = np.flatnonzero(keys[pos] == si)
            if not at.size:
                continue
            at = at[~_mirrored(bc, src, si[at])]
            if at.size:
                # 第一遍在镜像之前，外侧初值只是本块核心的夹取延拓。
                g = bc.mesh.blocks[owner].grid
                xyz = np.unravel_index(values[pos[at]], g.padded_shape)
                anchor = tuple(x.clip(g.halo, g.halo + n - 1) for x, n in zip(xyz, g.shape))
                yield owner, dst, np.ravel_multi_index(anchor, g.padded_shape), di[at]
                keep[at] = False
        if keep.any():
            yield src, dst, si[keep], di[keep]


def prepare_filtering(layout, graph, bc):
    ordinary, donors, final = defaultdict(list), defaultdict(list), defaultdict(list)
    shell, exterior = [], []
    rows = transfer.halo_routes(graph, bc)
    for _ in graph.halo_plan.routes:
        src, dst, si, di = next(rows)
        if layout.check:
            donors[src].append(si)
        use = _layer(graph.blocks[dst].grid, di)
        if use.any():
            ordinary[dst].append(di[use])
            shell.append((src, dst, si[use], di[use]))
    external = tuple(rows)
    if layout.check:
        for src, _, si, _ in external:
            donors[src].append(si)
    for src, dst, si, di in _exterior(bc, external):
        if layout.check:
            final[src].append(si)
        use = _layer(graph.blocks[dst].grid, di)
        if use.any():
            exterior.append((src, dst, si[use], di[use]))
    shell.extend(exterior)
    for key, rows in (("sgs-input", shell), ("sgs-exterior", exterior)):
        layout.plans[key] = transfer.build_plan(graph, layout.placement, key, layout.padded, rows)
    return Dynamic(
        transfer.joined_indices(ordinary),
        transfer.joined_indices(donors),
        transfer.joined_indices(final),
    )


def _take(x, ids):
    return jnp.take(x.reshape(len(x), -1), ids, axis=1, mode="clip")


def _extend(field, params):
    periodic, reflection, first, last = params
    x = boundary_ops.pad(field, periodic)
    # 未发送的深层供体仍按单卡的两遍语义在本卡检查。
    ok = jnp.isfinite(_take(x, first)).all() if first is not None else None
    if reflection is not None:
        x = turbulence_ops.reflect(x, reflection)
    if last is not None:
        valid = jnp.isfinite(_take(x, last)).all()
        ok = valid if ok is None else ok & valid
    return x, ok


def _inputs(q, grad, inverse, p, data, ids, params):
    x, ok = _extend(turbulence_ops.inputs(q, grad, inverse), params)
    # 普通 halo 的速度、密度及逆雅可比在主场刷新中已同步，直接在接收卡恢复。
    four = jnp.concatenate((x[:3], x[9:]))
    if ids is not None:
        values = _take(p[:4], ids)
        weight = values[:1] / _take(data[10:11], ids)
        flat = four.reshape(4, -1)
        flat = flat.at[:, ids].set(
            jnp.concatenate((values[1:], weight)),
            mode="drop",
            wrap_negative_indices=False,
        )
        four = flat.reshape(four.shape)
    return x[3:9], four, ok


def _moments(six, four, delta, floor, params, *, mixed):
    x = jnp.concatenate((four[:3], six, four[3:]))
    raw, stats = turbulence_ops.moments(x, delta, floor, mixed)
    field, ok = _extend(raw, params)
    return field, stats, four[3], ok


def _contract(field, weights, delta, params):
    return _extend(
        turbulence_ops.contractions(turbulence_ops.smooth(field, weights, delta)), params
    )


def _quotient(field, weights, delta, maximum, small, threshold):
    raw, value = turbulence_ops.quotient(
        turbulence_ops.smooth(field, weights, delta), maximum, small, threshold
    )
    return raw, value, None


def _dissipation(q, group, mu, ck, delta, stats, floor, params):
    terms, threshold = turbulence_ops.dissipation(q, group, mu, ck, delta, stats, floor)
    field, ok = _extend(terms, params)
    return field, threshold, ok


@partial(jax.jit, static_argnames=("kernel", "mixed"))
def _batch(kernel, rows, mixed):
    kwargs = {} if mixed is None else {"mixed": mixed}
    *fields, flags = zip(*(kernel(*row, **kwargs) for row in rows))
    valid = [f for f in flags if f is not None]
    return tuple(fields), jnp.stack(valid).all() if valid else None


@dataclass
class Dynamic:
    ordinary: dict
    donors: dict
    final: dict

    def bind(self, plans):
        self.shell = plans["sgs-input"]
        self.exterior = plans["sgs-exterior"]
        self.publish = replace(plans["shared"], stage="sgs-Ck")
        for table in (self.ordinary, self.donors, self.final):
            for n, ids in table.items():
                table[n] = self.shell.placement.upload(n, ids)
        return self

    def evaluate(self, solver, groups, hydro, constants, mixed, floor_power, pending=()):
        models = solver.model.models
        params = {
            n: (
                solver.bc[n].plan.periodic,
                m.reflection,
                self.donors.get(n),
                self.final.get(n),
            )
            for n, m in models.items()
        }

        def run(kernel, row, *, mixed=None):
            checks, fields = [], []
            for rank, names in enumerate(solver.groups):
                result, valid = _batch(kernel, tuple(row(n, rank) for n in names), mixed)
                if not fields:
                    fields = [{} for _ in result]
                for target, values in zip(fields, result):
                    target.update(zip(names, values))
                if valid is not None:
                    checks.append(valid)
            transfer.verify_packet(checks)
            return fields

        def exchange(fields, stage):
            return replace(self.shell, stage=stage).apply(fields, consume=True)

        def coefficient(fields, name, threshold=None):
            return run(
                _quotient,
                lambda n, r: (
                    fields[n],
                    weights[n],
                    models[n].delta,
                    constants[r][name],
                    constants[r]["dynamic_small"],
                    None if threshold is None else threshold[n],
                ),
            )

        six, four = run(
            _inputs,
            lambda n, r: (
                solver.q[n],
                hydro[n][0],
                solver.geo[n].inverse,
                solver.p[n],
                solver.assembly.geometry[n]["data"],
                self.ordinary.get(n),
                params[n],
            ),
        )
        *extra, six, four = transfer.apply_many(
            (*pending, (self.shell, six), (self.exterior, four)),
            solver.exchange.check,
            consume=True,
        )
        if groups is None:
            groups = extra[0]
        fields, stats, weights = run(
            _moments,
            lambda n, r: (
                six[n],
                four[n],
                models[n].delta,
                constants[r]["dynamic_k_floor"],
                params[n],
            ),
            mixed=mixed,
        )
        six.clear()
        four.clear()
        fields = exchange(fields, "sgs-moments")
        (terms,) = run(_contract, lambda n, r: (fields[n], weights[n], models[n].delta, params[n]))
        fields.clear()
        raw_k, ck = coefficient(exchange(terms, "sgs-contractions"), "dynamic_Ck_max")
        ck = self.publish.apply(ck, solver.exchange.check, consume=True)
        terms, threshold = run(
            _dissipation,
            lambda n, r: (
                solver.q[n],
                groups[n],
                hydro[n][1],
                ck[n],
                models[n].delta,
                stats[n],
                floor_power[r],
                params[n],
            ),
        )
        raw_e, ce = coefficient(exchange(terms, "sgs-dissipation"), "dynamic_Ce_max", threshold)
        # Ce 只参与耗散源，交给调用方与反馈应力在同一轮发布。
        return {
            n: {
                "Ck": ck[n],
                "Ce": ce[n],
                "raw_Ck": raw_k[n],
                "raw_Ce": raw_e[n],
                "stats": stats[n],
            }
            for n in models
        }, tuple(extra)


@jax.jit
def _wall_fluxes(rows):
    out, failed = zip(*(wmles.wall_rhs(*row) for row in rows))
    return out, jnp.stack(failed).any()


def apply_walls(s, rhs, wall_faces):
    # 试步只用通量及失败判据，不写入显式壁面耦合器的解。

    checks = []
    for blocks_on_rank in s.groups:
        names = tuple(n for n in blocks_on_rank if n in s.implicit.walls)
        if not names:
            continue
        rows = []
        for n in names:
            rows.append((s.implicit.walls[n], s.p[n], rhs[n], wall_faces[n]))
        values, failed = _wall_fluxes(tuple(rows))
        rhs.update(zip(names, values))
        checks.append(failed)
    if any(jax.device_get(checks)):
        raise wmles.WallModelFailure(
            "WMLES coupling rejects failed wall model output before touching the RHS"
        )


# 标量边界赋值和扩散的最终供体。只为实际读取的轴向模板建表。
def _pins(graph, bc, merged):
    """逐面次序中，首次发布后只有新写的壁面和入口能改变共享值。"""
    if merged:
        return exchanges.merge_owners(bc.physical_owners), {}
    own = graph.ownership
    names = own.names
    base = np.cumsum([0, *(len(own.nodes[n]) for n in names)])
    offsets = dict(zip(names, base))

    def index(n, ids):
        return offsets[n] + np.searchsorted(own.nodes[n], ids)

    bits = np.zeros(base[-1], np.uint8)
    for n in names:
        grid = graph.blocks[n].grid
        for r in bc.regions[n]:
            if r.type in ("wall", *turbulence_ops.INLETS):
                ids = mesh_grid._face_indices(grid, r.face, r.start, r.stop)
                hit = np.intersect1d(ids, own.nodes[n])
                bits[index(n, hit)] |= 1 << r.face_index
    root = np.arange(base[-1])
    winner = root.copy()
    chosen = np.full(root.size, -1, np.int8)
    for i, owners in enumerate(bc.physical_owners):
        source = root.copy()
        for a, b, si, di in owners:
            source[index(b, di)] = index(a, si)
        writes = (bits[source] & (1 << i)) != 0
        if i == 0:
            winner[:] = source
        winner[writes] = source[writes]
        chosen[writes] = i
    # 若获胜的本地赋值之后又被其他面覆盖，单独保留获胜面。
    claims, overrides = [], defaultdict(list)
    for j, b in enumerate(names):
        ids = own.nodes[b]
        roots = (own.owner_blocks[b] == j) & (own.owner_indices[b] == ids)
        dst = index(b, ids[roots])
        src = winner[dst]
        ranks = np.searchsorted(base[1:], src, side="right")
        for k in np.unique(ranks):
            a = names[k]
            at = ranks == k
            pos, dest = src[at], dst[at]
            si, di = own.nodes[a][pos - base[k]], own.nodes[b][dest - base[j]]
            other = pos != dest
            if other.any():
                claims.append((a, b, si[other], di[other]))
            face = chosen[dest]
            later = (bits[pos] >> (face + 1)) != 0
            for f in np.unique(face[later]):
                overrides[a].append((int(f), si[later & (face == f)]))
    return claims, overrides


def _sources(graph, rows, owners):
    # 外壳初值来自截断到内区的点。先追到共享根，再追物理属主。
    claims = defaultdict(list)
    for a, b, si, di in owners:
        order = np.argsort(di)
        claims[b].append((a, di[order], si[order]))
    for a, b, si, di in rows:
        g = graph.blocks[a].grid
        xyz = tuple(
            (x - g.halo).clip(0, n - 1)
            for x, n in zip(np.unravel_index(si, g.padded_shape), g.shape)
        )
        ranks, ids = mesh_grid.resolve_owners(graph, a, xyz)
        for j in np.unique(ranks):
            name = graph.ownership.names[j]
            left = ranks == j
            for donor, keys, values in claims[name]:
                pos = np.searchsorted(keys, ids).clip(max=keys.size - 1)
                use = left & (keys[pos] == ids)
                if use.any():
                    yield (
                        donor,
                        b,
                        mesh_grid._padded_indices(values[pos[use]], graph.blocks[donor].grid),
                        di[use],
                    )
                    left[use] = False
            if left.any():
                yield (
                    name,
                    b,
                    mesh_grid._padded_indices(ids[left], graph.blocks[name].grid),
                    di[left],
                )


def _full_rows(graph, bc, axis):
    # 只有非滑移物理端点使用全通量。
    d = 2 - axis
    for r in graph.ownership.publications:
        b = r.target
        g = graph.blocks[b].grid
        xyz = np.unravel_index(r.destination, g.shape)
        tangents = xyz[:d] + xyz[d + 1 :]
        for side in (0, 1):
            face = mesh_grid.FACES[2 * axis + side]
            keep = (xyz[d] == (g.shape[d] - 1 if side else 0)) & bc.closure_masks[b, face][tangents]
            for patch in bc.regions[b]:
                if patch.face == face and patch.type in ("slip", "symmetry"):
                    active = np.ones(keep.size, bool)
                    for x, lo, hi in zip(tangents, patch.start, patch.stop):
                        active &= (x >= lo) & (x < hi)
                    keep &= ~active
            if keep.any():
                yield r.owner, b, r.source[keep], r.destination[keep]


def prepare_routes(layout, graph, bc, scheme):
    def add(key, rows, padded=False):
        shapes = layout.padded if padded else layout.core
        layout.plans[key] = transfer.build_plan(graph, layout.placement, key, shapes, rows)

    owners, overrides = _pins(graph, bc, layout.merged)
    shared = tuple(exchanges._route_rows(graph.ownership.publications))
    add("group", transfer.direct_routes(shared, owners, {})[0])
    if not layout.merged:
        # RHS 在逐面发布之间没有赋值，第一轮后所有副本相同。
        add("group-rhs", transfer.direct_routes(shared, bc.physical_owners[0], {})[0])
    radius = int(scheme[2:]) // 2
    axial, nearest = [], [[], [], []]
    # 严格模式保留完整的源检查，包括被模板裁掉的层和棱角。
    phi_donors, flux_donors = defaultdict(list), defaultdict(list)
    if layout.check:
        for donors, claims in ((phi_donors, owners), (flux_donors, ())):
            for name, _, ids, _ in _sources(graph, transfer.halo_routes(graph, bc), claims):
                donors[name].append(ids)
        for r in graph.ownership.publications:
            flux_donors[r.owner].append(
                mesh_grid._padded_indices(r.source, graph.blocks[r.owner].grid)
            )
    for a, b, si, di in transfer.halo_routes(graph, bc):
        g = graph.blocks[b].grid
        depth = np.stack(
            [
                np.maximum(g.halo - x, x - g.halo - n + 1)
                for x, n in zip(np.unravel_index(di, g.padded_shape), g.shape)
            ]
        )
        single = (depth > 0).sum(0) == 1
        take = single & (depth.max(0) <= radius)
        if take.any():
            axial.append((a, b, si[take], di[take]))
        for axis in range(3):
            take = single & (depth[2 - axis] == 1)
            if take.any():
                nearest[axis].append((a, b, si[take], di[take]))
    add("group-phi", _sources(graph, axial, owners), True)
    interior = mesh_grid.padded_publications(graph)
    for axis, rows in enumerate(nearest):
        add(f"diffusion-{axis}", (*interior, *_sources(graph, rows, ())), True)
        add(f"end-flux-{axis}", _full_rows(graph, bc, axis))
    checks = {}
    for name, ids in transfer.joined_indices(flux_donors).items():
        g = graph.blocks[name].grid
        checks[name] = np.ravel_multi_index(
            tuple(x - g.halo for x in np.unravel_index(ids, g.padded_shape)), g.shape
        )
    return overrides, transfer.joined_indices(phi_donors), checks


# 模型几何随本块装配。SST 共用壁面点树，WMLES 只保留壁柱模板。
def _wall_tree(catalog, regions):
    from scipy.spatial import cKDTree

    # 壁面点都在核心内，CGNS 的接口延拓及整块的外壳均无需读取。
    walls = [(name, r) for name, patches in regions.items() for r in patches if r.type == "wall"]
    size = sum(prod(b - a for a, b in zip(r.start, r.stop)) for _, r in walls)
    if not size:
        raise NotImplementedError("KOMEGA_SST requires a wall patch in the domain")
    points = np.empty((size, 3), np.float64)
    start = 0
    # take 按包围盒读文件。两张对面一起取会把中间的整个块也读进来。
    for name, r in walls:
        grid = catalog.blocks[name].grid
        ids = mesh_grid._face_indices(grid, r.face, r.start, r.stop)
        points[start : start + ids.size] = catalog.take(
            name, mesh_grid._padded_indices(ids, grid)
        ).T
        start += ids.size
    return cKDTree(points)


def _distance(tree, xyz, grid, dtype, tile_points):
    # 使用坐标原精度求最近壁，选完最近点才转成主场精度。
    core = xyz[(slice(None), *grid.interior)]
    distance = np.empty(grid.shape, dtype)
    for start in range(0, distance.size, tile_points):
        at = slice(start, start + tile_points)
        points = np.stack([v.flat[at] for v in core], axis=1)
        d, _ = tree.query(points, k=1)
        if not np.all(np.isfinite(d) & (d >= 0)):
            raise ValueError("Wall distance must be finite and non-negative")
        distance.flat[at] = d
    return distance


class Tables:
    def __init__(self, bc, cfg, placement, dtype, spec, params, wall, tile_points):
        self.bc, self.cfg, self.placement = bc, cfg, placement
        self.dtype = np.dtype(dtype).type
        self.kw = spec["name"] == "kw"
        self.sst = spec["model"] == "KOMEGA_SST"
        self.params, self.wall = params, wall
        self.tile_points = tile_points
        self.roots = {}
        self.models = {}
        self.tree = None

    def begin(self, coords):
        if self.sst:
            self.tree = _wall_tree(coords.catalog, self.bc.regions)

    def add(self, name, values, original_xyz, vg):
        bc = self.bc
        block = bc.mesh.blocks[name]
        grid = block.grid
        geo = mesh_grid.Geometry(
            grid,
            values["coordinates"][(slice(None), *grid.interior)],
            values["data"],
            (False,) * 3,
            (False,) * 3,
            "supplied_flux_curl",
            conservative=SimpleNamespace(authority=values["coordinates"], spacing=block.spacing),
        )
        closed = [bc.closure_masks[name, f] for f in mesh_grid.FACES]
        regions = bc.regions[name]
        boundary = turbulence_ops.boundary_plan(geo, regions, closed, self.kw)
        context = SimpleNamespace(
            direct=False,
            dtype=self.dtype,
            configuration=self.cfg,
            assembly=SimpleNamespace(geometry={name: geo}, boundary=bc),
            mesh=bc.mesh,
            bc={name: SimpleNamespace(regions=regions)},
            vg={name: vg},
        )
        reflection = distance = None
        if self.params.get("coefficient_mode") == "dynamic":
            reflection = turbulence_ops.reflection(context, name)
        if self.sst:
            distance = _distance(self.tree, original_xyz, grid, self.dtype, self.tile_points)
        device = self.placement.device_for(name)
        boundary, reflection, distance = jax.block_until_ready(
            jax.device_put((boundary, reflection, distance), device)
        )
        m = self.models[name] = SimpleNamespace(
            boundary=boundary,
            reflection=reflection,
            distance=distance,
            delta=None,
            parameters=dict(self.params),
            work={},
        )
        if self.wall is not None:
            m.wall_parameters = self.wall
            w = m.coupling = wmles.WallCoupling(context, name, self.wall, self.roots)
            # 断开当前块坐标、主机几何以及所有块的路由，运行期只用本卡的表。
            w.owner = None
            fields = {k: v for k, v in vars(w).items() if isinstance(v, jax.Array)}
            vars(w).update(jax.block_until_ready(jax.device_put(fields, device)))
        if len(self.models) == len(bc.mesh.blocks):
            del self.tree, self.roots, self.bc

    def finish(self, solver, curved):
        # 界面通量只要有一个非张量积块，所有块的标量端点都需用面度量。
        for rank, names in enumerate(solver.groups):
            device = self.placement.devices[rank]
            with jax.default_device(device):
                for name in names:
                    m = self.models[name]
                    block = solver.assembly.catalog.blocks[name]
                    area = None
                    if curved:
                        area = {
                            (name, a): jnp.stack(ends, axis=1).reshape(3, 2, -1)
                            for a, ends in enumerate(solver.boundary_area[name])
                        }
                    context = SimpleNamespace(
                        configuration=SimpleNamespace(grid=block.grid),
                        block_name=name,
                        endpoint_regions=solver.bc[name].regions,
                        _conservative_open=solver.exchange.conservative,
                        boundary_area=area,
                    )
                    convection = turbulence_ops.ScalarConvection(context)
                    m.endpoints = jax.block_until_ready(
                        jax.device_put(convection.plan(self.dtype), device)
                    )
                    m.area = None if area is None else tuple(area.values())
                    if not self.kw:
                        m.delta = turbulence_ops.filter_width(
                            solver.geo[name].inverse,
                            self.dtype(np.prod(block.spacing)),
                            self.dtype(self.params["delta_scale"]),
                        )
                    if self.wall is not None:
                        m.coupling.owner = SimpleNamespace(
                            gas=solver.params[rank].gas, vg=solver.vg, bc=solver.bc
                        )
        if self.wall is not None:
            plans = {n: m.coupling for n, m in self.models.items()}
            if not any(c.count for c in plans.values()):
                raise ValueError("WMLES requires at least one isothermal wall region")
            solver.wmles_couplings = plans
        return self.models


# 多设备输运组。每卡成组求值，交换只发生在数值依赖之间。
@jax.jit
def _pin(rows, gas, factor):
    result = []
    for original, q, p, plan, inlet, overrides in rows:
        args = (original, q, p, gas, plan, inlet, factor)
        group = turbulence_ops.pin_transport(*args, -1, True)
        for face, ids in overrides:
            value = jnp.where(face < 0, original, turbulence_ops.pin_transport(*args, face, True))
            shape = group.shape
            group = (
                group.reshape(shape[0], -1)
                .at[:, ids]
                .set(value.reshape(shape[0], -1)[:, ids])
                .reshape(shape)
            )
        result.append(group)
    return tuple(result)


@jax.jit
def _initial(values, q):
    return values[:, None, None, None] * q[0]


@jax.jit
def _adjust(original, prepared):
    return jnp.where(
        jnp.allclose(original, prepared, rtol=1.0e-12, atol=1.0e-13), original, prepared
    )


@jax.jit
def _prepare_model(rows, gas):
    return tuple(
        (turbulence_ops.padded_group(group, q, indices), turbulence_ops.flow_fields(p, g, vg, gas))
        for group, q, p, g, vg, indices in rows
    )


@jax.jit
def _closure(rows, gas, c, heat, factor):
    result = []
    donors = []
    for (
        q,
        p,
        g,
        vg,
        group,
        phi,
        hydro,
        periodic,
        boundary,
        inlet,
        mass,
        endpoints,
        area,
        distance,
        delta,
        ck,
        sign,
        ids,
        wall,
    ) in rows:
        h = (phi.shape[-1] - q.shape[-1]) // 2
        # 核心用本轮完成发布的守恒量，外层使用同一轮到达的供体原始变量。
        phi = jax.lax.dynamic_update_slice(phi, group / q[0], (0, h, h, h))
        k = turbulence_ops.ghosts(phi, p, g, gas, boundary, inlet, factor)
        advection = turbulence_ops.convection(k, p, mass, g, endpoints, area)
        logical = turbulence_ops.gradients(k, g, vg, boundary)
        grad, mu = hydro
        kw = delta is None
        if kw:
            w = turbulence_ops.closure(p, k, logical, grad, g, mu, distance, c)
            coefficient = w["diffusivity"]
        else:
            # 动态 Ce 只进入耗散源，等它随扩散通量发布后再扣除。
            constants = c if ck is None else dict(c, Ck=ck, Ce=0.0)
            w = turbulence_ops.les_closure(q, group, grad, mu, delta, constants)
            coefficient = w["coefficient"]
        f = turbulence_ops.pack(coefficient, logical, g, q if kw else None)
        tensor, faces = turbulence_ops.feedback_tensor(
            p, grad, mu, w["stress"], w["energy"], w["mu_t"], vg, periodic, gas, heat, wall, None
        )
        w.update(k=k, logical=logical, convection=advection, gradients=grad, mu=mu)
        # 跨轴反射时法向系数为偶，交叉项与全通量为奇。
        f = f * sign
        if ids is not None:
            donors.append((f, ids))
        parts = tuple(turbulence_ops.halo(f[:, :2, i], periodic) for i in range(3)) + tuple(
            f[:, 2, i] for i in range(3)
        )
        result.append((w, tensor, parts, faces))
    return tuple(result), transfer.finite_packet(tuple(donors)) if donors else None


@jax.jit
def _finish_model(rows, gas, heat):
    result = []
    for (
        rhs,
        q,
        p,
        g,
        vg,
        t,
        parts,
        sign,
        group,
        ce,
        delta,
        source,
        adv,
        k,
        boundary,
        inlet,
    ) in rows:
        if ce is not None:
            value = group[0] / q[0]
            source = source - (((ce * q[0]) * value) * flow_vars.sqrt(value)) / delta
        force = turbulence_ops.feedback(rhs, t, g, vg, p, gas, heat, source)
        h = (k.shape[-1] - q.shape[-1]) // 2
        # 全通量只有核心端点被 diffuse 读取。
        full = jnp.stack(parts[3:], axis=1)
        full = jnp.pad(full, ((0, 0), (0, 0), (h, h), (h, h), (h, h)))
        packed = jnp.concatenate((jnp.stack(parts[:3], axis=2), full[:, None]), axis=1) * sign
        total = turbulence_ops.diffuse(adv, k, packed, g, boundary.ends, source)
        diffusion = None
        if delta is None:
            total, diffusion = total
        rate = turbulence_ops.finish(total, rhs, boundary.rows, inlet, diffusion)
        result.append((rate, force[1:], source, diffusion, rhs + force))
    return tuple(result)


class Coupling(turbulence_ops.TransportGroup):
    """多设备输运组。各卡持有独立的参数、边界表和模型场。"""

    def __init__(self, layout, graph, bc, cfg, opt, dtype, selection, initial, tile_points):
        super().__init__(selection, initial, opt["viscous"])
        place = self.placement = layout.placement
        self.tables = Tables(bc, cfg, place, dtype, self.spec, self.resolved, self.wall, tile_points)
        self.dynamic = None
        if self.resolved.get("coefficient_mode") == "dynamic":
            self.dynamic = prepare_filtering(layout, graph, bc)
            self.mixed = self.resolved["dynamic_moments_mixed"]
        args = self.constants_for(cfg.physics, dtype)
        self.constants, self.heat, self.factor, self.floor = zip(
            *(place.upload(names[0], args) for names in place.assignment.blocks_of)
        )
        overrides, phi_checks, flux_checks = prepare_routes(layout, graph, bc, cfg.schemes.viscous)
        self.phi_checks = {
            n: place.upload(n, ids.astype(np.int32)) for n, ids in phi_checks.items()
        }
        self.flux_checks = {
            n: place.upload(n, ids.astype(np.int32)) for n, ids in flux_checks.items()
        }
        self.overrides = {
            n: place.upload(n, tuple((np.int32(f), ids) for f, ids in rows))
            for n, rows in overrides.items()
        }
        self.signs = {
            n: place.upload(n, turbulence_ops.flux_signs(axes, dtype))
            for n, axes in graph.signs.items()
        }

    def bind(self, plans):
        self.pin = plans["group"]
        self.group_rate = plans.get("group-rhs", replace(self.pin, stage="group-rhs"))
        self.phi = plans["group-phi"]
        self.diffusion = tuple(
            plans[f"{kind}-{axis}"] for kind in ("diffusion", "end-flux") for axis in range(3)
        )
        if self.dynamic is not None:
            self.dynamic.bind(plans)
            self.ce = replace(plans["shared"], stage="Ce")

    def finish(self, solver, curved):
        self.owner = proxy(solver)
        self.models = self.tables.finish(solver, curved)
        del self.tables
        self.couplings = getattr(solver, "wmles_couplings", {})
        self.wall_stencils = {n: c.face_stencil for n, c in self.couplings.items() if c.count}
        self.group_q, self.group_eval, self.group_rhs = {}, {}, {}
        self._feedback = None
        self._local_force = None
        self._published = {}
        self.sample = next(iter(self.models.values()))

    def _pinned(self, groups):
        s = self.owner
        fields = {}
        for rank, names in enumerate(s.groups):
            rows = tuple(
                (
                    groups[n],
                    s.q[n],
                    s.p[n],
                    self.models[n].boundary,
                    self.inlet(self.models[n], n),
                    self.overrides.get(n, ()),
                )
                for n in names
            )
            fields.update(zip(names, _pin(rows, s.params[rank].gas, self.factor[rank])))
        return fields

    def initialize(self, groups):
        s = self.owner
        if groups is None:
            values = np.asarray(settings_api.uniform_values(self.spec, self.initial), s.dtype)
            for names in s.groups:
                base = self.placement.upload(names[0], values)
                for n in names:
                    self.group_q[n] = _initial(base, s.q[n])
        else:
            if not isinstance(groups, Mapping):
                with ZipFile(groups) as archive:
                    if sorted(archive.namelist()) != sorted(n + ".npy" for n in s.q):
                        raise ValueError("Group initial fields must match blocks exactly")
            for n, q in s.q.items():
                shape = (len(self.variables), *q.shape[-3:])
                v = (
                    groups[n]
                    if isinstance(groups, Mapping)
                    else read_region(groups, n, {shape: (None,) * 4})
                )
                if np.shape(v) != shape:
                    raise ValueError(f"Invalid {self.name} shape for {n}, expected {shape}")
                if isinstance(v, jax.Array):
                    value = jax.device_put(v, self.placement.device_for(n)).astype(s.dtype)
                else:
                    value = self.placement.upload(n, np.asarray(v, s.dtype))
                self.group_q[n] = value
                del v
        self.group_eval = self.pin.apply(self._pinned(self.group_q), s.exchange.check, consume=True)
        if groups is not None:
            self.group_q = {n: _adjust(v, self.group_eval[n]) for n, v in self.group_q.items()}

    def clear_work(self):
        self._local_force = None
        self._published = {}
        self._feedback, self.group_rhs, self.group_eval = None, {}, {}
        for m in self.models.values():
            m.work = {}

    @property
    def feedback(self):
        """独立反馈场仅在显式读取时补齐副本。连续输出可与 RHS 一起发布。"""
        if self._local_force is not None:
            plan = replace(self.owner.publish_rhs, stage="feedback")
            self._published = plan.apply(self._local_force, self.owner.exchange.check, consume=True)
            self._local_force = None
        if self._feedback is None:
            self._feedback = {
                n: jnp.concatenate((jnp.zeros_like(v[:1]), v)) for n, v in self._published.items()
            }
            self._published = {}
        return self._feedback

    def exchange(self, pending, candidate):
        s = self.owner
        groups = self._pinned(self.group_q if candidate is None else candidate[self.name])
        phi, hydro = {}, {}
        for rank, names in enumerate(s.groups):
            rows = tuple(
                (groups[n], s.q[n], s.p[n], s.geo[n], s.vg[n], s.bc[n].plan.periodic) for n in names
            )
            for n, (v, h) in zip(names, _prepare_model(rows, s.params[rank].gas)):
                phi[n], hydro[n] = v, h
        items = [(self.pin, groups), (self.phi, phi), *pending]
        if self.phi_checks:
            checks = []
            for names in s.groups:
                sources = tuple((phi[n], self.phi_checks[n]) for n in names if n in self.phi_checks)
                if sources:
                    checks.append(transfer.finite_packet(sources))
            transfer.verify_packet(checks)
        if self.dynamic is None:
            values = transfer.apply_many(items, s.exchange.check, consume=True)
            dynamic = None
        else:
            dynamic, values = self.dynamic.evaluate(
                s, None, hydro, self.constants, self.mixed, self.floor, items
            )
        self.group_eval, phi, *faces = values
        return faces, (phi, hydro, dynamic)

    def _walls(self, result, wall_faces):
        s = self.owner
        fields, checks = {}, {}
        for n, wall in self.couplings.items():
            if not wall.count:
                continue
            rank = self.placement.assignment.rank_of[n]
            with jax.default_device(self.placement.devices[rank]):
                v, rho, t = wmles.sample_wall(s.p[n], wall.exchange_padded)
                fields[n], checks[n] = wall.model.submit(
                    v, wall.n_hat, rho, t, wall.heights, wall.temperature
                )
                wall.f_molecular, wall.f_sgs = wall_faces[n]
        # 所有壁柱先发起求解。每块只回读定长数值判据，按原块序处理失败。
        reports = jax.device_get(checks)
        for n, values in fields.items():
            wall = self.couplings[n]
            sol = wall.accept(wall.model.solution(values, reports[n]))
            result[n] = wall.apply(result[n], s.p[n], tau_wall=sol.tau_wall, q_wall=sol.q_wall)

    def evaluate(self, rhs, prepared, *, publish=True):
        s = self.owner
        phi, hydro, dynamic = prepared
        tensors, parts = {}, [{} for _ in self.diffusion]
        wall_faces = {}
        checks = []
        for rank, names in enumerate(s.groups):
            rows = []
            for n in names:
                m = self.models[n]
                rows.append(
                    (
                        s.q[n],
                        s.p[n],
                        s.geo[n],
                        s.vg[n],
                        self.group_eval[n],
                        phi[n],
                        hydro[n],
                        s.bc[n].plan.periodic,
                        m.boundary,
                        m.inlet,
                        s.mass[n],
                        m.endpoints,
                        m.area,
                        m.distance,
                        m.delta,
                        None if dynamic is None else dynamic[n]["Ck"],
                        self.signs[n],
                        self.flux_checks.get(n),
                        self.wall_stencils.get(n),
                    )
                )
            output, valid = _closure(
                tuple(rows),
                s.params[rank].gas,
                self.constants[rank],
                self.heat[rank],
                self.factor[rank],
            )
            if valid is not None:
                checks.append(valid)
            for n, (w, t, pieces, faces) in zip(names, output):
                if faces is not None:
                    wall_faces[n] = faces
                self.models[n].work = w
                tensors[n] = t
                for dst, v in zip(parts, pieces):
                    dst[n] = v
        del rows, output, pieces, t, v
        phi.clear()
        hydro.clear()
        if s.exchange.check:
            transfer.verify_packet(checks)
            s.exchange.halo.validate(tensors)
        items = [(s.viscous, tensors), *zip(self.diffusion, parts)]
        if dynamic is not None:
            items.append((self.ce, {n: d.pop("Ce") for n, d in dynamic.items()}))
        tensors, *parts = transfer.apply_many(items, s.exchange.check, consume=True)
        del items
        ce = None if dynamic is None else parts.pop()
        force, result = {}, {}
        for rank, names in enumerate(s.groups):
            rows = []
            for n in names:
                m = self.models[n]
                w = m.work
                if dynamic is not None:
                    w.update(dynamic[n], Ce=ce[n])
                rows.append(
                    (
                        rhs[n],
                        s.q[n],
                        s.p[n],
                        s.geo[n],
                        s.vg[n],
                        tensors[n],
                        tuple(d[n] for d in parts),
                        self.signs[n],
                        self.group_eval[n],
                        w.get("Ce"),
                        m.delta,
                        w["source"],
                        w["convection"],
                        w["k"],
                        m.boundary,
                        m.inlet,
                    )
                )
            output = _finish_model(tuple(rows), s.params[rank].gas, self.heat[rank])
            for n, (rate, feedback, source, diffusion, total) in zip(names, output):
                w = self.models[n].work
                w["source"] = source
                if self.kw:
                    w["face_diffusion"] = diffusion
                self.group_rhs[n], force[n], result[n] = rate, feedback, total
        del rows, output, tensors, parts
        if self.couplings:
            if publish:
                self._walls(result, wall_faces)
            else:
                apply_walls(s, result, wall_faces)
        if not publish:
            # 隐式主量只用根上的 RHS，增量投影后再发。组有独立的物理属主。
            if s.exchange.check:
                s.publish_rhs.validate(force)
                s.publish_rhs.validate(result)
            return result
        # 共享根不被发布改写，普通推进只发送已含反馈的主 RHS 和组 RHS。
        items = [(s.publish_rhs, result), (self.group_rate, self.group_rhs)]
        if s.publish_feedback:
            items.append((replace(s.publish_rhs, stage="feedback"), force))
        else:
            self._local_force = force
            if s.exchange.check:
                s.publish_rhs.validate(force)
        published, self.group_rhs, *extra = transfer.apply_many(items, s.exchange.check, consume=True)
        if extra:
            self._published = extra[0]
        return published
