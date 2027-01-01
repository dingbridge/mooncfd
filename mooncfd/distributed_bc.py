"""多设备物理边界。构造边界表和外层供体，按设备刷新流场状态。"""

from collections import defaultdict
from copy import copy
from dataclasses import dataclass, replace
from functools import partial
from types import MappingProxyType, SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np

from . import bc as boundary_ops
from . import bc_plan
from . import distributed_exchange as transfer
from . import grid as mesh_grid
from .distributed_grid import _index, crossing


# 按外壳片仲裁物理 ghost。单块度量仍在主机时构造本卡边界表。
def supports_ghost(bc, name, xyz):
    shape = bc.mesh.blocks[name].grid.shape
    use = np.ones(xyz[0].size, bool)
    for axis, n in enumerate(shape[::-1]):
        p = xyz[2 - axis]
        for side, outside in enumerate((p < 0, p >= n)):
            if outside.any():
                use &= ~outside | bc._physical_at(name, mesh_grid.FACES[2 * axis + side], xyz)
    return use


def _physical_source(bc, name, xyz):
    """先用本地物理 ghost。共享锚点的属主也能提供该点时改从属主取。"""
    mesh = bc.mesh
    names = mesh.ownership.names
    grid = mesh.blocks[name].grid
    source = np.ravel_multi_index(tuple(x + grid.halo for x in xyz), grid.padded_shape)
    ranks = np.full(source.size, names.index(name), np.int32)
    anchor = tuple(x.clip(0, n - 1) for x, n in zip(xyz, grid.shape))
    owner, local = mesh_grid.resolve_owners(mesh, name, anchor)
    for rank in np.unique(owner):
        use = owner == rank
        donor = names[rank]
        g = mesh.blocks[donor].grid
        offsets = np.unravel_index(local[use], g.shape)
        points = tuple(
            i + a * b * (x[use] - p[use])
            for i, a, b, x, p in zip(offsets, bc.signs[name], bc.signs[donor], xyz, anchor)
        )
        ok = supports_ghost(bc, donor, points)
        rows = np.flatnonzero(use)[ok]
        if rows.size:
            source[rows] = np.ravel_multi_index(
                tuple(x[ok] + g.halo for x in points), g.padded_shape
            )
            ranks[rows] = rank
    priority = np.full(source.size, -1, np.int32)
    for axis, n in enumerate(grid.shape[::-1]):
        p = xyz[2 - axis]
        for side, outside in enumerate((p < 0, p >= n)):
            priority[outside] = 2 * axis + (side ^ int(bc.signs[name][2 - axis] < 0))
    return priority, ranks, source


def _ghost_chunk(bc, target, ids):
    # 与 SegmentedBoundary._ghost_routes 相同的字典序。每点只保留最佳候选，
    # 以深度优先遍历替代所有候选同时展开，路径数不会放大主机暂存。
    mesh = bc.mesh
    names = mesh.ownership.names
    priority, ranks, source = np.full((3, ids.size), -1, np.int32)
    visited = set()

    def choose(rows, score, rank, index):
        old, r, s = priority[rows], ranks[rows], source[rows]
        if np.any((old == 100) & (score == 100) & ((r != rank) | (s != index))):
            raise mesh_grid.TopologyError("Interior continuation paths disagree")
        update = (score > old) | ((score == old) & ((rank > r) | ((rank == r) & (index > s))))
        dest = rows[update]
        priority[dest], ranks[dest], source[dest] = (v[update] for v in (score, rank, index))

    # 把递归函数作为参数传递，避免闭包自引用将已结束的片保留至循环 GC。
    def visit(walk, name, xyz, rows, shift):
        g = mesh.blocks[name].grid
        inside = np.logical_and.reduce([(x >= 0) & (x < n) for x, n in zip(xyz, g.shape)])
        if inside.any():
            rank, local = mesh_grid.resolve_owners(mesh, name, tuple(x[inside] for x in xyz))
            padded = np.empty_like(local)
            for other in np.unique(rank):
                take = rank == other
                padded[take] = mesh_grid._padded_indices(
                    local[take], mesh.blocks[names[other]].grid
                )
            choose(rows[inside], np.full_like(local, 100), rank, padded)
        if inside.all():
            return
        terminal = ~inside & supports_ghost(bc, name, xyz)
        if terminal.any():
            here = tuple(x[terminal] for x in xyz)
            choose(rows[terminal], *_physical_source(bc, name, here))
        if len(visited) >= 2 * len(names) + 8:
            raise mesh_grid.TopologyError("Physical shell route cycle")
        for recv, donor, mapping in mesh.links[name]:
            take = crossing(xyz, inside, g, recv, edge=True)
            if not take.any():
                continue
            key = donor.block, mapping.compose(shift)
            if key not in visited:
                visited.add(key)
                walk(
                    walk,
                    donor.block,
                    mapping.apply(tuple(x[take] for x in xyz)),
                    rows[take],
                    key[1],
                )
                visited.remove(key)

    grid = mesh.blocks[target].grid
    point = tuple(x - grid.halo for x in np.unravel_index(ids, grid.padded_shape))
    visited.add((target, mesh_grid.IndexMap()))
    visit(visit, target, point, np.arange(ids.size), mesh_grid.IndexMap())
    if np.any(ranks < 0):
        raise mesh_grid.TopologyError(f"Incomplete physical shell coverage for {target!r}")
    return ranks, source, priority == 100


class _Boundary(bc_plan.SegmentedBoundary):
    def _ghost_routes(self):
        routes, interior = [], {}
        for name, ids in self.mesh.halo_plan.unresolved.items():
            ranks, source = np.empty((2, ids.size), np.int32)
            inside = np.empty(ids.size, bool)
            for i in range(0, ids.size, self.mesh.limit):
                at = slice(i, i + self.mesh.limit)
                ranks[at], source[at], inside[at] = _ghost_chunk(self, name, ids[at])
            interior[name] = _index(np.sort(ids[inside]))
            for rank in np.unique(ranks):
                owner = self.mesh.ownership.names[rank]
                take = ranks == rank
                if owner == name:
                    take &= source != ids
                if take.any():
                    rows = np.flatnonzero(take)
                    rows = rows[np.argsort(ids[rows])]
                    routes.append((owner, name, _index(source[rows]), _index(ids[rows])))
        return tuple(routes), MappingProxyType(interior)


def boundary(catalog, graph, config, *, route_points=1 << 14):
    if type(route_points) is not int or route_points <= 0:
        raise ValueError("Expected a positive physical routing tile size")
    mapping = config["boundary_mapping"]
    mesh = SimpleNamespace(**vars(graph), boundaries=catalog.boundaries, limit=route_points)
    return _Boundary(mesh, mapping)


def fields_at_time(bc, placement, time):
    """按单卡的面序、块序求 custom 外态。入口绑定和求值都留在本块设备上。"""
    fields = {}
    pending = defaultdict(list)
    for n, block in bc.items():
        if not block.providers:
            fields[n] = block.at_time(time)
            continue
        device = placement.device_for(n)
        with jax.default_device(device):
            fields[n] = block.at_time(time, face=0)
        for face in {block.face_rows[row] for _, _, row, _ in block.providers} - {0}:
            pending[face].append((n, block, device))
    for face in sorted(pending):
        for n, block, device in pending[face]:
            with jax.default_device(device):
                fields[n] = block.at_time(time, face=face, values=fields[n])
    return fields


def _edge_rows(bc, name, geo):
    # 交给 A 的 edge_plans 之前只保留跨两个或三个面的点。其他块仅供 custom
    # 锚点解析使用，不能让它们也参与本次镜像计划构造。
    g = geo.grid
    ids = bc.mesh.halo_plan.unresolved[name]
    edge = np.empty(4 * g.halo**2 * sum(g.shape) + 8 * g.halo**3, np.int32)
    count = 0
    for i in range(0, ids.size, bc.mesh.limit):
        part = ids[i : i + bc.mesh.limit]
        xyz = np.unravel_index(part, g.padded_shape)
        outside = sum((x < g.halo) | (x >= n + g.halo) for x, n in zip(xyz, g.shape))
        add = part[outside >= 2]
        edge[count : count + add.size] = add
        count += add.size
    if not count:
        return None
    local = copy(bc)
    local.mesh = copy(bc.mesh)
    if not bc.custom_roots[0].size:
        local.mesh.blocks = {name: bc.mesh.blocks[name]}
    unresolved = dict.fromkeys(local.mesh.blocks, edge[:0])
    unresolved[name] = edge[:count]
    local.mesh.halo_plan = SimpleNamespace(unresolved=unresolved)
    return bc_plan.edge_plans(local, {name: geo}).get(name)


class BoundaryBuilder:
    """边界面和镜像先随几何生成，涉及其它块的节点投影等待所有法向就绪。"""

    def __init__(self, bc, physics, placement, dtype):
        self.bc, self.physics, self.placement = bc, physics, placement
        self.dtype = np.dtype(dtype)
        self.conservative = bc_plan.conservative_open(
            tuple(r for rows in bc.regions.values() for r in rows)
        )
        self.blocks = {}
        self.sources = defaultdict(list)
        self.normals = {}
        for n, (_, _, _, _, sources) in bc.node_constraints.items():
            if any(src != n for _, src, _, _ in sources):
                self.normals[n] = [None] * len(sources)
                for i, (face, src, _, ids) in enumerate(sources):
                    self.sources[src].append((n, i, face, ids))

    def add(self, name, values):
        grid = self.bc.mesh.blocks[name].grid
        geo = mesh_grid.Geometry(
            grid,
            values["coordinates"][(slice(None), *grid.interior)],
            values["data"],
            (False,) * 3,
            (False,) * 3,
            "supplied_flux_curl",
        )
        for target, i, face, ids in self.sources[name]:
            self.normals[target][i] = geo.area_vectors[face // 2].reshape(3, -1)[:, ids].T.copy()
        nodes = None
        if name not in self.normals:
            local = SimpleNamespace(node_constraints={name: self.bc.node_constraints[name]})
            nodes = bc_plan.node_plans(local, {name: geo})[name]
        edges = _edge_rows(self.bc, name, geo)
        device = self.placement.device_for(name)
        with jax.default_device(device):
            block = boundary_ops.Physical(
                name, geo, self.bc, self.physics, self.conservative, nodes, edges
            )
        if nodes is None:
            # 跨块法向尚未齐备，立即释放 A 构造的空占位表，避免末块就绪后
            # 同卡同时驻留两份完整的节点投影。
            block.plan = block.plan._replace(nodes=())
        # A 中未显式指定 device 的数组在上面的上下文内生成，随后显式绑定同卡。
        block.plan = jax.device_put(block.plan, device)
        block.providers = [
            (
                fn,
                jax.device_put(xyz, device),
                row,
                jax.device_put(idx.astype(np.int32), device),
            )
            for fn, xyz, row, idx in block.providers
        ]
        block.sites = {
            label: (row, jax.device_put(idx.astype(np.int32), device), r)
            for label, (row, idx, r) in block.sites.items()
        }
        buffers = (
            block.plan,
            [(p[1], p[3]) for p in block.providers],
            [s[1] for s in block.sites.values()],
        )
        jax.block_until_ready(buffers)
        self.blocks[name] = block

    def _projection(self, name):
        local, wall, temperature, opened, sources = self.bc.node_constraints[name]
        normals = np.zeros((local.size, 6, 3))
        # 严格按 A 的源顺序覆盖同一根同一面的重复法向，不按块上传次序。
        for (face, src, index, _), v in zip(sources, self.normals.pop(name)):
            length = np.sqrt(np.sum(v * v, axis=1))
            if not np.all(np.isfinite(length) & (length > 0)):
                raise ValueError(
                    f"Invalid compatible boundary normal on {src}:{mesh_grid.FACES[face]}"
                )
            normals[index, face] = v / length[:, None]
        matrix = bc_plan.projector(normals)
        matrix[wall] = 0.0
        rows = boundary_ops.pad_rows(
            (local, matrix, temperature, opened),
            size=boundary_ops.surface_size(self.blocks[name].grid),
        )
        return self.placement.upload(
            name,
            tuple(
                a.astype(d, copy=False)
                for a, d in zip(rows, (np.int32, self.dtype, self.dtype, bool))
            ),
        )

    def finish(self):
        for name in tuple(self.normals):
            b = self.blocks[name]
            b.plan = b.plan._replace(nodes=self._projection(name))
        return self.blocks


@partial(jax.jit, donate_argnums=0)
def _open_fast(q, plans, values, gas):
    return tuple(
        boundary_ops.open_pass(
            v,
            None,
            b.faces,
            field,
            gas,
            b.conservative,
            None,
            None,
            b.periodic,
            b.nodes,
        )
        for v, b, field in zip(q, plans, values)
    )


@jax.jit
def _convert(q, gas, periodic):
    return tuple(boundary_ops.convert(v, gas, idx) for v, idx in zip(q, periodic))


@jax.jit
def _check_open(p, faces, fields, gas):
    return tuple(
        boundary_ops.check_open(v, f._replace(field=field), gas)
        for v, f, field in zip(p, faces, fields)
    )


@partial(jax.jit, donate_argnums=(0, 1))
def _opening(q, p, faces, values, gas, policies, first, count):
    return tuple(
        boundary_ops.open_pass(x, y, f, v, gas, con, first, count)
        for x, y, f, v, con in zip(q, p, faces, values, policies)
    )


@partial(jax.jit, donate_argnums=0)
def _project(q, nodes, gas):
    return tuple(boundary_ops.project(v, rows, gas) for v, rows in zip(q, nodes))


@partial(jax.jit, donate_argnums=1)
def _repack(q, p, gas):
    return tuple(boundary_ops.repack(x, y, gas) for x, y in zip(q, p))


@partial(jax.jit, donate_argnums=1, static_argnames=("repack",))
def _ghost(q, p, plans, gas, *, repack):
    if repack:
        p = _repack(q, p, gas)
    return tuple(
        boundary_ops.ghost_pass(x, y, b.faces, gas, b.conservative, b.edges)
        for x, y, b in zip(q, p, plans)
    )


@jax.jit
def _flags(values):
    return jnp.concatenate(tuple(jnp.atleast_1d(x) for x in values))


def select_fields(values, names):
    return tuple(values[n] for n in names)


def verify_errors(errors, groups, rank_of, by_face):
    # 每卡一个很小的标志向量，按面、原块次序报告全局首错。
    local = [[] for _ in groups]
    order = []
    for boundary, code in errors:
        r = rank_of[boundary.name]
        local[r].append(code)
        order.append((boundary, r, code.size))
    packed = []
    for values in local:
        packed.append(_flags(tuple(values)))
    host = jax.device_get(packed)
    pos = [0] * len(groups)
    rows = []
    for b, r, count in order:
        rows.append((b, host[r][pos[r] : pos[r] + count]))
        pos[r] += count
    if by_face:
        # 守恒开口一次算出六个标志。逐面发布时仍须先按面再按全局块序判错。
        opening, rows = rows[:by_face], rows[by_face:]
        for flags in zip(*(v for _, v in opening), strict=True):
            for (b, _), flag in zip(opening, flags):
                boundary_ops.verify(flag, b)
    for b, flags in rows:
        for flag in flags:
            boundary_ops.verify(flag, b)


@dataclass
class State:
    assembly: object
    configuration: object
    options: dict
    params: tuple
    exchange: object
    bc: dict
    q: dict
    p: dict
    time: float = 0.0
    stamp: float | None = None
    synthetic_inlet: object = None
    inflow_controller: object = None
    loaded_properties: object = None
    direct = False
    model = None

    @property
    def mesh(self):
        return self.assembly.catalog

    @property
    def dtype(self):
        return self.params[0].dt.dtype.type

    def bind_inlet_field(self, label, fields):
        names = dict.fromkeys(p.block for p in self.mesh.boundaries if p.label == label)
        selected = {n: fields[n] for n in names if n in fields}
        targets = {n: self.assembly.placement.device_for(n) for n in selected}
        return boundary_ops.bind_inlet_field(self, label, jax.device_put(selected, targets))

    def publish_geometry(self, q=None):
        a, x = self.assembly, self.exchange
        data = {n: g["data"] for n, g in a.geometry.items()}
        items = [(replace(x.halo, stage="geometry"), data)]
        if q is not None:
            items.append((x.publication, q))
        data, *state = transfer.apply_many(items, x.check, consume=True)
        for n, v in data.items():
            a.geometry[n]["data"] = v
        return state[0] if state else None

    def refresh(self, time, *, first=False, synchronized=False, fields=None, core_only=False):
        """消耗本次 q。首次随共享节点一起发布度量，后续调用只发布状态。"""
        a, x = self.assembly, self.exchange
        groups = a.placement.assignment.blocks_of
        check = x.check
        if first:
            q = self.publish_geometry(self.q)
        elif synchronized:
            # 已发布的 RHS 与相同的 RK 输入保证更新后的共享点一致。
            if check:
                x.publication.validate(self.q)
            q = dict(self.q)
        else:
            q = x.publication.apply(self.q, check, consume=True)
        self.p = {}
        p, errors = {}, []
        if fields is None:
            fields = fields_at_time(self.bc, a.placement, time)
        plans = {n: b.plan for n, b in self.bc.items()}
        if x.conservative and not check:
            checks = {}
            for names, param in zip(groups, self.params):
                rows = _open_fast(
                    select_fields(q, names),
                    select_fields(plans, names),
                    select_fields(fields, names),
                    param.gas,
                )
                for n, row in zip(names, rows):
                    q[n], p[n], checks[n] = row
            errors.extend((self.bc[n], checks[n]) for n in self.bc)
        else:
            for names, param in zip(groups, self.params):
                values = _convert(
                    select_fields(q, names),
                    param.gas,
                    tuple(plans[n].periodic for n in names),
                )
                p.update(zip(names, values))
            if check:
                x.halo.validate(p)
            if not x.conservative:
                for i, count, owner, replica in x.owners:
                    flags = {}
                    for names, param in zip(groups, self.params):
                        active = tuple(
                            n
                            for n in names
                            if x.merged
                            or any(
                                r.face_index == i and r.type not in bc_plan.SOLID_TYPES
                                for r in self.bc[n].regions
                            )
                        )
                        if not active:
                            continue
                        rows = _opening(
                            select_fields(q, active),
                            select_fields(p, active),
                            tuple(plans[n].faces for n in active),
                            select_fields(fields, active),
                            param.gas,
                            tuple(plans[n].conservative for n in active),
                            i,
                            count,
                        )
                        for n, row in zip(active, rows):
                            q[n], p[n], flags[n] = row
                    errors.extend((self.bc[n], flags[n]) for n in self.bc if n in flags)
                    if not flags and not owner:
                        continue
                    q = owner.apply(q, check, consume=True)
                    if i + count < 6:
                        q = replica.apply(q, check, consume=True)
                        self._repack(q, p, groups)
            else:
                # 守恒开口不改写 q，严格检查仍需检查每个物理面的供体。
                checks = {}
                for names, param in zip(groups, self.params):
                    values = _check_open(
                        select_fields(p, names),
                        tuple(plans[n].faces for n in names),
                        select_fields(fields, names),
                        param.gas,
                    )
                    checks.update(zip(names, values))
                errors.extend((self.bc[n], checks[n]) for n in self.bc)
            for names, param in zip(groups, self.params):
                q.update(
                    zip(
                        names,
                        _project(
                            select_fields(q, names),
                            tuple(plans[n].nodes for n in names),
                            param.gas,
                        ),
                    )
                )
        q = x.owners[-1][-1].apply(q, check, consume=True)
        if check:
            # 严格供体检查须位于重填和 ghost 之间，其他情况两者同一次派发。
            self._repack(q, p, groups)
            x.halo.validate(p)
        flags = {}
        for names, param in zip(groups, self.params):
            rows = _ghost(
                select_fields(q, names),
                select_fields(p, names),
                select_fields(plans, names),
                param.gas,
                repack=not check,
            )
            for n, row in zip(names, rows):
                p[n], flags[n] = row
        errors.extend((self.bc[n], flags[n]) for n in self.bc)
        # 纯主量 BDF2 首遍只用约束后的 q。仍核对镜像、棱角和严格模式的供体。
        if core_only:
            if check:
                for shell in x.shell[:-1]:
                    p = shell.apply(p, True, consume=True)
                x.shell[-1].validate(p)
        else:
            for shell in x.shell:
                p = shell.apply(p, check, consume=True)
        by_face = len(self.bc) if x.conservative and not x.merged else 0
        verify_errors(errors, groups, a.placement.assignment.rank_of, by_face)
        self.q, self.p = q, {} if core_only else p
        self.loaded_properties = None
        return self

    def _repack(self, q, p, groups):
        for names, param in zip(groups, self.params):
            p.update(
                zip(names, _repack(select_fields(q, names), select_fields(p, names), param.gas))
            )
