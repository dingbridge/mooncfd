"""多设备交换。合并同一轮的字段，构造块间路由并按设备对传输。"""

from collections import defaultdict
from dataclasses import dataclass, replace
from functools import partial
from math import prod

import jax
import jax.numpy as jnp
import numpy as np

from . import backend as runtime_backend
from . import bc_plan
from . import config as settings_api
from . import exchange as exchanges
from . import grid as mesh_grid
from .distributed_grid import _pack, group_routes


# 一次依赖轮的设备交换。先在源卡取快照，再按有向对、精度复制，最后在目的卡展开。
@partial(jax.jit, static_argnums=1)
def _gather(groups, check):
    packets = []
    valid = None
    for group in groups:
        rows = []
        for field, source in group:
            flat = field.reshape(-1, prod(field.shape[-3:]))
            rows.append(jnp.take(flat, source, axis=1, mode="clip").ravel())
        data = rows[0] if len(rows) == 1 else jnp.concatenate(rows)
        packets.append(data)
    if check:
        valid = jnp.stack([jnp.all(jnp.isfinite(p)) for p in packets]).all()
    return tuple(packets), valid


@jax.jit
def finite_packet(sources):
    # 要求检查中间供体，但接收值会在首次读取前被覆盖时只在源卡做归约。
    return jnp.stack(
        [
            jnp.isfinite(
                jnp.take(v.reshape(-1, prod(v.shape[-3:])), ids, axis=1, mode="clip")
            ).all()
            for v, ids in sources
        ]
    ).all()


def _scatter(fields, packets, indices, layout):
    result = []
    for field, tables, group in zip(fields, indices, layout):
        flat = field.reshape(-1, prod(field.shape[-3:]))
        for (di, slots), (packet, pieces, reflection) in zip(tables, group):
            # pieces 是包内连续的同类字段段。一组可包含多个不同形状的源块。
            chunks = [
                packets[packet][start:stop].reshape(flat.shape[0], -1) for start, stop in pieces
            ]
            rows = chunks[0] if len(chunks) == 1 else jnp.concatenate(chunks, axis=1)
            data = jnp.take(rows, slots, axis=1, mode="clip")
            if isinstance(reflection, tuple):
                # 几何方向来自静态拓扑。相同取向直接展开，其余由标量构造，
                # 不为每个有向接口捕获一份主机数组。
                if reflection != (1, 1, 1):
                    signs = tuple(s for s in reflection for _ in range(3)) + (1, 1)
                    data = data * jnp.stack([jnp.asarray(s, data.dtype) for s in signs])[:, None]
            else:
                data = exchanges._orient(data, reflection)
            flat = flat.at[:, di].set(data, mode="drop", wrap_negative_indices=False)
        result.append(flat.reshape(field.shape))
    return tuple(result)


_scatter_owned = jax.jit(_scatter, static_argnums=3, donate_argnums=0)


_scatter_copy = jax.jit(_scatter, static_argnums=3)


def verify_packet(flags):
    if flags and not all(map(bool, jax.device_get(tuple(flags)))):
        raise exchanges.InvalidStateError("GPU route donor is not finite; receivers unchanged")


@dataclass(frozen=True)
class Plan:
    placement: object
    stage: str
    batches: tuple
    axis: int | None = None
    split: bool = False

    def __bool__(self):
        return bool(self.batches)

    def validate(self, fields):
        by_rank = defaultdict(list)
        for b in self.batches:
            by_rank[b.sender].extend((fields[g.block], g.source) for g in b.gathers)
        flags = []
        for values in by_rank.values():
            flags.append(finite_packet(tuple(values)))
        verify_packet(flags)

    def apply(self, fields, check=False, *, consume=False):
        return apply_many(((self, fields),), check, consume=consume)[0]

    def reflection(self, row):
        if self.stage == "geometry":
            return row.signs_xyz
        if self.axis is not None and row.signs_xyz[self.axis] < 0:
            return "split" if self.split else "total"
        return None


@jax.jit
def _combine(a, b):
    return jnp.concatenate((a.view(jnp.uint8), b.ravel().view(jnp.uint8)))


@partial(jax.jit, static_argnums=(1, 2, 3, 4))
def _separate(packet, width, dtype, shape, other_dtype):
    return packet[:width].view(dtype), packet[width:].view(other_dtype).reshape(shape)


def apply_many(items, check=False, *, consume=False, extra=None, devices=None):
    """合并同一依赖轮所有就绪字段，包括不同轴、分量数和不同块形状。"""
    if devices is None:
        devices = items[0][0].placement.devices
    pools = defaultdict(dict)
    destinations = defaultdict(lambda: defaultdict(list))
    result = []
    for index, (plan, fields) in enumerate(items):
        result.append(dict(fields))
        if not plan:
            continue
        for b in plan.batches:
            first = fields[b.gathers[0].block]
            channels = prod(first.shape[:-3])
            key = b.sender, b.receiver, first.dtype
            group = pools[b.sender].setdefault(key, [[], 0])
            pieces = []
            for g in b.gathers:
                field = fields[g.block]
                group[0].append((field, g.source))
                stop = group[1] + channels * g.source.size
                pieces.append((group[1], stop))
                group[1] = stop
            for row in b.scatters:
                destinations[b.receiver][index, row.target].append(
                    (
                        key,
                        tuple(pieces),
                        plan.reflection(row),
                        row.destination,
                        row.slots,
                    )
                )
    # 一个源设备一次提交全部出包。严格检查必须在任何目标捐赠之前全部通过。
    packed, flags = {}, []
    for groups in pools.values():
        packets, valid = _gather(tuple(tuple(g[0]) for g in groups.values()), check)
        if check:
            flags.append(valid)
        packed.update(zip(groups, packets))
    verify_packet(flags)
    # 已按设备对约简的附加量与本轮同向包按字节拼接，不转换各自的精度。
    # extra 的键是有向设备对，返回时原位换成目标卡的数组。
    combined = {}
    if extra:
        remaining = dict(extra)
        for key, v in packed.items():
            other = remaining.pop(key[:2], None)
            if other is not None:
                combined[key] = v.size * v.dtype.itemsize
                packed[key] = _combine(v, other)
        packed.update(remaining)
    remote = tuple(key for key in packed if key[0] != key[1])
    if remote:
        put = runtime_backend.packet_transfer.get() or jax.device_put
        copied = put(
            tuple(packed[k] for k in remote), tuple(devices[k[1]] for k in remote)
        )
        packed.update(zip(remote, copied))
    if extra:
        for key, width in combined.items():
            other = extra[key[:2]]
            packed[key], extra[key[:2]] = _separate(
                packed[key], width, key[2], other.shape, other.dtype
            )
        for key in remaining:
            extra[key] = packed[key]
    scatter = _scatter_owned if consume else _scatter_copy
    for groups in destinations.values():
        fields, indices, layout, keys = [], [], [], {}
        for (index, name), rows in groups.items():
            fields.append(result[index][name])
            indices.append(tuple((di, slots) for _, _, _, di, slots in rows))
            layout.append(
                tuple(
                    (keys.setdefault(key, len(keys)), spans, sign)
                    for key, spans, sign, _, _ in rows
                )
            )
        updated = scatter(
            tuple(fields),
            tuple(packed[k] for k in keys),
            tuple(indices),
            tuple(layout),
        )
        for (index, name), value in zip(groups, updated):
            result[index][name] = value
    return tuple(result)


def halo_routes(graph, bc):
    # 外侧供体若落在 halo 的写入位置，改用前一跳的源。halo 目的已按块内地址排序。
    incoming = defaultdict(list)
    for r in graph.halo_plan.routes:
        incoming[r.target].append(r)
        yield r.owner, r.target, r.source, r.destination
    for src, dst, si, di in bc.routes:
        left = np.ones(si.size, bool)
        for r in incoming[src]:
            k = np.searchsorted(r.destination, si).clip(max=r.destination.size - 1)
            use = r.destination[k] == si
            if use.any():
                yield r.owner, dst, r.source[k[use]], di[use]
                left[use] = False
        if left.any():
            yield src, dst, si[left], di[left]


# 按写入位置裁剪发布路由。只在装配期间持有主机索引，执行期使用各卡上的动态参数。
def build_plan(graph, placement, name, shapes, routes, axis=None, split=False):
    targets = defaultdict(list)
    rows = []
    for a, b, si, di in exchanges._route_rows(routes):
        if not si.size or si.size != di.size:
            raise ValueError(f"{name}: route counts must match and be nonempty")
        for block, ids in ((a, si), (b, di)):
            if ids.min() < 0 or ids.max() >= prod(shapes[block]):
                raise ValueError(f"{name}: invalid index on {block}")
        targets[b].append(di)
        rows.append(mesh_grid.NodePublication(a, b, si, di))
    for n, arrays in targets.items():
        ids = np.concatenate(arrays)
        if np.unique(ids).size != ids.size:
            raise ValueError(f"{name}: conflicting writes on {n}")
    groups = tuple(group_routes(graph, placement.assignment, name, rows))
    return Plan(placement, name, groups, axis, split)


def _faces(graph, placement, interface, split):
    for axis in range(3):
        shapes = {n: exchanges.face_shape(b.grid, axis)[1:] for n, b in graph.blocks.items()}
        routes = exchanges.build_face_routes(graph, axis, interior_publisher=interface)
        yield build_plan(graph, placement, f"face-{axis}", shapes, routes, axis, split)


def _upload(plan, upload):
    return replace(plan, batches=tuple(_pack(b, upload) for b in plan.batches))


def joined_indices(values):
    return {name: np.unique(np.concatenate(parts)) for name, parts in values.items() if parts}


def contains(values, block, ids):
    keys = values.get(block)
    if keys is None or not keys.size:
        return np.zeros(ids.size, bool)
    return keys[np.minimum(np.searchsorted(keys, ids), keys.size - 1)] == ids


def _projection(bc):
    # 只有固壁、对称与滑移投影可能改变 q。纯开口的投影矩阵是单位阵。
    changed = {}
    for n, (ids, wall, _, _, normals) in bc.node_constraints.items():
        use = wall.copy()
        for _, _, at, _ in normals:
            use[at] = True
        changed[n] = np.sort(ids[use])
    return changed


def _open_writes(bc, first, count):
    result = defaultdict(list)
    for n, regions in bc.regions.items():
        for r in regions:
            if first <= r.face_index < first + count and r.type not in bc_plan.SOLID_TYPES:
                ids = mesh_grid._face_indices(bc.mesh.blocks[n].grid, r.face, r.start, r.stop)
                mask = bc.open_keep.get((n, r.face))
                if mask is not None:
                    ids = ids[mask[tuple(slice(a, b) for a, b in zip(r.start, r.stop))].ravel()]
                result[n].append(ids)
    return joined_indices(result)


def _publish_nodes(rows, changed):
    # 每轮起点副本已同步。只有根或副本被动过的位置需要再次覆盖。
    for r in rows:
        use = contains(changed, r.owner, r.source) | contains(changed, r.target, r.destination)
        if use.any():
            yield r.owner, r.target, r.source[use], r.destination[use]


def direct_routes(publications, owners, projected):
    """把根的入边与出边复合。会被投影改写的根必须等投影后再发。"""
    claims = defaultdict(list)
    for src, dst, si, di in owners:
        order = np.argsort(di)
        claims[dst].append((src, di[order], si[order]))
    direct, after = list(owners), []
    for root, target, src, dst in publications:
        later = contains(projected, root, src)
        if later.any():
            after.append((root, target, src[later], dst[later]))
        left = ~later
        for donor, ids, source in claims[root]:
            pos = np.searchsorted(ids, src).clip(max=ids.size - 1)
            match = left & (ids[pos] == src)
            left[match] = False
            if donor == target:
                match &= source[pos] != dst
            if match.any():
                direct.append((donor, target, source[pos[match]], dst[match]))
        if left.any():
            direct.append((root, target, src[left], dst[left]))
    return direct, after


def _physical_round(graph, bc, first, count, owners, last, ranks):
    dirty = _open_writes(bc, first, count)
    touched = defaultdict(list, {n: [ids] for n, ids in dirty.items()})
    effective = []
    for src, dst, si, di in owners:
        use = contains(dirty, src, si) | contains(dirty, dst, di)
        if use.any():
            effective.append((src, dst, si[use], di[use]))
            touched[dst].append(di[use])
    projected = _projection(bc) if last else {}
    if last:
        # 最后一遍之后只有根节点参与联合投影。发布推迟到投影后，避免发送会被覆盖的副本。
        for name, ids in projected.items():
            touched[name].append(ids)
    publications = list(_publish_nodes(graph.ownership.publications, joined_indices(touched)))
    direct, after = direct_routes(publications, effective, projected)
    if not last:
        return direct, after
    # 给投影根送值的方向先发。相同方向的独立项捎上，避免再发小包。
    early = {(ranks[a], ranks[b]) for a, b, _, di in direct if contains(projected, b, di).any()}
    before = []
    for row in direct:
        target = before if (ranks[row[0]], ranks[row[1]]) in early else after
        target.append(row)
    return before, after


def _shell_rounds(halo, exterior, ranks):
    """冲突仍按 halo→exterior 执行。无依赖的方向只提交一个合并包。"""
    if not exterior:
        return ()
    reason = exchanges.halo_exterior_merge_blocker(halo, exterior)
    if not reason:
        return (("shell", (*halo, *exterior)),)
    if not exchanges.MERGE_HALO_EXTERIOR["enabled"]:
        return (("halo", halo), ("exterior", exterior))
    reads = joined_indices(exchanges._by_block(exterior, "src"))
    writes = joined_indices(exchanges._by_block(halo, "dst"))
    early = {
        (ranks[r.owner], ranks[r.target])
        for r in halo
        if contains(reads, r.target, r.destination).any()
    }
    first, second = [], []
    for r in halo:
        (first if (ranks[r.owner], ranks[r.target]) in early else second).append(r)
    # 先行的 exterior 不得读 halo，也不能改变另一条 exterior 随后读取的源。
    for src, dst, si, di in exterior:
        if contains(writes, dst, di).any():
            return (("halo", halo), ("exterior", exterior))
        if (
            (ranks[src], ranks[dst]) in early
            and not contains(writes, src, si).any()
            and not contains(reads, dst, di).any()
        ):
            first.append((src, dst, si, di))
        else:
            second.append((src, dst, si, di))
    return (("shell-first", first), ("shell-final", second))


@dataclass(frozen=True)
class Exchange:
    publication: Plan
    halo: Plan
    faces: tuple
    owners: tuple
    shell: tuple
    merged: bool
    conservative: bool
    check: bool

    def publish_faces(self, fields, *, consume=False):
        """三向通量同时就绪时，一个有向对只传一次。"""
        if len(fields) != len(self.faces):
            raise ValueError("Expected one face field per axis")
        return apply_many(tuple(zip(self.faces, fields)), self.check, consume=consume)


class Layout:
    """装配期额外索引。沿用 B1b 已有的 shared 与 halo 包，避免重复上传。"""

    def __init__(self, graph, bc, placement, opt, conservative):
        self.core = {n: b.grid.shape for n, b in graph.blocks.items()}
        self.padded = {n: b.grid.padded_shape for n, b in graph.blocks.items()}
        self.conservative = conservative
        self.check = opt["donor_checks"]
        self.placement = placement
        self.plans = {}
        interface = opt["flux"] in settings_api.INTERFACE_FLUXES
        for p in _faces(
            graph,
            placement,
            interface,
            not interface and opt["flux"] != "REFERENCE_LF",
        ):
            self.plans[p.stage] = p
        merged = exchanges.merge_owners(bc.physical_owners) if opt["publish_merge"] else None
        self.merged = merged is not None
        rounds = [merged] if self.merged else bc.physical_owners
        self.rounds = []
        if conservative:
            pubs = _publish_nodes(graph.ownership.publications, _projection(bc))
            self.plans["project"] = build_plan(graph, placement, "project", self.core, pubs)
        else:
            for i, owners in enumerate(rounds):
                count = 6 if self.merged else 1
                last = i + 1 == len(rounds)
                first, second = _physical_round(
                    graph, bc, i, count, owners, last, placement.assignment.rank_of
                )
                a, b = f"owner-{i}", "project" if last else f"replica-{i}"
                self.plans[a] = build_plan(graph, placement, a, self.core, first)
                self.plans[b] = build_plan(graph, placement, b, self.core, second)
                self.rounds.append((i, count, a, b))
        halo = graph.halo_plan.routes
        shells = _shell_rounds(halo, bc.routes, placement.assignment.rank_of)
        self.shell = tuple(name for name, _ in shells) or ("halo",)
        for name, routes in shells:
            if name != "halo":
                self.plans[name] = build_plan(graph, placement, name, self.padded, routes)

    def finish(self, upload, packets, extension=None):
        plans = {k: _upload(p, upload) for k, p in self.plans.items()}
        for name in ("shared", "halo"):
            plans[name] = Plan(
                self.placement,
                name,
                tuple(b for b in packets if b.kind == name),
            )
        if extension is not None:
            extension.bind(upload, plans)
        rounds = tuple((i, count, plans[a], plans[b]) for i, count, a, b in self.rounds)
        if self.conservative:
            rounds = ((0, 6, None, plans["project"]),)
        return Exchange(
            plans["shared"],
            plans["halo"],
            tuple(plans[f"face-{i}"] for i in range(3)),
            rounds,
            tuple(plans[k] for k in self.shell),
            self.merged,
            self.conservative,
            self.check,
        )
