"""共享半面、属主、halo 与外部路由的依赖分析及设备交换。"""

from dataclasses import dataclass, field

import jax
import jax.numpy as jnp
import numpy as np
from jax import jit, lax

from . import backend as runtime_backend
from . import grid as mesh_grid

MERGE_HALO_EXTERIOR = {'enabled': True}


def _route_rows(routes):
    """路由归一为 (源块, 目的块, 源索引, 目的索引):兼容属性式路由
    (.owner/.target/.source/.destination)与 (src, dst, si, di) 四元组;
    索引统一为 int64 一维(已是的原样返回,不改写)。"""
    for r in routes:
        owner = getattr(r, 'owner', None)
        if owner is None:
            owner, target, si, di = r
        else:
            target, si, di = r.target, r.source, r.destination
        yield (
            owner,
            target,
            np.asarray(si, dtype=np.int64).ravel(),
            np.asarray(di, dtype=np.int64).ravel(),
        )


def _by_block(routes, role):
    grouped = {}
    for owner, target, si, di in _route_rows(routes):
        block, ids = (target, di) if role == 'dst' else (owner, si)
        if ids.size:
            grouped.setdefault(block, []).append(ids)
    return grouped


def _shared_nodes(a, b):
    """两份 {块: [索引…]} 的共享 (块, 索引) 节点数(各自去重后求交)。"""
    hit = 0
    for block, groups in a.items():
        if block in b:
            hit += np.intersect1d(
                np.unique(np.concatenate(groups)), np.unique(np.concatenate(b[block]))
            ).size
    return hit


def halo_exterior_merge_blocker(halo_routes, exterior_routes):
    """halo 路由与 exterior(物理 ghost)路由能否拼接为一个 CopyPlan:
    可拼接返回 None,否则返回不可拼接的原因(调用方保留两轮)。

    exterior 的 donor 既可为内部节点,也可为物理 ghost,
    后者可以同时是 halo 的写入位置(反例链 C[2401] → A[137] →
    D[225]:halo 把 C[2401] 写进 A[137],exterior 再以 A[137] 为 donor
    写 D[225])。拼接后 gather 读到的是交换前的 A[137];分布式
    CompositePlan 本地 scatter 先于 MPI gather,读到新值还是旧值还随
    分 rank 而变。所以除了目的集分离,还必须 src(exterior) ∩ dst(halo)
    = ∅。按 (块, 扁平索引) 在完整路由表上判定——全 rank 同表同判定,
    命中则 fail-closed 到保守的两轮。
    这是正确性门控,不是防御性措施:节点完全对齐的网格同样会命中——某块
    同一个面上既有物理补丁又有接口补丁(T 形搭接,端线共享节点)时,端线
    节点同时满足"在接口补丁内"与"物理 mask 为真"(反例,四块
    全在同一整数格上,命中 4 个节点;已固化为 test_m123_fix --case aligned,
    默认开关下自然命中)。用户网格不存在错位布局,但部分面接口属于对齐
    网格,故不能据"网格不错位"省略本判据。"""
    if not MERGE_HALO_EXTERIOR['enabled']:
        return 'halo+exterior merge disabled by switch'
    reads = _shared_nodes(_by_block(exterior_routes, 'src'), _by_block(halo_routes, 'dst'))
    if reads:
        return 'exterior donors sit on halo destinations (%d nodes)' % reads
    shared = _shared_nodes(_by_block(halo_routes, 'dst'), _by_block(exterior_routes, 'dst'))
    if shared:
        return 'halo and exterior share destinations (%d nodes)' % shared
    return None


def compose_direct_routes(publications, named_routes):
    """物理属主路由 × ownership 发布的两跳复合(单进程与
    分布式共用同一实现;输入须为完整路由表)。

    两跳:① named_routes(d → o, si, di) 把物理 donor 值写到属主 o;
    ② publications(o → c, so, do) 把属主值发布到副本。CopyPlan 全路由
    先 gather 后 scatter,两跳不可直接拼接(② 读到①写入前的属主旧值)。
    复合 = 把②中源被①覆盖的行改写为最终物理 donor:
        claimed[(o, di[k])] = (d, si[k])
        (o → c) 的目的 (c, do[m]) 最终源 = claimed.get((o, so[m]), (o, so[m]))
    属主自身保留①的原行;未被①覆盖的目的保留②的原行。

    返回 (routes, expected, problem):
      routes    复合后的 (src, dst, si, di) 列表;校验不过为 None
      expected  两跳推导的逐目的最终源 {(目的块, 索引): (源块, 源索引)}
      problem   None,或校验失败原因(调用方回退两跳)
    校验独立于复合过程:(1)以节点身份为初值回放两跳得到逐目的最终源;
    (2)直接读回复合表逐目的比对——每个目的恰好写一次、完整目的集一致、
    每个目的的最终源与回放一致。输入是完整表 → 全 rank 同判定;回退两跳
    即 round47 原有的两计划路径,只多一轮。"""
    named_routes = tuple(named_routes)  # 允许传生成器(下面还要迭代)
    if not named_routes:
        # 无物理属主路由(merged 因冲突/空表不可用)→ 无直达可言;否则会
        # 建出一个丢掉第一跳、只剩 ownership 发布的死计划
        return None, {}, 'no physical-owner routes to compose'
    # 复合表:第二跳中源被第一跳覆盖的行,改写源为最终物理 donor
    claimed, routes = {}, []
    for src, dst, si, di in _route_rows(named_routes):
        routes.append((src, dst, si, di))
        for s_, d_ in zip(si.tolist(), di.tolist()):
            claimed[(dst, d_)] = (src, s_)
    for src, dst, so, do in _route_rows(publications):
        # final[k] = 源节点 (src, so[k]) 在第一跳之后的身份;None = 未被覆盖
        final = [claimed.get((src, n)) for n in so.tolist()]
        hit = np.fromiter((f is not None for f in final), dtype=bool, count=so.size)
        if not hit.all():
            routes.append((src, dst, so[~hit].copy(), do[~hit].copy()))
        positions = np.nonzero(hit)[0]
        for donor in sorted({final[k][0] for k in positions}):
            sel = np.array([k for k in positions if final[k][0] == donor], dtype=np.int64)
            routes.append(
                (donor, dst, np.array([final[k][1] for k in sel], dtype=np.int64), do[sel])
            )

    # 独立校验之一:以节点身份为初值回放两跳(每跳全路由先 gather 后 scatter
    # 一次),得到每个目的的最终源。回放只读输入路由,不使用上面复合过程的
    # 任何中间量——若与复合行共享查表结果,查表错了会两边同错、校验失效。
    after_first = {}
    for src, dst, si, di in _route_rows(named_routes):
        for s_, d_ in zip(si.tolist(), di.tolist()):
            after_first[(dst, d_)] = (src, s_)
    expected = {}
    for src, dst, so, do in _route_rows(publications):
        for s_, d_ in zip(so.tolist(), do.tolist()):
            expected[(dst, d_)] = after_first.get((src, s_), (src, s_))
    for key, value in after_first.items():
        expected.setdefault(key, value)  # 仅被第一跳写、不参与发布的目的

    # 独立校验之二:直接读回复合表,逐目的比对
    actual = {}
    for src, dst, si, di in routes:
        for s_, d_ in zip(si.tolist(), di.tolist()):
            if (dst, d_) in actual:
                return None, expected, 'duplicate destination (%s, %d)' % (dst, d_)
            actual[(dst, d_)] = (src, s_)
    if set(actual) != set(expected):
        return (
            None,
            expected,
            'destination set differs from two hops (%d vs %d)' % (len(actual), len(expected)),
        )
    wrong = sum(1 for key, source in expected.items() if actual[key] != source)
    if wrong:
        return None, expected, '%d destinations read a different source' % wrong
    return routes, expected, None


def face_shape(grid, axis, variables=5):
    shape = [variables, *grid.shape]
    shape[3 - axis] += 1
    return tuple(shape)


def face_indices(grid, patch, offset):
    """共享节点面两侧的数值面索引：offset 0 = 节点面左半面，1 = 右半面。"""
    dim = 2 - mesh_grid._axis(patch.face)
    dims = [k for k in range(3) if k != dim]
    axes = [None] * 3
    node = grid.shape[dim] - 1 if patch.face.endswith('high') else 0
    axes[dim] = np.array([node + offset], dtype=np.int64)
    for k, d in enumerate(dims):
        axes[d] = np.arange(patch.start[k], patch.stop[k], dtype=np.int64)
    points = np.meshgrid(*axes, indexing='ij')
    shape = list(grid.shape)
    shape[dim] += 1
    return np.ravel_multi_index(tuple(points), tuple(shape)).ravel()


@dataclass(frozen=True, eq=False)
class FaceRoute:
    owner: str
    target: str
    source: np.ndarray
    destination: np.ndarray
    reflected: bool = False


def build_face_routes(mesh, axis, interior_publisher=False):
    """接口两侧同侧半面的 owner 发布路由（每侧独立并查集）。

    发布方默认（interior_publisher=False，冻结行为）：每个连通分量由并查集根（下标最小的面）所在的块发布。
    分裂路径两侧的面值逐位相同；FSP 路径两侧只差末位，但由哪一侧发布决定了留下谁的末位，不能动。
    interior_publisher=True（界面通量路径，HLLC 族）：改由内部面一侧发布——共享节点面的左半面（side 0）由
    接口左边的块发布，右半面（side 1）由接口右边的块发布，在这两个块里该面是自己面数组的内部面。界面通量
    路径只对内部面做守恒中心差分修正、最外面两个面保持原值，所以必须由内部面一侧发布。"""
    names = tuple(mesh.blocks)
    signs = mesh_grid.block_signs(mesh)
    rank = {n: i for i, n in enumerate(names)}
    sizes = [np.prod(face_shape(mesh.blocks[n].grid, axis)[1:]) for n in names]
    offsets = np.concatenate(([0], np.cumsum(sizes))).astype(np.int64)
    pairs, owner_is_left = [], []
    for rec in mesh.interfaces:
        if mesh_grid._axis(rec.owner.face) != axis:
            continue
        for side in (0, 1):
            a, b = rec.owner, rec.replica
            other = 1 - side if rec.index_map.signs[2 - axis] < 0 else side
            bi = face_indices(mesh.blocks[b.block].grid, b, other).reshape(
                b.stop[0] - b.start[0], b.stop[1] - b.start[1]
            )
            bi = rec.index_map.inverse().reorder_face(bi, b.face, a.face).ravel()
            pairs.append(
                (
                    face_indices(mesh.blocks[a.block].grid, a, side) + offsets[rank[a.block]],
                    bi + offsets[rank[b.block]],
                )
            )
            owner_is_left.append(a.face.endswith('high') == (side == 0))
    if not pairs:
        return ()
    keys = np.unique(np.concatenate([v for pair in pairs for v in pair]))
    sides = [(np.searchsorted(keys, a), np.searchsorted(keys, b)) for a, b in pairs]
    roots = mesh_grid._component_roots(
        keys.size, np.concatenate([l for l, _ in sides]), np.concatenate([r for _, r in sides])
    )
    if interior_publisher:
        publisher = np.empty(keys.size, dtype=np.int64)
        for (l, r), take_left in zip(sides, owner_is_left):  # 每一对接口各自指定发布方
            publisher[l] = publisher[r] = l if take_left else r
        roots = publisher[roots]  # 每个连通分量统一用它根节点那一条记录选出的发布方
    blocks = np.searchsorted(offsets[1:], keys, side='right')
    owner_blocks = np.searchsorted(offsets[1:], keys[roots], side='right')
    result = []
    for target in np.unique(blocks):
        for source in np.unique(owner_blocks[blocks == target]):
            use = (blocks == target) & (owner_blocks == source) & (keys != keys[roots])
            if use.any():
                result.append(
                    FaceRoute(
                        names[int(source)],
                        names[int(target)],
                        mesh_grid._freeze(keys[roots][use] - offsets[source]),
                        mesh_grid._freeze(keys[use] - offsets[target]),
                        signs[names[int(source)]][2 - axis] != signs[names[int(target)]][2 - axis],
                    )
                )
    return tuple(result)


def merge_owners(plans):
    """同目的同来源去重，冲突时由调度器逐面发布。"""
    claimed, merged = {}, []
    for face in plans:
        for src, dst, si, di in face:
            keep = []
            for k, (a, b) in enumerate(zip(si, di)):
                old = claimed.get((dst, b))
                if old is None:
                    claimed[dst, b] = (src, a)
                    keep.append(k)
                elif old != (src, a):
                    return None
            if keep:
                merged.append((src, dst, si[keep], di[keep]))
    return merged or None


def _orient(data, reflection):
    """接收块的法向与供体相反时，总通量取负，分裂通量还要交换正负支。"""
    if reflection == 'split':
        return -data.reshape(2, -1, data.shape[-1])[::-1].reshape(data.shape)
    return -data if reflection == 'total' else data


def _copy(source, target, si, di, check, reflection=None):

    src = source.reshape(-1, np.prod(source.shape[-3:]))
    dst = target.reshape(-1, np.prod(target.shape[-3:]))
    data = _orient(jnp.take(src, si, axis=1, mode='clip'), reflection)
    valid = None
    if check is not None:
        valid = ~check | jnp.all(jnp.isfinite(data) | (di == runtime_backend.extent(dst, 1)))
    return dst.at[:, di].set(data, mode='drop', wrap_negative_indices=False).reshape(
        target.shape
    ), valid


CHUNK = 4096
GROUP = 4


def transfer(a, b, forward, reverse):
    """一对块的两个方向均读交换前的场。自连接只传入一个场。"""

    if a.dtype in (np.float32, np.float64) and runtime_backend.use_mosaic():
        return _publish(a, b, forward, reverse)
    if b is None:
        return _copy(a, a, *forward, None)[0], None
    updated = _copy(a, b, *forward, None)[0]
    if reverse is None:
        return None, updated
    return _copy(b, a, *reverse, None)[0], updated


def _publish(a, b, forward, reverse):
    """仅用于供体与目的点互不相交的路由。原地写回接收端，避免分配全场副本。"""
    from .mosaic import PARAMS, WIDTH, lanes, mg, read, write

    channels = int(np.prod(a.shape[:-3]))
    left = a.reshape(channels, -1)
    if b is None or reverse is not None:
        left = jax.new_ref(left)
    right = left if b is None else jax.new_ref(b.reshape(channels, -1))
    split = (forward.shape[1] + WIDTH - 1) // WIDTH
    blocks = split + (0 if reverse is None else (reverse.shape[1] + WIDTH - 1) // WIDTH)

    @mg.kernel(grid=(blocks, channels), grid_names=('block', 'channel'), compiler_params=PARAMS)
    def publish_disjoint(donor, ab, ba):
        block, channel = lax.axis_index('block'), lax.axis_index('channel')

        def send(src, dst, table, tile):
            i = tile * WIDTH + lanes()
            k = jnp.minimum(i, table.shape[1] - 1)
            target = read(table.at[1], k)
            valid = (i < table.shape[1]) & (target < dst.shape[1])
            # 补齐位可能指向同时正在写入的点。只从本片第一个有效供体读取。
            source = jnp.where(valid, read(table.at[0], k), table[0, 0])
            write(dst.at[channel], target, read(src.at[channel], source), valid)

        if reverse is None:
            send(left if b is None else donor, right, ab, block)
        else:
            lax.cond(
                block < split,
                lambda: send(left, right, ab, block),
                lambda: send(right, left, ba, block - split),
            )

    publish_disjoint(left if b is not None and reverse is None else None, forward, reverse)
    if b is None:
        return jax.freeze(left).reshape(a.shape), None
    updated = jax.freeze(right).reshape(b.shape)
    return (None if reverse is None else jax.freeze(left).reshape(a.shape)), updated


def pack(source, indices, check, limit, reflection=None):

    src = source.reshape(-1, np.prod(source.shape[-3:]))
    data = _orient(jnp.take(src, indices[0], axis=1, mode='clip'), reflection)
    return data, None if check is None else check & jnp.all(
        jnp.isfinite(data) | (indices[1] == limit)
    )


def unpack(target, indices, data):
    dst = target.reshape(-1, np.prod(target.shape[-3:]))
    return (
        dst.at[:, indices[1]]
        .set(data, mode='drop', wrap_negative_indices=False)
        .reshape(target.shape)
    )


class CopyPlan:
    """同一轮按块对合并路由。所有源均来自进入本轮前的不可变快照。"""

    def __init__(self, routes, shapes, *, split=False):

        targets, sources = {}, {}
        pairs = {}
        routes = tuple(routes)
        self.reflections = {
            (r.owner, r.target): 'split' if split else 'total'
            for r in routes
            if getattr(r, 'reflected', False)
        }
        for src, dst, si, di in _route_rows(routes):
            if not si.size or si.size != di.size:
                raise ValueError('Route counts must match and be nonempty')
            for block, ids in ((src, si), (dst, di)):
                if ids.min() < 0 or ids.max() >= np.prod(shapes[block]):
                    raise ValueError('Invalid route indices')
            sources.setdefault(src, []).append(si)
            targets.setdefault(dst, []).append(di)
            pairs.setdefault((src, dst), []).append((si, di))
        for rows in targets.values():
            ids = np.concatenate(rows)
            if len(np.unique(ids)) != len(ids):
                raise ValueError('Multiple writes to one GPU destination')

        self.pairs = []
        # 各对之间只有供体集与目的集相交时才需先保留所有供体的快照。
        self.overlap = bool(_shared_nodes(targets, sources))
        self.groups = []
        self._valid = jax.device_put(np.bool_(True)) if pairs else True
        for (src, dst), rows in pairs.items():
            # 用接收块六面的面积和确定片容量。同形状只改变实际路由和片数，
            # 片内保持连续，避免逐个小片在主机和设备之间反复提交。
            z, y, x = shapes[dst]
            surface = 2 * (z * y + y * x + z * x)
            unit = CHUNK * GROUP
            width = ((surface + unit - 1) // unit) * unit
            size = sum(len(si) for si, _ in rows)
            count = (size + CHUNK - 1) // CHUNK
            groups = (size + width - 1) // width
            indices = np.empty((2, groups * width), np.int32)
            pos = 0
            for si, di in rows:
                indices[:, pos : pos + len(si)] = si, di
                pos += len(si)
            indices[0, pos:] = 0
            indices[1, pos:] = np.prod(shapes[dst])
            # 单块整步及隐式装配仍按原片宽组装。主机视图不额外常驻设备。
            pieces = indices[:, : count * CHUNK].reshape(2, count, CHUNK).swapaxes(0, 1)
            self.pairs.append((src, dst, pieces))
            tables = indices.reshape(2, groups, width).swapaxes(0, 1)
            for table in jax.device_put(tuple(tables)):
                self.groups.append((src, dst, table))

        # 固定容量分片。配对只改变发射次数，实际索引及无效尾部均为动态数据。
        self.transfers = []
        waiting = {}
        for src, dst, table in self.groups:
            reverse = waiting.get((dst, src))
            if src != dst and reverse:
                self.transfers.append((src, dst, table, reverse.pop()))
            else:
                waiting.setdefault((src, dst), []).append(table)
        for (src, dst), tables in waiting.items():
            self.transfers.extend((src, dst, table, None) for table in tables)

    def __bool__(self):
        return bool(self.groups)

    def self_indices(self):
        """单个物理块的自连接。整步内按原片宽组织索引，共用同一份源场。"""

        if not self.pairs:
            return jnp.empty((0, 2, CHUNK), jnp.int32)
        return jnp.asarray(self.pairs[0][2])

    def apply(self, fields, check=False, *, consume=False):
        result = dict(fields)
        if not self.transfers:
            return result
        if check or self.overlap or self.reflections:
            # 含依赖的环先收完再写。检查失败时，调用者的接收场保持有效。
            ok = self._valid if check else None
            pending = []
            for src, dst, table in self.groups:
                data, ok = pack(
                    fields[src],
                    table,
                    ok,
                    np.int32(np.prod(fields[dst].shape[-3:])),
                    self.reflections.get((src, dst)),
                )
                pending.append((dst, table, data))
            if check and not bool(ok):
                raise InvalidStateError('GPU route donor is not finite; receivers unchanged')
            for dst, table, data in pending:
                fn = unpack_owned if consume or result[dst] is not fields[dst] else unpack
                result[dst] = fn(result[dst], table, data)
            return result

        for src, dst, table, reverse in self.transfers:
            if src == dst:
                fn = transfer_left if consume or result[src] is not fields[src] else transfer
                result[src], _ = fn(result[src], None, table, None)
            else:
                own_a = reverse is not None and (consume or result[src] is not fields[src])
                own_b = consume or result[dst] is not fields[dst]
                fn = transfers[own_a, own_b]
                a, result[dst] = fn(result[src], result[dst], table, reverse)
                if reverse is not None:
                    result[src] = a
        return result


class InvalidStateError(RuntimeError):
    pass


pack = jit(pack, static_argnames=('reflection',))


unpack_owned = jit(unpack, donate_argnums=(0,))


unpack = jit(unpack)


transfer_left = jit(transfer, donate_argnums=(0,))


transfers = {
    (False, False): jit(transfer),
    (True, False): transfer_left,
    (False, True): jit(transfer, donate_argnums=(1,)),
    (True, True): jit(transfer, donate_argnums=(0, 1)),
}


transfer = transfers[False, False]


def exchange(self, plan, fields, consume=False):
    """按求解器的供体策略提交一组字段。仅在调用方交出缓冲区时复用源场。"""
    return plan.apply(fields, self.donor_checks, consume=consume)


# 隐式推进在追踪阶段使用可展平的路由表。
@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class Route:
    source: str | int = field(metadata={'static': True})
    target: str | int = field(metadata={'static': True})
    indices: object
    reflection: str | None = field(default=None, metadata={'static': True})


def routes(plan):
    return tuple(
        Route(src, dst, jnp.stack(pieces), plan.reflections.get((src, dst)))
        for src, dst, pieces in plan.pairs
    )


def copy(plan, values, checks=False):
    out = dict(values)
    ok = jnp.bool_(True)
    for row in plan:

        def one(carry, pair):
            target, status = carry
            updated, valid = _copy(
                values[row.source], target, *pair, jnp.asarray(checks), row.reflection
            )
            return (updated, status & valid), None

        (out[row.target], ok), _ = lax.scan(one, (out[row.target], ok), row.indices)
    return out, ok


def exchange_candidate(self, plan, fields, consume=False):
    # 追踪隐式候选时由 XLA 分配工作区，供体错误汇入当前迭代。
    result, ok = copy(plan, fields, self.check)
    self.report(jnp.where(ok, jnp.int32(0), jnp.int32(256)), None)
    return result
