"""多设备网格装配。由网格目录确定分区与接口，再逐块构造度量并上传。"""

import hashlib
import json
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from math import prod
from numbers import Integral
from pathlib import Path
from types import MappingProxyType

import numpy as np

from . import config as settings_api
from . import exchange as exchanges
from . import grid as mesh_grid
from .distributed_io import read_region
from .io_flow import digest as file_digest

# 只用网格目录分配逻辑 rank，保留原块顺序供分片存档使用。
def _weighted(weights, neighbors, ranks):
    loads = [0.0] * ranks
    members = [set() for _ in range(ranks)]
    remaining = set(weights)
    rank_of = {}
    while remaining:
        rank = min(range(ranks), key=lambda r: (loads[r], r))
        mine = members[rank]
        name = min(remaining, key=lambda n: (-len(neighbors[n] & mine), -weights[n], n))
        remaining.remove(name)
        rank_of[name] = rank
        mine.add(name)
        loads[rank] += weights[name]
    return rank_of


@dataclass(frozen=True)
class BlockAssignment:
    block_names: tuple
    rank_of: Mapping
    blocks_of: tuple

    @property
    def size(self):
        return len(self.blocks_of)

    def local_blocks(self, rank):
        if not 0 <= rank < self.size:
            raise ValueError(f'Invalid logical rank: {rank}')
        return self.blocks_of[rank]


def assign_blocks(blocks, ranks, *, boundaries=(), connections=(), mapping=None, method='weighted'):
    """blocks 依次给出 (块名, 核心 zyx 形状)，每个物理补丁给一个块名。

    connections 只需两端块名。重复接口算一个邻居，多个物理补丁分别计重。
    分配的挑选次序与文件的块次序独立，后者也决定每个 rank 的局部次序。
    """
    if type(ranks) is not int or ranks < 1:
        raise ValueError('Device count must be a positive integer')
    if method not in ('weighted', 'round_robin'):
        raise ValueError(f'Unknown assignment method: {method!r}')
    points = {}
    for name, shape in blocks:
        if not isinstance(name, str) or not name or name in points:
            raise ValueError(f'Invalid or duplicate block name: {name!r}')
        if len(shape) != 3 or any(
            isinstance(n, bool) or not isinstance(n, Integral) or n < 1 for n in shape
        ):
            raise ValueError(f'Invalid core shape for block {name!r}: {shape!r}')
        points[name] = prod(map(int, shape))
    if ranks > len(points):
        raise ValueError(f'Need <= {len(points)} devices, got {ranks}')

    patches = dict.fromkeys(points, 0)
    for name in boundaries:
        if name not in points:
            raise ValueError(f'Unknown boundary block: {name!r}')
        patches[name] += 1
    neighbors = {name: set() for name in points}
    for a, b in connections:
        if a not in points or b not in points:
            raise ValueError(f'Unknown connection block in {(a, b)!r}')
        neighbors[a].add(b)
        neighbors[b].add(a)

    if mapping is not None:
        if not isinstance(mapping, Mapping) or mapping.keys() != points.keys():
            raise ValueError('Block mapping must contain exactly the mesh block names')
        rank_of = dict(mapping)
        for name, rank in rank_of.items():
            if type(rank) is not int or not 0 <= rank < ranks:
                raise ValueError(f'Block mapping for {name!r} has invalid rank: {rank!r}')
    elif method == 'weighted' and len(points) > ranks:
        # 沿用参考版的浮点权重和加法次序，整数化权重会改变部分平局结果。
        weights = {n: size * (1 + 0.05 * patches[n]) for n, size in points.items()}
        rank_of = _weighted(weights, neighbors, ranks)
    else:
        rank_of = {name: i % ranks for i, name in enumerate(points)}

    local = [[] for _ in range(ranks)]
    for name in points:
        local[rank_of[name]].append(name)
    for rank, names in enumerate(local):
        if not names:
            raise ValueError(f'Rank {rank} has no blocks assigned')
    return BlockAssignment(tuple(points), MappingProxyType(rank_of), tuple(map(tuple, local)))


def assign_native(mesh, ranks, *, mapping=None, method='weighted'):
    """仅解析 native 清单。坐标、摘要和接口几何由后续装配验收。"""

    path = Path(mesh)
    if path.is_dir():
        path = path / 'mesh.json'
    with path.open(encoding='utf-8-sig') as stream:
        data = json.load(stream)
    if data['format'] not in (mesh_grid.FORMAT, mesh_grid.CURVED_FORMAT):
        raise ValueError('Not a supported independent-block input format')
    return assign_blocks(
        ((b['name'], b['shape_zyx']) for b in data['blocks']),
        ranks,
        boundaries=(p['block'] for p in data['boundaries']),
        connections=((c['left']['block'], c['right']['block']) for c in data['connections']),
        mapping=mapping,
        method=method,
    )


# 显式选择本进程的设备，装配时一次只上传当前块的数据。
class DevicePlacement:
    """在 backend.configure 后绑定。indices 是可见设备顺序中的下标。

    生产缺省必须是 GPU。CPU 仅供调用者显式选择的虚拟设备验证使用。
    """

    def __init__(self, assignment, *, backend="gpu", indices=None):
        import jax

        if backend not in ("gpu", "cpu"):
            raise ValueError(f"Unsupported device backend: {backend!r}")
        local = jax.local_devices(backend=backend)
        order = tuple(range(assignment.size) if indices is None else indices)
        if len(order) != assignment.size or any(type(i) is not int or i < 0 for i in order):
            raise ValueError(f"Expected {assignment.size} nonnegative device indices")
        if len(set(order)) != len(order):
            raise ValueError(f"Duplicate device indices: {order}")
        self.assignment = assignment
        self.devices = tuple(local[i] for i in order)

    def device_for(self, block):
        return self.devices[self.assignment.rank_of[block]]

    def upload(self, block, values):
        """同步上传一个块或条带。返回后即可复用主机暂存区，错误不回退。"""
        import jax

        device = self.device_for(block)
        if device.platform == "cpu":
            # CPU PJRT 可能直接引用对齐的 NumPy 内存，即使 may_alias=False。
            # 将可复用的输入与虚拟设备隔离。GPU 不需要这份主机副本。
            import numpy as np

            values = jax.tree.map(
                lambda v: v.copy(order="C") if isinstance(v, np.ndarray) else v,
                values,
            )
        placed = jax.device_put(values, device, may_alias=False)
        return jax.block_until_ready(placed)


# 无坐标的公共网格目录。prepare 校验输入清单，read 只生成指定块。
@dataclass(frozen=True)
class CatalogBlock:
    name: str
    grid: mesh_grid.Grid
    spacing: tuple
    curved: bool
    path: Path
    # native 只需文件名，CGNS 记录各分量的数据集和 rind。
    region: tuple = ()
    datasets: tuple = ()
    rind: tuple = ()


@dataclass
class Catalog:
    kind: str
    blocks: dict
    connections: tuple
    boundaries: tuple
    coordinate_check: str
    wall_patches: tuple = ()
    coordinate_policy: str = "supplied"
    _hashes: dict = field(default_factory=dict, repr=False)

    def __post_init__(self):
        if not self.blocks or len({b.grid.halo for b in self.blocks.values()}) != 1:
            raise mesh_grid.TopologyError("Nonempty blocks with equal halo widths required")
        if self.coordinate_check not in ("strict", "periodic"):
            raise ValueError(f"Unknown coordinate check {self.coordinate_check!r}")

    def prepare(self):
        """校验输入清单声明的坐标摘要。CGNS auto 对所有 zone 选择同一策略。"""
        for path, expected in self._hashes.items():
            if expected is not None and file_digest(path) != expected:
                raise mesh_grid.TopologyError(f"Coordinate artifact hash mismatch: {path}")
        if self.kind == "cgns" and self.coordinate_policy == "auto":
            affine = all(mesh_grid._is_affine(_zone(b)) for b in self.blocks.values())
            self.coordinate_policy = "affine" if affine else "polynomial3"

    def read(self, name):
        """返回一块含 halo 的原始坐标。CGNS 的接口延拓由全局路由确定。"""
        b = self.blocks[name]
        if self.kind == "native":
            regions = {(3, *b.grid.padded_shape): (None,) * 4}
            if not b.curved:
                regions[(3, *b.grid.shape)] = (None,) * 4
            xyz = read_region(b.path, "coordinates", regions)
            if xyz.shape[1:] == b.grid.shape:
                xyz = mesh_grid._affine_continuation(xyz, b.grid)
        else:
            xyz = _zone(b)
            if self.coordinate_policy == "affine":
                xyz = mesh_grid._affine_continuation(xyz, b.grid)
            elif self.coordinate_policy == "polynomial3":
                xyz = mesh_grid.polynomial_extension(xyz, b.grid)
        return xyz

    def take(self, name, indices):
        """读取当前目标用到的供体包围盒。indices 是该供体块的 padded 地址。"""
        b = self.blocks[name]
        g = b.grid
        h = g.halo
        points = np.unravel_index(indices, g.padded_shape)
        box = tuple(slice(int(p.min()), int(p.max()) + 1) for p in points)
        core = tuple(slice(s.start - h, s.stop - h) for s in box)
        if self.kind == "native":
            regions = {(3, *g.padded_shape): (None, *box)}
            if not b.curved:
                regions[(3, *g.shape)] = (None, *core)
            xyz = read_region(b.path, "coordinates", regions)
        elif self.coordinate_policy == "rind":
            xyz = _zone(b, box)
        elif all(s.start >= 0 and s.stop <= n for s, n in zip(core, g.shape)):
            xyz = _zone(b, core)
            if self.coordinate_policy == "polynomial3":
                xyz = xyz.astype(float, copy=False)
        elif self.coordinate_policy == "affine":
            # 基向量必须从原块原点取；核心仍使用文件值，外推采用原逻辑坐标。
            sample = _zone(b, (slice(0, 2),) * 3)
            origin = sample[:, 0, 0, 0]
            basis = (
                sample[:, 0, 0, 1] - origin,
                sample[:, 0, 1, 0] - origin,
                sample[:, 1, 0, 0] - origin,
            )
            z, y, x = (p - h for p in points)
            result = (
                origin[:, None]
                + basis[0][:, None] * x
                + basis[1][:, None] * y
                + basis[2][:, None] * z
            )
            inside = (x >= 0) & (x < g.nx) & (y >= 0) & (y < g.ny) & (z >= 0) & (z < g.nz)
            if inside.any():
                part = tuple(slice(max(s.start, 0), min(s.stop, n)) for s, n in zip(core, g.shape))
                result[:, inside] = _select(
                    _zone(b, part), tuple(p[inside] for p in (z, y, x)), part
                )
            return result
        else:
            # 真实端点外推要触及同一端的八个样本。内部切口产生的外推值从不选用。
            fit = []
            for s, n in zip(core, g.shape):
                start = max(0, min(s.start, n - 8))
                fit.append(slice(start, min(n, max(s.stop, start + 8))))
            local = mesh_grid.Grid(*(s.stop - s.start for s in reversed(fit)), halo=h)
            xyz = mesh_grid.polynomial_extension(_zone(b, fit), local)
            box = fit
        return _select(xyz, points, box)


def _translate(base, region):
    return tuple(slice(a.start + s.start, a.start + s.stop) for a, s in zip(base, region))


def _select(values, points, region):
    return values[(slice(None), *(p - s.start for p, s in zip(points, region)))]


def _manifest(path):
    path = Path(path)
    if path.is_dir():
        path = path / "mesh.json"
    return path.resolve(strict=True)


def _json(path):
    with path.open(encoding="utf-8-sig") as stream:
        return json.load(stream)


def native_catalog(mesh, *, coordinate_check="strict"):
    path = _manifest(mesh)
    data = _json(path)
    if data["format"] not in (mesh_grid.FORMAT, mesh_grid.CURVED_FORMAT):
        raise mesh_grid.TopologyError("Not a supported independent-block input format")
    curved = data["format"] == mesh_grid.CURVED_FORMAT
    blocks, hashes = {}, {}
    for r in data["blocks"]:
        name = r["name"]
        if name in blocks:
            raise mesh_grid.TopologyError(f"Duplicate block: {name!r}")
        g = mesh_grid.Grid(*r["shape_zyx"][::-1], halo=r["halo"])
        artifact = path.parent / r["coordinates"]
        blocks[name] = CatalogBlock(name, g, tuple(r["spacing_xyz"]), curved, artifact)
        if (
            not isinstance(r["sha256"], str)
            or hashes.setdefault(artifact, r["sha256"]) != r["sha256"]
        ):
            raise mesh_grid.TopologyError(f"Invalid or conflicting coordinate hashes: {artifact}")

    def patch(p):
        return mesh_grid.FacePatch(
            p["block"],
            p["face"],
            tuple(p["start"]),
            tuple(p["stop"]),
            p.get("label", ""),
        )

    links = tuple(
        mesh_grid.Connection(
            patch(c["left"]),
            patch(c["right"]),
            tuple(c["tangential_permutation"]),
            tuple(c["tangential_signs"]),
        )
        for c in data["connections"]
    )
    return Catalog(
        "native",
        blocks,
        links,
        tuple(map(patch, data["boundaries"])),
        coordinate_check,
        _hashes=hashes,
    )


def _zone(b, box=None):
    """有 rind 时只读取所需 halo，禁用每个分量各自的 HDF5 块缓存。"""
    import h5py

    with h5py.File(b.path, "r", rdcc_nbytes=0) as tree:
        arrays = [tree[key] for key in b.datasets]
        dtype = np.result_type(*(a.dtype for a in arrays))
        region = b.region if box is None else _translate(b.region, box)
        shape = tuple(s.stop - s.start for s in region)
        xyz = np.empty((3, *shape), dtype)
        for dest, src in zip(xyz, arrays):
            src.read_direct(dest, source_sel=region)
    return xyz


def _zone_metadata(zone, path, halo, spacing_by_zone):
    name = zone.name.rsplit("/", 1)[-1]
    spacing = (1.0,) * 3 if spacing_by_zone is None else tuple(spacing_by_zone[name])
    size = mesh_grid._data(zone, shape=(3, 3), integer_data=True)
    if not np.array_equal(size[1], size[0] - 1) or np.any(size[2] != 0):
        raise mesh_grid.TopologyError("Invalid structured ZoneSize")
    grid = mesh_grid.Grid(*size[0], halo=halo)
    coords = mesh_grid._one(zone, "GridCoordinates_t")
    node = mesh_grid._one(coords, "Rind_t", optional=True)
    rind = (
        (0,) * 6
        if node is None
        else tuple(map(int, mesh_grid._data(node, shape=(6,), integer_data=True)))
    )
    if any(rind) and min(rind) < halo:
        raise mesh_grid.TopologyError("Supplied rind does not cover the requested halo")
    lo, hi = rind[::2][::-1], rind[1::2][::-1]
    shape = tuple(n + a + b for n, a, b in zip(grid.shape, lo, hi))
    h = halo if any(rind) else 0
    region = tuple(slice(a - h, a + n + h) for n, a in zip(grid.shape, lo))
    names = {a.name.rsplit("/", 1)[-1] for a in mesh_grid._nodes(coords, "DataArray_t")}
    if names != {"CoordinateX", "CoordinateY", "CoordinateZ"}:
        raise NotImplementedError("Explicit Cartesian CoordinateX/Y/Z required")
    paths = []
    for axis in "XYZ":
        data = mesh_grid._named(coords, "Coordinate" + axis, "DataArray_t")[" data"]
        if data.shape != shape or data.dtype.kind not in "fiu" or data.dtype.itemsize > 8:
            raise mesh_grid.TopologyError(f"Invalid coordinate shape or dtype: {data.name}")
        paths.append(data.name)
    return CatalogBlock(name, grid, spacing, True, path, region, tuple(paths), rind)


def cgns_catalog(
    path,
    *,
    halo=4,
    coordinate_policy="auto",
    spacing_by_zone=None,
    boundary_labels=None,
    coordinate_check="strict",
):
    """CGNS/HDF5 目录只访问结构和小型元数据，Transform 与 BC 沿用 A 的检查。"""
    import h5py

    if coordinate_policy not in ("auto", "rind", "affine", "polynomial3"):
        raise ValueError(f"Unknown CGNS coordinate policy: {coordinate_policy!r}")
    path = Path(path).resolve(strict=True)
    labels = set(boundary_labels or {})
    blocks, links, patches, walls = {}, [], [], []
    with h5py.File(path, "r", rdcc_nbytes=0) as tree:
        base = mesh_grid._one(tree, "CGNSBase_t")
        base_name = base.name.rsplit("/", 1)[-1]
        if not np.array_equal(mesh_grid._data(base, shape=(2,), integer_data=True), [3, 3]):
            raise NotImplementedError("Only CellDimension=PhysicalDimension=3 is supported")
        zones = mesh_grid._nodes(base, "Zone_t")
        for zone in zones:
            b = _zone_metadata(zone, path, halo, spacing_by_zone)
            blocks[b.name] = b
        if any(any(b.rind) for b in blocks.values()):
            if coordinate_policy == "polynomial3":
                raise ValueError("Choose rind policy for a file with coordinate rind")
            coordinate_policy = "rind"
        if coordinate_policy == "rind" and any(not any(b.rind) for b in blocks.values()):
            raise mesh_grid.TopologyError("Supplied rind does not cover the requested halo")
        for zone in zones:
            name = zone.name.rsplit("/", 1)[-1]
            connectivity = mesh_grid._one(zone, "ZoneGridConnectivity_t")
            for node in mesh_grid._nodes(connectivity, "GridConnectivity1to1_t"):
                links.append(mesh_grid._connection(tree, base_name, node, blocks))
            for node in mesh_grid._nodes(mesh_grid._one(zone, "ZoneBC_t"), "BC_t"):
                label = mesh_grid._text(mesh_grid._data(mesh_grid._one(node, "FamilyName_t")))
                if label not in labels:
                    raise mesh_grid.TopologyError(
                        f"No explicit boundary label mapping for family {label!r}"
                    )
                if (
                    mesh_grid._text(mesh_grid._data(mesh_grid._one(node, "GridLocation_t")))
                    != "Vertex"
                ):
                    raise NotImplementedError("Only vertex BC PointRange is supported")
                bounds = mesh_grid._data(
                    mesh_grid._named(node, "PointRange", "IndexRange_t"),
                    shape=(2, 3),
                    integer_data=True,
                )
                patch = mesh_grid.FacePatch(
                    name, *mesh_grid._face_from_range(blocks[name].grid, bounds), label
                )
                patches.append(patch)
                if mesh_grid._boundary_type(tree, base_name, node).startswith("BCWall"):
                    walls.append(patch)
    if {p.label for p in patches} != labels:
        raise mesh_grid.TopologyError("Unused/unknown boundary mapping keys")
    return Catalog(
        "cgns",
        blocks,
        tuple(links),
        tuple(patches),
        coordinate_check,
        tuple(walls),
        coordinate_policy,
    )


def catalog_from_config(config, mesh):
    """从多块配置和网格路径读取目录，跳过串行装配和默认设备选择。"""

    if config.get("format") != settings_api.MULTIBLOCK_FORMAT:
        raise ValueError("Use an independent multiblock configuration")
    for key, spec in config["boundary_mapping"].items():
        if set(spec) - {"type", "parameters"}:
            raise ValueError(f"Unknown boundary_mapping keys for {key!r}")
    options = config.get("cgns") or {}
    check = options.get("coordinate_check", "strict")
    if Path(mesh).is_dir() or Path(mesh).suffix.lower() == ".json":
        return native_catalog(mesh, coordinate_check=check)
    return cgns_catalog(
        mesh,
        halo=options.get("halo", 4),
        coordinate_policy=options.get("coordinate_policy", "auto"),
        boundary_labels=config["boundary_mapping"],
        coordinate_check=check,
    )


# 按补丁建共享根，分片遍历外壳，生成每个有向设备对的直接收发索引。
@dataclass(frozen=True)
class Graph:
    blocks: dict
    interfaces: tuple
    links: dict
    ownership: mesh_grid.Ownership
    halo_plan: mesh_grid.HaloPlan
    signs: object


def interfaces(catalog):
    blocks = catalog.blocks
    records = []
    for patch in (
        *catalog.boundaries,
        *(p for c in catalog.connections for p in (c.left, c.right)),
    ):
        shape = blocks[patch.block].grid.shape
        tangent = [n for d, n in enumerate(shape) if d != 2 - mesh_grid._axis(patch.face)]
        if (
            len(patch.start) != 2
            or len(patch.stop) != 2
            or any(not 0 <= lo < hi <= n for lo, hi, n in zip(patch.start, patch.stop, tangent))
        ):
            raise mesh_grid.TopologyError(f"Invalid patch extents: {patch}")
    for c in catalog.connections:
        if (
            sorted(c.tangential_permutation) != [0, 1]
            or len(c.tangential_signs) != 2
            or any(s not in (-1, 1) for s in c.tangential_signs)
        ):
            raise mesh_grid.TopologyError("Invalid interface orientation")
        a, b = c.left, c.right
        m = mesh_grid.from_connection(c, blocks[a.block].grid, blocks[b.block].grid)
        if (a.key, a.start, a.stop) < (b.key, b.start, b.stop):
            records.append(mesh_grid.Interface(a, b, m))
        else:
            records.append(mesh_grid.Interface(b, a, m.inverse()))
    return tuple(
        sorted(
            records,
            key=lambda r: (r.owner.key, r.replica.key, r.owner.start, r.owner.stop),
        )
    )


def patch_size(p):
    return prod(b - a for a, b in zip(p.start, p.stop))


def face_pair(blocks, a, b, mapping):
    ai = mesh_grid._face_indices(blocks[a.block].grid, a.face, a.start, a.stop)
    bi = mesh_grid._face_indices(blocks[b.block].grid, b.face, b.start, b.stop).reshape(
        *(hi - lo for lo, hi in zip(b.start, b.stop))
    )
    return ai, mapping.inverse().reorder_face(bi, b.face, a.face).ravel()


def _ownership(blocks, records):
    # 全局键只出现在接口。按块名及核心 C 序选最小键，不能按设备或清单顺序。
    names = tuple(sorted(blocks))
    offsets = np.cumsum([0, *(prod(blocks[n].grid.shape) for n in names)], dtype=np.int64)
    base = dict(zip(names, offsets))
    edges = np.empty((2, sum(patch_size(r.owner) for r in records)), np.int64)
    start = 0
    for rec in records:
        a, b = rec.owner, rec.replica
        ai, bi = face_pair(blocks, a, b, rec.index_map)
        end = start + ai.size
        edges[0, start:end] = ai + base[a.block]
        edges[1, start:end] = bi + base[b.block]
        start = end
    keys = np.unique(edges)
    for row in edges:
        row[:] = np.searchsorted(keys, row)
    roots = mesh_grid._component_roots(keys.size, *edges)
    del edges
    nodes, owners, sources, publications = {}, {}, {}, []
    for rank, name in enumerate(names):
        lo, hi = np.searchsorted(keys, offsets[rank : rank + 2])
        parent = keys[roots[lo:hi]]
        owner = np.searchsorted(offsets[1:], parent, side="right")
        local = keys[lo:hi] - base[name]
        source = parent - offsets[owner]
        nodes[name], owners[name], sources[name] = (_index(x) for x in (local, owner, source))
        for other in np.unique(owner):
            use = (owner == other) & (parent != keys[lo:hi])
            if use.any():
                publications.append(
                    mesh_grid.NodePublication(
                        names[other], name, _index(source[use]), _index(local[use])
                    )
                )
    return mesh_grid.Ownership(
        names,
        nodes,
        owners,
        sources,
        tuple(publications),
        sum(p.source.size for p in publications),
    )


def _index(values):
    # 单块地址和包内槽位用 int32，跨块全局键用 int64。
    return mesh_grid._freeze(values.astype(np.int32, copy=False))


def shell(grid, limit):
    """网格外壳的六个不交矩形，连同棱和角。每次只展开 limit 行。"""
    h = grid.halo
    for axis in range(3):
        for high in (False, True):
            starts = [0 if k < axis else -h for k in range(3)]
            widths = [n if k < axis else n + 2 * h for k, n in enumerate(grid.shape)]
            starts[axis] = grid.shape[axis] if high else -h
            widths[axis] = h
            count = prod(widths)
            for i in range(0, count, limit):
                index = np.unravel_index(np.arange(i, min(i + limit, count)), tuple(widths))
                point = tuple(p + s for p, s in zip(index, starts))
                yield (
                    point,
                    np.ravel_multi_index(tuple(p + h for p in point), grid.padded_shape),
                )


def adjacency(blocks, records):
    # A 保留双向重复接口以计算身份，相同的有向映射只遍历一次。
    links = {n: {} for n in blocks}
    for rec in records:
        a, b, m = rec.owner, rec.replica, rec.index_map
        for p, q, transform in ((a, b, m), (b, a, m.inverse())):
            links[p.block][p.face, p.start, p.stop, q.block, transform] = (
                p,
                q,
                transform,
            )
    return {n: tuple(rows.values()) for n, rows in links.items()}


def crossing(point, inside, grid, patch, *, edge=False):
    dim = 2 - mesh_grid._axis(patch.face)
    high = patch.face.endswith("high")
    use = ~inside & ((point[dim] >= grid.shape[dim] - edge) if high else (point[dim] < edge))
    for d, lo, hi in zip((d for d in range(3) if d != dim), patch.start, patch.stop):
        if lo:
            use &= point[d] >= lo
        if hi != grid.shape[d]:
            use &= point[d] < hi
    return use


def _halo_chunk(graph, target, points):
    # 流式归并每条路径，用同一目的的最终属主判冲突，避免持有候选笛卡尔积。
    rank = np.full(points[0].size, -1, np.int32)
    source = np.empty_like(rank)

    def walk(visit, name, xyz, rows, depth):
        grid = graph.blocks[name].grid
        inside = np.logical_and.reduce([(p >= 0) & (p < n) for p, n in zip(xyz, grid.shape)])
        if inside.any():
            dst = rows[inside]
            owner, index = mesh_grid.resolve_owners(graph, name, tuple(p[inside] for p in xyz))
            if np.any((rank[dst] >= 0) & ((rank[dst] != owner) | (source[dst] != index))):
                raise mesh_grid.TopologyError("Halo paths disagree on final owner")
            rank[dst], source[dst] = owner, index
        if inside.all():
            return
        if depth >= 2 * len(graph.blocks) + 6:
            raise mesh_grid.TopologyError("Halo route cycle/depth bound reached")
        for recv, donor, m in graph.links[name]:
            use = crossing(xyz, inside, grid, recv)
            if use.any():
                visit(
                    visit,
                    donor.block,
                    m.apply(tuple(p[use] for p in xyz)),
                    rows[use],
                    depth + 1,
                )

    walk(walk, target, points, np.arange(rank.size), 0)
    return rank, source


def _halo(graph, limit):
    routes, unresolved, total = [], {}, 0
    for n, b in graph.blocks.items():
        g = b.grid
        size = prod(g.padded_shape) - prod(g.shape)
        dest, owners, source = np.empty((3, size), np.int32)
        start = 0
        for point, ids in shell(g, limit):
            span = slice(start, start + ids.size)
            dest[span] = ids
            owners[span], source[span] = _halo_chunk(graph, n, point)
            start += ids.size
        missing = dest[owners < 0]
        if missing.size != size:
            missing.sort()
        unresolved[n] = _index(missing)
        for i in np.unique(owners[owners >= 0]):
            src = graph.ownership.names[i]
            rows = np.flatnonzero(owners == i)
            rows = rows[np.argsort(dest[rows])]
            padded = mesh_grid._padded_indices(source[rows], graph.blocks[src].grid)
            routes.append(mesh_grid.HaloRoute(src, n, _index(padded), _index(dest[rows])))
            total += rows.size
    return mesh_grid.HaloPlan(tuple(routes), unresolved, total)


def build_graph(catalog, records, limit):
    blocks = catalog.blocks
    for name, b in blocks.items():
        g = b.grid
        if min(g.shape) < 1 or g.halo < 4:
            raise mesh_grid.TopologyError(f"Invalid extents or halo for block {name!r}: {g}")
        if prod(g.padded_shape) > np.iinfo(np.int32).max:
            raise OverflowError(f"Local padded index exceeds int32 on block {name!r}")
    graph = Graph(
        blocks,
        records,
        adjacency(blocks, records),
        _ownership(blocks, records),
        None,
        None,
    )
    signs = mesh_grid.block_signs(graph)
    return Graph(blocks, records, graph.links, graph.ownership, _halo(graph, limit), signs)


@dataclass(frozen=True)
class Gather:
    block: str
    source: object


@dataclass(frozen=True)
class Scatter:
    owner: str
    target: str
    destination: object
    slots: object
    signs_xyz: tuple


@dataclass(frozen=True)
class Batch:
    """一次依赖轮次内的单个有向设备对，slots 是整个包的列号。"""

    kind: str
    sender: int
    receiver: int
    gathers: tuple
    scatters: tuple


def batches(graph, assignment):
    # 共享发布使用核心索引，halo 使用 padded 索引，各有独立消费者和依赖轮次。
    for kind, routes in (
        ("shared", graph.ownership.publications),
        ("halo", graph.halo_plan.routes),
    ):
        yield from group_routes(graph, assignment, kind, routes)


def group_routes(graph, assignment, kind, routes):
    """同轮每一有向设备对一个包，按块、源地址去重。"""
    if routes:
        groups = defaultdict(lambda: defaultdict(list))
        for row in routes:
            pair = assignment.rank_of[row.owner], assignment.rank_of[row.target]
            groups[pair][row.owner].append(row)
        for (src, dst), by_owner in groups.items():
            gathers, scatters, offset = [], [], 0
            for name, rows in by_owner.items():
                # 一对多及周期绕回的重复源只发一份。反射在目的端展开，不拆包。
                unique = _index(np.unique(np.concatenate([r.source for r in rows])))
                gathers.append(Gather(name, unique))
                for row in rows:
                    signs = tuple(
                        a * b
                        for a, b in zip(graph.signs[name][::-1], graph.signs[row.target][::-1])
                    )
                    slots = np.searchsorted(unique, row.source) + offset
                    if slots.max() > np.iinfo(np.int32).max:
                        raise OverflowError(f"Packet index exceeds int32: {kind} {src}->{dst}")
                    scatters.append(
                        Scatter(
                            name,
                            row.target,
                            _index(row.destination),
                            _index(slots),
                            signs,
                        )
                    )
                offset += unique.size
            yield Batch(kind, src, dst, tuple(gathers), tuple(scatters))


def _pack(batch, placement):
    send = tuple(g.source for g in batch.gathers)
    recv = tuple((r.destination, r.slots) for r in batch.scatters)
    a = batch.gathers[0].block
    b = batch.scatters[0].target
    if batch.sender == batch.receiver:
        send, recv = placement.upload(a, (send, recv))
    else:
        send = placement.upload(a, send)
        recv = placement.upload(b, recv)
    return replace(
        batch,
        gathers=tuple(replace(g, source=s) for g, s in zip(batch.gathers, send)),
        scatters=tuple(
            replace(r, destination=d, slots=k) for r, (d, k) in zip(batch.scatters, recv)
        ),
    )


# 从供体块取当前目标所需的坐标带，按串行网格的平移、真实点和跳数规则补 CGNS 外壳。
def coordinate_sha(xyz):
    digest = hashlib.sha256()
    data = memoryview(xyz).cast("B")
    for i in range(0, len(data), 1 << 20):
        digest.update(data[i : i + (1 << 20)])
    return digest.hexdigest()


def identity(catalog, records, digests):
    # 与 Topology.identity 同一序列化，不能按 rank 重排或去掉重复接口。
    data = {
        "format": "v3-translation-topology-v1",
        "blocks": [
            {
                "name": n,
                "shape": b.grid.shape,
                "halo": b.grid.halo,
                "curved": b.curved,
                "sha": digests[n],
            }
            for n, b in catalog.blocks.items()
        ],
        "interfaces": [
            {
                "left": (r.owner.key, r.owner.start, r.owner.stop),
                "right": (r.replica.key, r.replica.start, r.replica.stop),
                "permutation": r.index_map.permutation,
                "signs": r.index_map.signs,
                "offset": r.index_map.offset,
            }
            for r in records
        ],
        "boundaries": [(p.block, p.face, p.start, p.stop, p.label) for p in catalog.boundaries],
    }
    return hashlib.sha256(
        json.dumps(data, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def _read(catalog, name):
    xyz = catalog.read(name)
    if xyz.shape != (3, *catalog.blocks[name].grid.padded_shape) or not xyz.flags.c_contiguous:
        raise mesh_grid.TopologyError(f"Invalid padded coordinate shape for {name!r}")
    if not np.isfinite(xyz).all():
        raise mesh_grid.TopologyError(f"Nonfinite coordinates for {name!r}")
    return xyz


def _face(blocks, patch, xyz):
    grid = blocks[patch.block].grid
    indices = mesh_grid._face_indices(grid, patch.face, patch.start, patch.stop)
    return xyz.reshape(3, -1)[:, mesh_grid._padded_indices(indices, grid)].T


def _relative(a, b, m, faces):
    right = faces[b].T.reshape(3, *(hi - lo for lo, hi in zip(b.start, b.stop)))
    return faces[a] - m.inverse().reorder_face(right, b.face, a.face).reshape(3, -1).T


def _scan(catalog):
    scales, faces = {}, {}
    for n in catalog.blocks:
        xyz = _read(catalog, n)
        scales[n] = mesh_grid.coordinate_check_scales(xyz)
        for c in catalog.connections:
            for p in (c.left, c.right):
                if p.block == n:
                    faces[p] = _face(catalog.blocks, p, xyz)
        del xyz
    return scales, faces


def _continuations(catalog, scales, faces):
    links = defaultdict(list)
    for c in catalog.connections:
        a, b = c.left, c.right
        m = mesh_grid.from_connection(c, catalog.blocks[a.block].grid, catalog.blocks[b.block].grid)
        diff = _relative(a, b, m, faces)
        delta = diff.mean(axis=0)
        tol = mesh_grid.COORD_ATOL * scales[a.block]
        if np.all(np.abs(delta) <= tol):
            delta = np.zeros(3)
        elif not np.all(np.abs(diff - delta).max(axis=0) <= tol):
            raise mesh_grid.TopologyError(f"Interface offset is not constant on {a.key}<-{b.key}")
        links[a.block].append((a, b, m, delta))
        links[b.block].append((b, a, m.inverse(), -delta))
    # 双向 CGNS 常把同一映射声明两遍。只折叠平移也完全相同的路径，
    # 并保留最早声明（即 A 栈中最后弹出者），同键排序的胜者不变。
    for n, entries in links.items():
        unique = {}
        for item in entries:
            a, b, m, delta = item
            unique.setdefault((a.face, a.start, a.stop, b.block, m, tuple(delta)), item)
        links[n] = tuple(unique.values())
    return links


def _validate_faces(catalog, graph, scales, faces):
    for rec in graph.interfaces:
        a, b = rec.owner, rec.replica
        delta = _relative(a, b, rec.index_map, faces)
        scale = scales[a.block]
        if catalog.coordinate_check == "periodic":
            if not np.allclose(delta, delta[0], rtol=0.0, atol=1e-6 * float(scale.max())):
                raise mesh_grid.TopologyError(
                    f"Periodic interface offset is not constant on {a.key}"
                )
        elif not np.all(np.abs(delta) <= mesh_grid.COORD_ATOL * scale):
            raise mesh_grid.TopologyError(f"Interface coordinates disagree on {a.key}")


def _physical_faces(catalog, name, point):
    # 直接在矩形上判定，避免持有所有块的六张稠密掩码。
    shape = catalog.blocks[name].grid.shape
    ok = np.ones(point[0].size, bool)
    for d, (p, n) in enumerate(zip(point, shape)):
        for side, exterior in enumerate((p < 0, p >= n)):
            if not exterior.any():
                continue
            covered = ~exterior
            face = mesh_grid.FACES[2 * (2 - d) + side]
            for patch in catalog.boundaries:
                if patch.key != (name, face):
                    continue
                hit = exterior.copy()
                for k, a, b in zip((k for k in range(3) if k != d), patch.start, patch.stop):
                    if a:
                        hit &= point[k] >= a
                    if b != shape[k]:
                        hit &= point[k] < b
                covered |= hit
            ok &= covered
    return ok


def _paths(
    catalog,
    links,
    name,
    xyz,
    dest,
    indices=None,
    visited=frozenset(),
    shift=(0.0, 0.0, 0.0),
):
    if indices is None:
        indices = mesh_grid.IndexMap()
    grid = catalog.blocks[name].grid
    inside = np.logical_and.reduce([(p >= 0) & (p < n) for p, n in zip(xyz, grid.shape)])
    for use, priority in ((inside, 100), (~inside & _physical_faces(catalog, name, xyz), 0)):
        if use.any():
            here = tuple(p[use] + grid.halo for p in xyz)
            if any(np.any(p < 0) or np.any(p >= n) for p, n in zip(here, grid.padded_shape)):
                raise mesh_grid.TopologyError("Coordinate halo route exceeds donor rind")
            source = np.ravel_multi_index(here, grid.padded_shape)
            yield name, source, dest[use], priority, len(visited), np.asarray(shift)
    if inside.all():
        return
    if len(visited) > 2 * len(catalog.blocks) + 8:
        raise mesh_grid.TopologyError("Coordinate halo route cycle")
    # 复现 A 栈的弹出次序，排序同键时最后一个候选是胜者。
    for recv, donor, m, offset in reversed(links[name]):
        use = crossing(xyz, inside, grid, recv, edge=True)
        if use.any():
            new = m.compose(indices)
            key = donor.block, new
            if key not in visited:
                yield from _paths(
                    catalog,
                    links,
                    donor.block,
                    m.apply(tuple(p[use] for p in xyz)),
                    dest[use],
                    new,
                    visited | {key},
                    shift + offset,
                )


def _donors(catalog, graph, target, links, limit):
    # 每次处理一个外壳片，同一坐标沿多条路径被引用时只读取一次。
    requests = defaultdict(list)
    if links is not None:
        for point, ids in shell(graph.blocks[target].grid, limit):
            batch = defaultdict(list)
            for n, source, *_ in _paths(catalog, links, target, point, ids):
                if n != target:
                    batch[n].append(source)
            for n, parts in batch.items():
                requests[n].append(np.unique(np.concatenate(parts)).astype(np.int32))
    if catalog.coordinate_check != "periodic":
        for p in graph.ownership.publications:
            if p.target == target and p.owner != target:
                requests[p.owner].append(
                    mesh_grid._padded_indices(p.source, graph.blocks[p.owner].grid).astype(np.int32)
                )
        for r in graph.halo_plan.routes:
            if r.target == target and r.owner != target:
                requests[r.owner].append(r.source)
    bands = {}
    for n in tuple(requests):
        indices = np.unique(np.concatenate(requests.pop(n)))
        bands[n] = indices, catalog.take(n, indices)
    return bands


def _complete(catalog, links, name, scale, limit, lookup, xyz):
    grid = catalog.blocks[name].grid
    # 自周期时 donor 也可能来自本块的物理外推角，整圈判定前不能覆盖它。
    values = np.empty((3, prod(grid.padded_shape) - prod(grid.shape)), dtype=xyz.dtype)
    start = 0
    for point, ids in shell(grid, limit):
        rows = [
            (
                di,
                np.full_like(di, priority),
                np.full_like(di, hops),
                si,
                lookup(src, si) + offset[:, None],
            )
            for src, si, di, priority, hops, offset in _paths(
                catalog, links, name, point, np.arange(ids.size)
            )
        ]
        if not rows:
            raise mesh_grid.TopologyError("Coordinate halo has no valid continuation")
        dest, priority, hops, source, v = (np.concatenate(parts, axis=-1) for parts in zip(*rows))
        del rows
        order = np.lexsort((source, hops, priority, dest))
        dest, priority, v = dest[order], priority[order], v[:, order]
        same = dest[1:] == dest[:-1]
        compare = same & (priority[1:] == 100) & (priority[:-1] == 100)
        if compare.any() and np.any(
            np.abs(v[:, 1:][:, compare] - v[:, :-1][:, compare]).max(axis=0)
            > mesh_grid.COORD_ATOL * scale[:, None]
        ):
            raise mesh_grid.TopologyError(
                "Coordinate continuation paths disagree; supply explicit consistent rind"
            )
        keep = np.r_[~same, True]
        if not np.array_equal(dest[keep], np.arange(ids.size)):
            raise mesh_grid.TopologyError("Incomplete coordinate halo coverage")
        values[:, start : start + ids.size] = v[:, keep]
        start += ids.size
    start = 0
    for _, ids in shell(grid, limit):
        xyz.reshape(3, -1)[:, ids] = values[:, start : start + ids.size]
        start += ids.size


def _block(catalog, graph, n, links, scales, limit, check):
    bands = _donors(catalog, graph, n, links, limit)
    xyz = _read(catalog, n)
    flat = xyz.reshape(3, -1)

    def lookup(name, ids):
        if name == n:
            return flat[:, ids]
        keys, values = bands[name]
        return values[:, np.searchsorted(keys, ids)]

    if links is not None:
        _complete(catalog, links, n, scales[n], limit, lookup, xyz)
    if check is not None and catalog.coordinate_check != "periodic":
        for shared, routes in (
            (True, graph.ownership.publications),
            (False, graph.halo_plan.routes),
        ):
            for row in routes:
                if row.target != n:
                    continue
                for i in range(0, row.source.size, limit):
                    si = row.source[i : i + limit]
                    di = row.destination[i : i + limit]
                    if shared:
                        si = mesh_grid._padded_indices(si, graph.blocks[row.owner].grid)
                        di = mesh_grid._padded_indices(di, graph.blocks[n].grid)
                    scale = check[row.owner if shared else n]
                    if not mesh_grid._coordinate_matches(
                        lookup(row.owner, si).T, flat[:, di].T, scale
                    ):
                        label = "Shared node" if shared else "Complete halo"
                        raise mesh_grid.TopologyError(
                            f"{label} coordinate mismatch into {n} from {row.owner}"
                        )
    return xyz


class Coordinates:
    """仅存每块的尺度、摘要、闭合标记和每个接口的平移向量。"""

    def __init__(self, catalog, graph, limit):
        self.catalog, self.graph, self.limit = catalog, graph, limit
        self.raw, faces = _scan(catalog)
        self.completed = dict(self.raw)
        self.closures = dict.fromkeys(graph.blocks, mesh_grid.NO_CORNERS)
        self.digests = {}
        self.links = None
        if catalog.kind == "cgns":
            self.links = _continuations(catalog, self.raw, faces)
            for n in graph.blocks:
                xyz = _block(catalog, graph, n, self.links, self.raw, limit, None)
                self.completed[n] = mesh_grid.coordinate_check_scales(xyz)
                # has_corner 只读取有墙的那一端；任意一端命中时必须同时闭合两块。
                walls = tuple(w for w in catalog.wall_patches if w.block == n)
                if walls:
                    links = tuple(
                        c for c in catalog.connections if n in (c.left.block, c.right.block)
                    )
                    found = mesh_grid.connection_closures(graph.blocks, links, walls, {n: xyz})
                    for name, flags in found.items():
                        self.closures[name] = tuple(
                            tuple(a or b for a, b in zip(x, y))
                            for x, y in zip(self.closures[name], flags)
                        )
                del xyz
        _validate_faces(catalog, graph, self.completed, faces)

    def read(self, n):
        xyz = _block(
            self.catalog,
            self.graph,
            n,
            self.links,
            self.raw,
            self.limit,
            self.completed,
        )
        if n not in self.digests:
            self.digests[n] = coordinate_sha(xyz)
        return xyz


# 在一个块内分片装配 CD6 物理度量和守恒 CD8 curl，接口发布另做。
def _layout(grid, tile_points):
    # 两端的闭合各影响四行，端片必须容下所属四行。其余支撑从相邻片读取。
    parts = [1, 1, 1]
    while True:
        width = tuple((n + p - 1) // p for n, p in zip(grid.shape, parts))
        if prod(width) <= tile_points:
            return tuple(parts)
        axes = [d for d, n in enumerate(grid.shape) if parts[d] < n // 4]
        if not axes:
            raise ValueError(f"Metric tile limit {tile_points} cannot fit stencil for {grid.shape}")
        axis = max(axes, key=width.__getitem__)
        parts[axis] = min(parts[axis] * 2, grid.shape[axis] // 4)


def _piece(xyz, grid, spacing, corners, segmented, dtype):
    if not segmented or any(map(any, corners)):
        geo = mesh_grid.from_supplied_coordinates(
            xyz, grid, spacing=spacing, corner_closure=corners, dtype=dtype
        )
        return geo.data, geo.conservative.area, geo.conservative.faces

    # A 以整块是否有角决定 curl 的算术次序。内片没有端部闭合，也需沿用
    # 角块的 curl_areas，避免改用普通块的成对差分而在片缝改变舍入次序。
    area = mesh_grid.curl_areas(xyz, grid, spacing, corners, mesh_grid.FACE_WEIGHTS)
    faces = tuple(mesh_grid.face_values(area[a], grid, a) for a in range(3))
    if mesh_grid.metric_divergence_error(faces, spacing) > 1e-12:
        raise ValueError("Supplied coordinate metric identity exceeds 1e-12")
    gradients = np.empty((3, 3, *grid.shape))
    for a in range(3):
        mesh_grid.mesh_derivative_numpy(
            xyz, gradients[:, a], grid, a, spacing=spacing[a], closure=corners[a]
        )
    data = np.empty((11, *grid.padded_shape))
    mesh_grid._numpy_metrics_from_derivatives(gradients, data[(slice(None), *grid.interior)])
    del gradients
    mesh_grid._numpy_fill_halo(data, grid, (False,) * 3)
    return data, area, faces


def build_metrics(xyz, block, corners, dtype, *, tile_points):
    """只保留外缘的 halo，每道内缝的面只写一次。所有校验在转为场精度前进行。"""
    grid = block.grid
    parts = _layout(grid, tile_points)
    spacing = tuple(map(float, block.spacing))
    segmented = any(map(any, corners))
    if parts == (1, 1, 1):
        data, area, faces = _piece(xyz, grid, spacing, corners, segmented, dtype)
        return {
            "data": data,
            "area": np.ascontiguousarray(area, dtype=dtype),
            "faces": tuple(np.ascontiguousarray(f, dtype=dtype) for f in faces),
        }

    data = np.empty((11, *grid.padded_shape), dtype)
    area = np.empty((3, 3, *grid.padded_shape), dtype)
    faces = tuple(np.empty(exchanges.face_shape(grid, a, variables=3), dtype) for a in range(3))
    h = grid.halo
    for index in np.ndindex(parts):
        lo = tuple(n * i // p for n, i, p in zip(grid.shape, index, parts))
        hi = tuple(n * (i + 1) // p for n, i, p in zip(grid.shape, index, parts))
        width = tuple(b - a for a, b in zip(lo, hi))
        local = mesh_grid.Grid(*width[::-1], halo=h)
        closure = tuple(
            (low and lo[2 - a] == 0, high and hi[2 - a] == grid.shape[2 - a])
            for a, (low, high) in enumerate(corners)
        )
        window = tuple(slice(a, b + 2 * h) for a, b in zip(lo, hi))
        physical, curl, piece_faces = _piece(
            xyz[(slice(None), *window)], local, spacing, closure, segmented, dtype
        )
        dst = tuple(
            slice(a + (h if a else 0), b + (2 * h if b == n else h))
            for a, b, n in zip(lo, hi, grid.shape)
        )
        src = tuple(slice(s.start - a, s.stop - a) for s, a in zip(dst, lo))
        data[(Ellipsis, *dst)] = physical[(Ellipsis, *src)]
        area[(Ellipsis, *dst)] = curl[(Ellipsis, *src)]
        for axis in range(3):
            stop = tuple(b + (d == 2 - axis and b == grid.shape[d]) for d, b in enumerate(hi))
            dst = tuple(slice(a, b) for a, b in zip(lo, stop))
            src = tuple(slice(b - a) for a, b in zip(lo, stop))
            faces[axis][(slice(None), *dst)] = piece_faces[axis][(slice(None), *src)]
        del physical, curl, piece_faces
    return {"data": data, "area": area, "faces": faces}


# 装配完成时，数值场和索引均已驻留目标设备，尚未发布度量 halo。
@dataclass(frozen=True)
class Assembly:
    catalog: Catalog
    placement: DevicePlacement
    identity: str
    coordinate_sha256: dict
    closures: dict
    interfaces: tuple
    signs: object
    owner_names: tuple
    ownership: dict
    unresolved: dict
    batches: tuple
    geometry: dict
    boundary: object = None


def _assemble_block(coords, block, dtype, tile_points, placement, builder):
    xyz = coords.read(block.name)
    values = build_metrics(xyz, block, coords.closures[block.name], dtype, tile_points=tile_points)
    values["coordinates"] = np.ascontiguousarray(xyz, dtype=dtype)
    if builder is not None:
        builder.add(block.name, values, xyz, coords.closures[block.name])
    del xyz
    return placement.upload(block.name, values)


def assemble(
    catalog,
    ranks,
    *,
    dtype=np.float64,
    backend="gpu",
    indices=None,
    mapping=None,
    method="weighted",
    tile_points=1 << 20,
    route_points=1 << 14,
    builder=None,
):
    """按设备装配网格和交换索引，复用同一份接口拓扑。

    先调用 backend.configure。传入 builder 时，在每块的主机坐标释放前
    同步建立求解所需的固定表。CPU 设备仅用于显式指定的缩尺验证。
    """
    import jax

    if np.dtype(dtype) not in (np.float32, np.float64):
        raise ValueError(f"Unsupported precision {dtype}")
    if any(type(n) is not int or n < 1 for n in (tile_points, route_points)):
        raise ValueError("Expected positive tile_points and route_points")
    if np.dtype(dtype) == np.float64 and not jax.config.x64_enabled:
        raise ValueError("Configure FP64 before assembly to avoid silent dtype conversion")
    if len({b.spacing for b in catalog.blocks.values()}) != 1:
        raise NotImplementedError("Multiblock requires one common logical spacing")
    assignment = assign_blocks(
        ((n, b.grid.shape) for n, b in catalog.blocks.items()),
        ranks,
        boundaries=(p.block for p in catalog.boundaries),
        connections=((c.left.block, c.right.block) for c in catalog.connections),
        mapping=mapping,
        method=method,
    )
    placement = DevicePlacement(assignment, backend=backend, indices=indices)
    records = interfaces(catalog)
    graph = build_graph(catalog, records, route_points)
    if builder is not None:
        builder.prepare(catalog, graph, placement, route_points, dtype)
    catalog.prepare()
    coords = Coordinates(catalog, graph, route_points)
    if builder is not None:
        builder.begin(coords)
    geometry = {}
    for name, block in catalog.blocks.items():
        geometry[name] = _assemble_block(coords, block, dtype, tile_points, placement, builder)
    owner = graph.ownership
    ownership, unresolved = {}, {}
    for name in graph.blocks:
        ownership[name], unresolved[name] = placement.upload(
            name,
            (
                (
                    owner.nodes[name],
                    owner.owner_blocks[name],
                    owner.owner_indices[name],
                ),
                graph.halo_plan.unresolved[name],
            ),
        )
    packets = tuple(_pack(batch, placement) for batch in batches(graph, assignment))
    if builder is not None:
        builder.finish(placement, packets, coords)
    return Assembly(
        catalog,
        placement,
        identity(catalog, records, coords.digests),
        coords.digests,
        coords.closures,
        records,
        graph.signs,
        owner.names,
        ownership,
        unresolved,
        packets,
        geometry,
    )
