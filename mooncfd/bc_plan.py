"""在主机上构建物理边界分区、节点约束、交线投影与棱角镜像表。"""

import itertools
import json
from dataclasses import dataclass
from types import MappingProxyType

import numpy as np

from . import grid as mesh_grid
from .grid import FACES

# 物理边界的配置、覆盖与节点优先级。


REGION_TYPES = frozenset(
    (
        "wall",
        "symmetry",
        "slip",
        "supersonic_inlet",
        "supersonic_outlet",
        "extrapolation",
        "pressure_outlet",
        "characteristic_farfield",
        "turbulent_inlet",
        "custom",
    )
)


SOLID = ("wall", "slip", "symmetry")
SOLID_TYPES = SOLID
SEGMENT_SOLID = SOLID


OPEN = ("supersonic_inlet", "turbulent_inlet", "supersonic_outlet", "extrapolation")


# kind -> 内核分支（勿改编号，checkpoint 身份引用）
_KINDS = {
    "wall": 0,
    "slip": 1,
    "symmetry": 1,
    "supersonic_inlet": 2,
    "supersonic_outlet": 3,
    "extrapolation": 3,
    "pressure_outlet": 4,
    "characteristic_farfield": 5,
    "turbulent_inlet": 2,  # inflow.SyntheticTurbulentInlet 绑定逐节点场。
    "custom": 2,  # bc 中注册的提供者逐阶段给出五个主变量。
}


@dataclass
class BoundaryRegion:
    """面上的一个矩形区域。start/stop 是两个切向半开区间（存储序 z/y、z/x 或 y/x）。"""

    name: str
    face: str
    start: tuple
    stop: tuple
    type: str
    parameters: dict = None

    def __post_init__(self):
        if self.face not in FACES:
            raise ValueError("Unknown boundary face")
        if self.type not in REGION_TYPES:
            raise NotImplementedError("Unknown boundary type")
        params = {} if self.parameters is None else dict(self.parameters)
        allowed = {
            "wall": {"temperature"},
            "symmetry": set(),
            "slip": set(),
            "extrapolation": set(),
            "supersonic_outlet": set(),
            "supersonic_inlet": {"state"},
            "pressure_outlet": {"pressure", "backflow_state"},
            "characteristic_farfield": {"state"},
            "turbulent_inlet": {
                "state",
                "length_scales",
                "amplitudes",
                "delta99",
                "u_convection",
                "seed",
                "boundary_layer_depth",
                "wall_damping",
            },
            "custom": {"provider", "args"},
        }[self.type]
        if set(params) - allowed:
            raise ValueError("Unknown boundary parameters")
        if self.type == "wall":
            # 正温度 = 等温壁；<=0 或缺省 = 绝热壁
            params['temperature'] = (
                float(params.get('temperature', 0.0)) if params.get('temperature', 0.0) > 0 else 0.0
            )
        if self.type == "pressure_outlet":
            if "pressure" not in params:
                raise ValueError("pressure_outlet needs pressure")
            params['pressure'] = float(params["pressure"])
        for key in ("state", "backflow_state"):
            if key in params:
                value = tuple(float(a) for a in params[key])
                if len(value) != 5:
                    raise ValueError("Boundary state must contain rho,u,v,w,T")
                params[key] = value
        if self.type in ("supersonic_inlet", "characteristic_farfield") and "state" not in params:
            raise ValueError("This boundary requires a five-variable state")
        self.parameters = params

    @property
    def face_index(self):
        return FACES.index(self.face)

    @property
    def axis(self):
        return self.face_index // 2

    @property
    def side(self):
        return self.face_index % 2


@dataclass
class Boundaries:
    periodic: tuple = (True, True, True)
    regions: tuple = ()

    def regions_for_face(self, face):
        return tuple(r for r in self.regions if r.face == face)

    def validate_coverage(self, grid):
        """启动期检查：非周期面必须被区域完全覆盖且不越界。"""
        for index, face in enumerate(FACES):
            shape = tuple(n for i, n in enumerate(grid.shape) if i != 2 - index // 2)
            covered = np.zeros(shape, dtype=bool)
            for r in self.regions_for_face(face):
                if any(b > n for b, n in zip(r.stop, shape)):
                    raise ValueError("Boundary rectangle exceeds face")
                covered[tuple(slice(a, b) for a, b in zip(r.start, r.stop))] = True
            if not self.periodic[index // 2] and not covered.all():
                raise ValueError("Physical face coverage is incomplete")


_INLET_TYPES = ('supersonic_inlet', 'turbulent_inlet')


def _unit(vector):
    return vector / np.sqrt((vector**2).sum())


def _joint_projector(normals):
    """入射 slip / symmetry 法向的零空间投影 P（与 multiblock.boundary_mb.projector 同式的 numpy 版：逐个正交化后减掉）。"""
    result, basis = np.eye(3), []
    for normal in normals:
        v = np.array(normal, dtype=float)
        for _ in range(2):
            for b in basis:
                v -= (v @ b) * b
        length = np.sqrt(v @ v)
        if length > 1.0e-12:
            v /= length
            result -= np.outer(v, v)
            basis.append(v)
    return result


def single_block_edges(grid, regions, geometry):
    """直接单块 Solver 里与 custom 相交的异面共线节点（含三面顶点）的处理清单——与多块同一套交线规则。
    没有 custom 区域返回 None。第一遍按 FACES 顺序逐面写节点，这里做四件事：
      masks  落选的开放面区域在各共用节点上不求值（PreparedBoundary 的节点掩码，按 id(区域)）。规则：custom 输给入口、输给
             FACES 索引更小的 custom 面，其它开放面输给 custom，固壁不参与。同一节点上同一面可能有多个区域（重叠声明、都会执行），
             落选条件对该点上所有仍会写的开放面区域都生效；
      solids 每个共用节点入射的固壁 (面下标, 类型, 壁温, 节点处的单位法向)——第一遍之后做一次联合投影（同步 p 与 q）；
      opens  每个共用节点入射的开放面下标——其单向 ghost 复制发布后的节点；
      foot   对本块每个固壁面,以该节点的切向下标落到这个面上得到的脚点 (面下标, 覆盖脚点的固壁区域的类型与壁温, 脚点处的单位法向；
             None = 脚点不在任何固壁区域上)。镜像 donor 是这些节点之一的固壁单向 ghost 用最终 donor 重算、反射用法向取脚点处的;
      越过两个或三个面的顶点 ghost 取镜像 donor 并做壁面变换。
    返回 dict(masks 或 None, nodes (m, 3) 数组轴 (z, y, x) 下标, solids, opens, foot)；只收至少两面相交且其中一面是 custom 的节点。"""
    if not any(r.type == 'custom' for r in regions):
        return None
    shape = tuple(grid.shape)
    planes = {}  # 面 → (面上节点的数组轴下标 (3, m), 节点下标 → 列号, 每个节点上覆盖它的区域下标列表)
    for face in sorted({FACES.index(r.face) for r in regions}):
        dim, side = 2 - face // 2, face % 2
        others = [d for d in range(3) if d != dim]
        lines = np.meshgrid(*(np.arange(shape[d]) for d in others), indexing='ij')
        coords = [None] * 3
        coords[dim] = np.full(lines[0].size, shape[dim] - 1 if side else 0, dtype=np.int64)
        for d, line in zip(others, lines):
            coords[d] = line.ravel()
        coords = np.stack(coords)
        covering = [[] for _ in range(lines[0].size)]
        for index, region in enumerate(regions):
            if FACES.index(region.face) != face:
                continue
            inside = np.ones(len(covering), dtype=bool)
            for d, (lo, hi) in zip(others, zip(region.start, region.stop)):
                inside &= (coords[d] >= lo) & (coords[d] < hi)
            for column in np.nonzero(inside)[0]:
                covering[column].append(index)
        planes[face] = (
            coords,
            {tuple(int(v) for v in coords[:, column]): column for column in range(coords.shape[1])},
            covering,
        )
    incident = {}
    for face, (coords, _, covering) in planes.items():
        for column, indices in enumerate(covering):
            if indices:
                incident.setdefault(tuple(int(v) for v in coords[:, column]), []).append(
                    (face, indices)
                )
    data = geometry.data
    solid_faces = sorted({FACES.index(r.face) for r in regions if r.type in SOLID})

    def foot(xyz, face):
        """以 xyz 的切向下标落到面 face 上:覆盖脚点的固壁区域里有 wall 取 wall(与多块 merge_codes 同一规则),否则取最后声明的 (声明序);连同脚点处的单位法向。脚点不在固壁区域上返回 None。"""
        dim = 2 - face // 2
        point = np.array(xyz, dtype=np.int64)
        point[dim] = shape[dim] - 1 if face % 2 else 0
        _, column_of, covering = planes[face]
        column = column_of.get(tuple(int(v) for v in point))
        if column is None:
            return None
        solid = [regions[i] for i in covering[column] if regions[i].type in SOLID]
        if not solid:
            return None
        # 同一面上 wall 与 slip / symmetry 共用节点归 wall(与多块 merge_codes 同一规则,与声明顺序无关);其余取后声明的
        chosen = next((r for r in solid if r.type == 'wall'), solid[-1])
        at = tuple(int(a) + grid.halo for a in point)
        return (
            face,
            chosen.type,
            chosen.parameters.get('temperature', 0.0),
            _unit(data[(slice(3 * (face // 2), 3 * (face // 2) + 3), *at)]),
        )

    masks, nodes, solids, opens, feet = None, [], [], [], []
    for xyz, faces in incident.items():
        if len(faces) < 2 or not any(
            regions[i].type == 'custom' for _, indices in faces for i in indices
        ):
            continue
        inlets = [f for f, indices in faces for i in indices if regions[i].type in _INLET_TYPES]
        customs = [f for f, indices in faces for i in indices if regions[i].type == 'custom']
        for face, indices in faces:
            dim = 2 - face // 2
            for index in indices:
                region, kind = regions[index], regions[index].type
                if kind in SOLID:
                    continue
                lose = (kind == 'custom' and (inlets or any(c < face for c in customs))) or (
                    kind != 'custom' and kind not in _INLET_TYPES and customs
                )
                if not lose:
                    continue
                if masks is None:
                    masks = {}
                if id(region) not in masks:
                    masks[id(region)] = np.ones(
                        tuple(b - a for a, b in zip(region.start, region.stop)), dtype=bool
                    )
                tangent = tuple(
                    xyz[d] - lo for d, lo in zip((d for d in range(3) if d != dim), region.start)
                )
                masks[id(region)][tangent] = False
        here = [foot(xyz, f) for f in solid_faces]
        nodes.append(xyz)
        solids.append(
            [
                h
                for h in here
                if h is not None
                and xyz[2 - h[0] // 2] == (shape[2 - h[0] // 2] - 1 if h[0] % 2 else 0)
            ]
        )
        opens.append(
            [f for f, indices in faces if any(regions[i].type not in SOLID for i in indices)]
        )
        feet.append([h for h in here if h is not None])
    return dict(
        masks=masks,
        nodes=np.array(nodes, dtype=np.int64).reshape(-1, 3),
        solids=solids,
        opens=opens,
        foot=feet,
    )


def face_slice(grid, region, offset=0, padded=True):
    """区域的物理面切片；offset 从面向内数节点。"""
    dim = 2 - region.axis
    g = grid.halo if padded else 0
    n = grid.shape[dim]
    selections = []
    t = 0
    for axis in range(3):
        if axis == dim:
            selections.append(g + n - 1 - offset if region.side else g + offset)
        else:
            selections.append(slice(g + region.start[t], g + region.stop[t]))
            t += 1
    return (slice(None), *selections)


def conservative_open(regions):
    """全部区域都是固壁或开口型时，端点修正对所有面启用。"""
    return bool(regions) and all(r.type in SOLID + OPEN for r in regions)


def region_masks(grid, regions):
    masks = {
        face: np.zeros(tuple(n for d, n in enumerate(grid.shape) if d != 2 - axis), dtype=bool)
        for axis in range(3)
        for face in FACES[2 * axis : 2 * axis + 2]
    }
    for region in regions:
        if region.type not in SOLID:
            masks[region.face][tuple(slice(a, b) for a, b in zip(region.start, region.stop))] = True
    return masks


# 分段边界的共享节点仲裁。
def merge_codes(left, right, signatures, context):
    """共享节点的端点类型并集；拓扑已保证面元覆盖率。"""
    result = np.broadcast_arrays(left, right)[0].copy()
    right = np.broadcast_to(right, result.shape)
    for a, b in np.unique(np.stack((result.ravel(), right.ravel()), axis=1), axis=0):
        use = (result == a) & (right == b)
        if a == b or b == 0:
            continue
        if a == 0:
            result[use] = b
            continue
        sa, sb = (json.loads(signatures[int(k) - 1]) for k in (a, b))
        ka, kb = sa['type'], sb['type']
        if ka == kb == 'wall':
            raise mesh_grid.TopologyError(
                f'Incompatible wall temperatures at {context}: {sa} / {sb}'
            )
        if 'wall' in (ka, kb):
            result[use] = a if ka == 'wall' else b
        elif ka in ('slip', 'symmetry') or kb in ('slip', 'symmetry'):
            if ka in ('slip', 'symmetry') and kb in ('slip', 'symmetry'):
                result[use] = a if ka == 'symmetry' else b
            else:
                result[use] = a if ka in SOLID else b
        else:
            raise mesh_grid.TopologyError(
                f'Incompatible same-face open states at {context}: {sa} / {sb}'
            )
    return result


def _local_face(signs, name, face):
    """公共面号与本块面号互换。只交换端点，不改变节点数组的本地下标。"""
    i = mesh_grid.FACES.index(face)
    return mesh_grid.FACES[i ^ int(signs[name][2 - i // 2] < 0)]


def _face_rows(mesh, codes, common, signs):
    names = mesh.ownership.names
    offsets = np.r_[0, np.cumsum([np.prod(mesh.blocks[n].grid.shape) for n in names])]
    rows = []
    dim = 2 - mesh_grid._axis(common)
    for rank, name in enumerate(names):
        face = _local_face(signs, name, common)
        grid = mesh.blocks[name].grid
        tangents = np.nonzero(codes[name, face])
        if not tangents[0].size:
            continue
        xyz = list(tangents)
        xyz.insert(
            dim,
            np.full(
                tangents[0].size,
                grid.shape[dim] - 1 if face.endswith('high') else 0,
                dtype=np.int64,
            ),
        )
        ranks, local = mesh_grid.resolve_owners(mesh, name, tuple(xyz))
        rows.append((name, tangents, offsets[ranks] + local, tuple(xyz)))
    return rows


def reconcile(mesh, codes, signatures, signs):
    """跨块共享的物理节点按 owner 合并类型编码。"""
    for sig in signatures:
        if json.loads(sig)['type'] not in (
            'wall',
            'symmetry',
            'slip',
            'supersonic_inlet',
            'supersonic_outlet',
            'extrapolation',
            'pressure_outlet',
            'characteristic_farfield',
            'turbulent_inlet',
            'custom',
        ):
            raise NotImplementedError(
                'Compatible endpoints require built-in physical boundary contracts'
            )
    for face in mesh_grid.FACES:
        rows = _face_rows(mesh, codes, face, signs)
        if not rows:
            continue
        roots = np.concatenate([r[2] for r in rows])
        labels = np.concatenate([codes[n, _local_face(signs, n, face)][t] for n, t, _, _ in rows])
        keys, inverse = np.unique(roots, return_inverse=True)
        merged = np.zeros(keys.size, dtype=np.int64)
        for code in np.unique(labels):
            ids = np.unique(inverse[labels == code])
            merged[ids] = merge_codes(merged[ids], code, signatures, f'shared {face} nodes')
        for name, tangents, root, _ in rows:
            codes[name, _local_face(signs, name, face)][tangents] = merged[
                np.searchsorted(keys, root)
            ]


def open_priority_keep(mesh, codes, signatures, signs):
    """custom 的交线归属。返回两个映射和一个元组；映射的键都是 (块, 面)，值是与 codes 同形状的 bool 数组：
    keep   第一遍的节点掩码，False = 该节点在这个面的第一遍不求值；只含custom 的面且确有落选节点时才出现；
    anchor True = 该节点的物理根在别的面上有 custom 标签（第二遍这些节点的 ghost 从发布后的节点复制，含绑定了场的入口）。
    第一遍按 FACES 顺序逐面写同一个物理节点，后面的面会覆盖前面的面。custom 的规则：custom × 入口 → 入口写；
    custom × far / 外推 / 压力出口 → custom 写；两个 custom 面 → FACES 索引小的写；固壁不参与（custom 先写、
    NodePlan 再投影）。不含 custom 的共线节点保持既有的面顺序；没有 custom 区域时两个映射都为空。
    第三个返回值 custom_roots = (物理根下标, 该根上是否有 custom 标签);第四个 final_open = (物理根下标, 该根上第一遍
    最后写过的开放面下标,−1 = 没有)——有 custom 入射的根上只由这个面的副本给 owner 供值。"""
    types = [''] + [json.loads(s)['type'] for s in signatures]
    empty = np.empty(0, dtype=np.int64)
    if 'custom' not in types:
        return {}, {}, (empty, np.empty(0, dtype=bool)), (empty, empty)
    inlet = ('supersonic_inlet', 'turbulent_inlet')
    records = [_face_rows(mesh, codes, face, signs) for face in mesh_grid.FACES]
    roots = np.unique(np.concatenate([r[2] for rows in records for r in rows]))
    labels = np.zeros((roots.size, 6), dtype=np.int64)
    for face_index, rows in enumerate(records):
        for name, tangents, root, _ in rows:
            face = _local_face(signs, name, mesh_grid.FACES[face_index])
            labels[np.searchsorted(roots, root), face_index] = codes[name, face][tangents]
    keep = {key: np.ones(value.shape, dtype=bool) for key, value in codes.items()}
    anchor = {key: np.zeros(value.shape, dtype=bool) for key, value in codes.items()}
    final = np.full(roots.size, -1, dtype=np.int64)  # 该根上第一遍最后写过的开放面(FACES 顺序)
    for face_index, rows in enumerate(records):
        for name, tangents, root, _ in rows:
            own = labels[np.searchsorted(roots, root)]
            kind = np.array([types[c] for c in own[:, face_index]], dtype=object)
            lose = np.zeros(own.shape[0], dtype=bool)
            near_custom = np.zeros(own.shape[0], dtype=bool)
            for other in range(6):
                if other == face_index:
                    continue
                other_type = np.array([types[c] for c in own[:, other]], dtype=object)
                is_inlet, is_custom = np.isin(other_type, inlet), other_type == 'custom'
                lose |= (kind == 'custom') & (
                    is_inlet | (is_custom & (other < face_index))
                )  # custom 输给入口、小号的 custom 面
                lose |= (
                    ~np.isin(kind, ('custom',) + inlet + SOLID) & is_custom
                )  # 其它开放面输给 custom(入口不输)
                near_custom |= is_custom
            face = _local_face(signs, name, mesh_grid.FACES[face_index])
            keep[name, face][tangents] = ~lose
            anchor[name, face][tangents] = near_custom
            wrote = ~lose & ~np.isin(kind, ('',) + SOLID)
            row = np.searchsorted(roots, root)[wrote]
            final[row] = np.maximum(final[row], face_index)
    # 物理根上是否有 custom 标签(任一入射面):EdgePlan 判"入口 × custom 顶点"用,锚点查面表会漏掉法向下标在低端 / 高端的条件
    custom_roots = (
        roots,
        np.isin(labels, [c for c, t in enumerate(types) if t == 'custom']).any(axis=1),
    )
    return (
        {key: value for key, value in keep.items() if not value.all()},
        {key: value for key, value in anchor.items() if value.any()},
        custom_roots,
        (roots, final),
    )


def rectangles(name, face, codes, signatures):
    """把节点级编码压缩成矩形区域（含单节点宽的继承端点）。"""
    cuts = np.r_[0, np.nonzero(np.any(codes[1:] != codes[:-1], axis=1))[0] + 1, codes.shape[0]]
    result = []
    for a, aa in zip(cuts[:-1], cuts[1:]):
        row = codes[a]
        edges = np.r_[0, np.nonzero(row[1:] != row[:-1])[0] + 1, row.size]
        for b, bb in zip(edges[:-1], edges[1:]):
            code = int(row[b])
            if code:
                spec = json.loads(signatures[code - 1])
                result.append(
                    BoundaryRegion(
                        f'{name}:{face}:{a}:{b}',
                        face,
                        (int(a), int(b)),
                        (int(aa), int(bb)),
                        spec['type'],
                        spec['parameters'],
                    )
                )
    return result


def node_constraints(mesh, codes, signatures, signs):
    """共享物理节点的入射约束与度量 donor（一次准备）。"""
    names = mesh.ownership.names
    offsets = np.r_[0, np.cumsum([np.prod(mesh.blocks[n].grid.shape) for n in names])]
    records = [_face_rows(mesh, codes, face, signs) for face in mesh_grid.FACES]
    shared = [
        r[2] for rows in records for r in rows
    ]  # records 按六个面建立、始终非空;全周期拓扑没有共享节点,列表为空
    roots = np.unique(np.concatenate(shared)) if shared else np.empty(0, dtype=np.int64)
    labels = np.zeros((roots.size, 6), dtype=np.int64)
    donors = []
    for face_index, rows in enumerate(records):
        for name, tangents, root, xyz in reversed(rows):
            index = np.searchsorted(roots, root)
            face = _local_face(signs, name, mesh_grid.FACES[face_index])
            labels[index, face_index] = codes[name, face][tangents]
            grid = mesh.blocks[name].grid
            padded = np.ravel_multi_index(tuple(a + grid.halo for a in xyz), grid.padded_shape)
            donors.append((face_index, name, index, padded))
    wall = np.zeros(roots.size, dtype=bool)
    temperature = np.zeros(roots.size)
    has_open = np.zeros(roots.size, dtype=bool)
    symmetry = np.zeros_like(labels, dtype=bool)
    for code, signature in enumerate(signatures, 1):
        spec = json.loads(signature)
        use = np.any(labels == code, axis=1)
        if spec['type'] == 'wall':
            tw = spec['parameters']['temperature']
            if np.any(use & wall & (temperature != tw)):
                root = int(roots[np.nonzero(use & wall & (temperature != tw))[0][0]])
                raise mesh_grid.TopologyError(
                    f'Incompatible wall temperatures at shared node {root}'
                )
            wall |= use
            temperature[use] = tw
        elif spec['type'] in ('slip', 'symmetry'):
            symmetry |= labels == code
        else:
            has_open |= use
    plans = {}
    owner_ranks = np.searchsorted(offsets[1:], roots, side='right')
    for rank, name in enumerate(names):
        selected = owner_ranks == rank
        ids = np.nonzero(selected)[0]
        sources = []
        for face, source, index, padded in donors:
            take = selected[index] & symmetry[index, face]
            if take.any():
                sources.append(
                    (
                        face,
                        source,
                        mesh_grid._freeze(np.searchsorted(ids, index[take])),
                        mesh_grid._freeze(padded[take]),
                    )
                )
        plans[name] = (
            mesh_grid._freeze(roots[selected] - offsets[rank]),
            mesh_grid._freeze(wall[selected]),
            mesh_grid._freeze(temperature[selected]),
            mesh_grid._freeze(has_open[selected]),
            tuple(sources),
        )
    return MappingProxyType(plans)


# 分段边界
class SegmentedBoundary:
    """几何补丁与节点级执行区域分离；compatible 共享节点仲裁。"""

    def __init__(self, mesh, mapping):
        self.corner_policy = 'compatible'
        labels = {p.label for p in mesh.boundaries}
        if set(mapping) != labels:
            raise ValueError('Boundary mapping must declare exactly every physical label')
        self.signs = mesh_grid.block_signs(mesh)
        regions, masks, signatures, face_codes = {}, {}, [], {}
        for name, block in mesh.blocks.items():
            regions[name] = []
            for face in mesh_grid.FACES:
                dim = 2 - mesh_grid._axis(face)
                shape = tuple(n for d, n in enumerate(block.grid.shape) if d != dim)
                codes = np.zeros(shape, dtype=np.int64)
                patches = sorted(
                    (p for p in mesh.boundaries if p.block == name and p.face == face),
                    key=lambda p: (p.start, p.stop, p.label),
                )
                for p in patches:
                    spec = mapping[p.label]
                    region = BoundaryRegion(
                        name + ':' + face + ':' + str(p.start),
                        face,
                        p.start,
                        p.stop,
                        spec['type'],
                        spec.get('parameters', {}),
                    )
                    sig = json.dumps(
                        dict(type=region.type, parameters=dict(region.parameters)), sort_keys=True
                    )
                    if sig not in signatures:
                        signatures.append(sig)
                    code = signatures.index(sig) + 1
                    target = codes[tuple(slice(a, b) for a, b in zip(p.start, p.stop))]
                    if np.any((target != 0) & (target != code)):
                        target[:] = merge_codes(
                            target, code, signatures, f'{name}:{face}:{p.start}'
                        )
                    else:
                        target[:] = code
                face_codes[name, face] = codes
        self.mesh = mesh
        reconcile(mesh, face_codes, signatures, self.signs)
        self.node_constraints = node_constraints(mesh, face_codes, signatures, self.signs)
        for (name, face), codes in face_codes.items():
            regions[name].extend(rectangles(name, face, codes, signatures))
            masks[name, face] = mesh_grid._freeze(codes != 0)
        self.face_codes = MappingProxyType({k: mesh_grid._freeze(v) for k, v in face_codes.items()})
        self.signatures = tuple(signatures)
        # custom 的交线归属:第一遍的节点掩码 open_keep(落选面不写、也不参与发布),custom_anchors(根在别的面上有 custom
        # 标签的节点:第二遍 ghost 从发布后的节点复制)。不含 custom 时两个都是空字典
        keep, anchor, self.custom_roots, self.final_open = open_priority_keep(
            mesh, face_codes, signatures, self.signs
        )
        self.open_keep = MappingProxyType(keep)
        self.custom_anchors = MappingProxyType(anchor)
        self.regions = MappingProxyType({n: tuple(v) for n, v in regions.items()})
        self.masks = MappingProxyType(masks)
        self.closures = MappingProxyType(
            {
                n: tuple(
                    tuple(bool(masks[n, mesh_grid.FACES[2 * a + s]].any()) for s in (0, 1))
                    for a in range(3)
                )
                for n in mesh.blocks
            }
        )
        self.physical_owners = self._physical_owners(face_codes)
        # 与 v1 segmented 身份串同构（跨版本 flow 元数据一致）
        self.identity = json.dumps(
            dict(
                kind='segmented-affine-compatible-v2',
                precedence='joint-solid-open-local',
                corner_policy='compatible',
                regions={
                    n: [
                        dict(
                            face=r.face,
                            start=r.start,
                            stop=r.stop,
                            type=r.type,
                            parameters=dict(r.parameters),
                        )
                        for r in rs
                    ]
                    for n, rs in self.regions.items()
                },
            ),
            sort_keys=True,
            separators=(',', ':'),
        )
        self.routes, self.interior_extensions = self._ghost_routes()
        self.closure_masks = self._closure_masks(face_codes)

        open_codes = {key: value.copy() for key, value in face_codes.items()}
        for name, region_list in self.regions.items():
            for region in region_list:
                if region.type in SOLID:
                    open_codes[name, region.face][
                        tuple(slice(a, b) for a, b in zip(region.start, region.stop))
                    ] = 0
        self.reconstruction_masks = self._closure_masks(open_codes)

    def _closure_masks(self, codes):
        """导数/重构端部闭合掩码：本块物理面 + 共享节点 owner 面 + 非接口延拓。"""
        names = self.mesh.ownership.names
        offsets = np.concatenate(
            ([0], np.cumsum([int(np.prod(self.mesh.blocks[n].grid.shape)) for n in names]))
        )
        result = {key: (value != 0) for key, value in codes.items()}
        for common in mesh_grid.FACES:
            dim = 2 - mesh_grid._axis(common)
            keys = []
            for name in names:
                face = _local_face(self.signs, name, common)
                grid = self.mesh.blocks[name].grid
                tangents = np.nonzero(codes[name, face])
                xyz = list(tangents)
                xyz.insert(
                    dim,
                    np.full(
                        tangents[0].size,
                        grid.shape[dim] - 1 if face.endswith('high') else 0,
                        dtype=np.int64,
                    ),
                )
                ranks, source = mesh_grid.resolve_owners(self.mesh, name, tuple(xyz))
                keys.append(offsets[ranks] + source)
            keys = np.unique(np.concatenate(keys))
            if not keys.size:
                continue
            for name in names:
                face = _local_face(self.signs, name, common)
                grid = self.mesh.blocks[name].grid
                xyz = np.unravel_index(self.mesh.ownership.nodes[name], grid.shape)
                on_face = xyz[dim] == (grid.shape[dim] - 1 if face.endswith('high') else 0)
                roots = (
                    offsets[self.mesh.ownership.owner_blocks[name]]
                    + self.mesh.ownership.owner_indices[name]
                )
                pos = np.searchsorted(keys, roots)
                selected = (
                    on_face & (pos < keys.size) & (keys[np.minimum(pos, keys.size - 1)] == roots)
                )
                tangent = tuple(a[selected] for d, a in enumerate(xyz) if d != dim)
                result[name, face][tangent] = True
        # 有真实内部延拓的共享补丁端点不是物理模板端点
        for (name, face), mask in result.items():
            grid = self.mesh.blocks[name].grid
            dim = 2 - mesh_grid._axis(face)
            tangent = np.nonzero(mask)
            xyz = list(tangent)
            xyz.insert(
                dim,
                np.full(
                    tangent[0].size,
                    grid.shape[dim] if face.endswith('high') else -1,
                    dtype=np.int64,
                ),
            )
            ids = np.ravel_multi_index(tuple(a + grid.halo for a in xyz), grid.padded_shape)
            resolved = [r.destination for r in self.mesh.halo_plan.routes if r.target == name]
            resolved.append(self.interior_extensions[name])
            candidates = np.unique(np.concatenate(resolved))
            if candidates.size:
                pos = np.searchsorted(candidates, ids)
                use = (pos < candidates.size) & (
                    candidates[np.minimum(pos, candidates.size - 1)] == ids
                )
                mask[tuple(a[use] for a in tangent)] = False
        return MappingProxyType({key: mesh_grid._freeze(value) for key, value in result.items()})

    def _physical_owners(self, codes):
        """共享物理节点的 owner 发布（q 行写回用）。"""
        names = self.mesh.ownership.names
        sizes = [int(np.prod(self.mesh.blocks[n].grid.shape)) for n in names]
        offsets = np.concatenate(([0], np.cumsum(sizes)))
        plans = [[] for _ in mesh_grid.FACES]
        for common in mesh_grid.FACES:
            rows = []
            for rank, name in enumerate(names):
                face = _local_face(self.signs, name, common)
                grid = self.mesh.blocks[name].grid
                dim = 2 - mesh_grid._axis(face)
                tangents = np.nonzero(codes[name, face])
                written = np.ones(tangents[0].size, dtype=bool)
                if (name, face) in self.open_keep:
                    # custom 交线上落选的开放面节点第一遍不写,它的旧值不能顺着发布路由盖掉胜出面)
                    written &= self.open_keep[name, face][tangents]
                if (name, face) in self.custom_anchors:
                    # 有 custom 入射的共享根上,固壁副本第一遍也不写(固壁约束在 NodePlan 里、发布之后才施加),同样不能给 owner 供值
                    solid = np.array(
                        [
                            json.loads(self.signatures[int(c) - 1])['type'] in SOLID
                            for c in codes[name, face][tangents]
                        ]
                    )
                    written &= ~(solid & self.custom_anchors[name, face][tangents])
                tangents = tuple(t[written] for t in tangents)
                if not tangents[0].size:
                    continue
                xyz = list(tangents)
                xyz.insert(
                    dim,
                    np.full(
                        tangents[0].size,
                        grid.shape[dim] - 1 if face.endswith('high') else 0,
                        dtype=np.int64,
                    ),
                )
                if not tangents[0].size:
                    continue
                local = np.ravel_multi_index(tuple(xyz), grid.shape)
                ranks, source = mesh_grid.resolve_owners(self.mesh, name, tuple(xyz))
                root = offsets[ranks] + source
                if self.custom_roots[0].size:
                    # 有 custom 入射的共享根:两个开放面(如两个绑定了不同场的入口)都可能写过,只有 FACES 顺序最后写的那个面
                    # 的副本给 owner 供值——否则合并发布与逐面发布、不同的块名会得到不同的值)
                    position = np.minimum(
                        np.searchsorted(self.custom_roots[0], root), self.custom_roots[0].size - 1
                    )
                    contested = (self.custom_roots[0][position] == root) & self.custom_roots[1][
                        position
                    ]
                    last = np.where(
                        contested, self.final_open[1][position], mesh_grid.FACES.index(common)
                    )
                    chosen = last == mesh_grid.FACES.index(common)
                    root, local = root[chosen], local[chosen]
                    tangents = tuple(t[chosen] for t in tangents)
                if not root.size:
                    continue
                rows.append((root, np.full(root.size, rank), local, codes[name, face][tangents]))
            if not rows:
                continue
            roots, ranks, local, labels = (np.concatenate([r[i] for r in rows]) for i in range(4))
            order = np.lexsort((local, ranks, roots))
            roots, ranks, local, labels = (v[order] for v in (roots, ranks, local, labels))
            same = roots[1:] == roots[:-1]
            if np.any(same & (labels[1:] != labels[:-1])):
                raise mesh_grid.TopologyError('Shared physical-node boundary parameters disagree')
            keep = np.concatenate((~same, [True]))
            roots, ranks, local = (v[keep] for v in (roots, ranks, local))
            owner_rank = np.searchsorted(offsets[1:], roots, side='right')
            owner_local = roots - offsets[owner_rank]
            for target in np.unique(owner_rank):
                for src in np.unique(ranks[owner_rank == target]):
                    use = (
                        (owner_rank == target)
                        & (ranks == src)
                        & ((ranks != owner_rank) | (local != owner_local))
                    )
                    if use.any():
                        # 逐面调度时，必须在供体的本地面写完之后发布。
                        face = _local_face(self.signs, names[int(src)], common)
                        plans[mesh_grid.FACES.index(face)].append(
                            (
                                names[int(src)],
                                names[int(target)],
                                mesh_grid._freeze(local[use]),
                                mesh_grid._freeze(owner_local[use]),
                            )
                        )
        return tuple(map(tuple, plans))

    def _physical_at(self, name, face, xyz):
        grid = self.mesh.blocks[name].grid
        dim = 2 - mesh_grid._axis(face)
        tangents = tuple(
            np.clip(a, 0, n - 1) for d, (a, n) in enumerate(zip(xyz, grid.shape)) if d != dim
        )
        return self.masks[name, face][tangents]

    def _ghost_routes(self):
        """未解析 shell 点路由到物理 donor（接口路径优先、物理端次之）。"""
        links = {n: [] for n in self.mesh.blocks}
        for r in self.mesh.interfaces:
            links[r.owner.block].append((r.owner, r.replica, r.index_map))
            links[r.replica.block].append((r.replica, r.owner, r.index_map.inverse()))
        result = []
        interior_extensions = {}
        names = self.mesh.ownership.names
        for target, ids in self.mesh.halo_plan.unresolved.items():
            if not ids.size:
                interior_extensions[target] = mesh_grid._freeze(np.empty(0, dtype=np.int64))
                continue
            grid = self.mesh.blocks[target].grid
            points = tuple(a - grid.halo for a in np.unravel_index(ids, grid.padded_shape))
            pending = [
                (
                    target,
                    points,
                    ids,
                    mesh_grid.IndexMap(),
                    frozenset(((target, mesh_grid.IndexMap()),)),
                )
            ]
            candidates = []
            while pending:
                name, xyz, dest, shift, visited = pending.pop()
                b = self.mesh.blocks[name]
                inside = np.logical_and.reduce(
                    [(a >= 0) & (a < n) for a, n in zip(xyz, b.grid.shape)]
                )
                if inside.any():
                    ranks, local = mesh_grid.resolve_owners(
                        self.mesh, name, tuple(a[inside] for a in xyz)
                    )
                    for rank in np.unique(ranks):
                        use = ranks == rank
                        donor = self.mesh.blocks[names[int(rank)]]
                        ijk = np.unravel_index(local[use], donor.grid.shape)
                        src = np.ravel_multi_index(
                            tuple(a + donor.grid.halo for a in ijk), donor.grid.padded_shape
                        )
                        candidates.append(
                            (
                                dest[inside][use],
                                np.full(src.size, rank),
                                src,
                                np.full(src.size, 100, dtype=np.int64),
                            )
                        )
                if inside.all():
                    continue
                terminal = np.ones(dest.size, dtype=bool)
                for dim, (a, n) in enumerate(zip(xyz, b.grid.shape)):
                    terminal &= (a >= 0) | self._physical_at(
                        name, mesh_grid.FACES[2 * (2 - dim)], xyz
                    )
                    terminal &= (a < n) | self._physical_at(
                        name, mesh_grid.FACES[2 * (2 - dim) + 1], xyz
                    )
                terminal &= ~inside
                if terminal.any():
                    here = tuple(a[terminal] for a in xyz)
                    source = np.ravel_multi_index(
                        tuple(a + b.grid.halo for a in here), b.grid.padded_shape
                    )
                    source_rank = np.full(source.size, names.index(name), dtype=np.int64)
                    anchor = tuple(np.clip(a, 0, n - 1) for a, n in zip(here, b.grid.shape))
                    owner_rank, owner_local = mesh_grid.resolve_owners(self.mesh, name, anchor)
                    for rank in np.unique(owner_rank):
                        use = owner_rank == rank
                        owner = names[int(rank)]
                        donor = self.mesh.blocks[owner]
                        local = np.unravel_index(owner_local[use], donor.grid.shape)
                        physical = tuple(
                            i + s * t * (h[use] - a[use])
                            for i, h, a, s, t in zip(
                                local, here, anchor, self.signs[name], self.signs[owner]
                            )
                        )
                        supported = np.ones(local[0].size, dtype=bool)
                        for dim, (a, n) in enumerate(zip(physical, donor.grid.shape)):
                            supported &= (a >= 0) | self._physical_at(
                                owner, mesh_grid.FACES[2 * (2 - dim)], physical
                            )
                            supported &= (a < n) | self._physical_at(
                                owner, mesh_grid.FACES[2 * (2 - dim) + 1], physical
                            )
                        positions = np.nonzero(use)[0][supported]
                        if positions.size:
                            source[positions] = np.ravel_multi_index(
                                tuple(a[supported] + donor.grid.halo for a in physical),
                                donor.grid.padded_shape,
                            )
                            source_rank[positions] = rank
                    priority = np.full(source.size, -1, dtype=np.int64)
                    for axis in range(3):
                        dim = 2 - axis
                        for side in (0, 1):
                            outside = (
                                (xyz[dim][terminal] >= b.grid.shape[dim])
                                if side
                                else (xyz[dim][terminal] < 0)
                            )
                            priority[outside] = 2 * axis + (side ^ int(self.signs[name][dim] < 0))
                    candidates.append((dest[terminal], source_rank, source, priority))
                if len(visited) >= 2 * len(names) + 8:
                    raise mesh_grid.TopologyError('Physical shell route cycle')
                for recv, donor, mapping in links[name]:
                    dim = 2 - mesh_grid._axis(recv.face)
                    use = ~inside & (
                        (xyz[dim] >= b.grid.shape[dim] - 1)
                        if recv.face.endswith('high')
                        else (xyz[dim] <= 0)
                    )
                    for k, d in enumerate(i for i in range(3) if i != dim):
                        a, stop = recv.start[k], recv.stop[k]
                        use &= ((xyz[d] >= a) | (a == 0)) & (
                            (xyz[d] < stop) | (stop == b.grid.shape[d])
                        )
                    new_shift = mapping.compose(shift)
                    key = (donor.block, new_shift)
                    if use.any() and key not in visited:
                        pending.append(
                            (
                                donor.block,
                                mapping.apply(tuple(a[use] for a in xyz)),
                                dest[use],
                                new_shift,
                                visited | {key},
                            )
                        )
            if not candidates:
                raise mesh_grid.TopologyError('Unresolved physical shell')
            dest, ranks, source, priority = (
                np.concatenate([r[k] for r in candidates]) for k in range(4)
            )
            order = np.lexsort((source, ranks, priority, dest))
            dest, ranks, source, priority = (v[order] for v in (dest, ranks, source, priority))
            same = dest[1:] == dest[:-1]
            conflicting = same & ((ranks[1:] != ranks[:-1]) | (source[1:] != source[:-1]))
            if np.any(conflicting & (priority[1:] == 100) & (priority[:-1] == 100)):
                raise mesh_grid.TopologyError('Interior continuation paths disagree')
            keep = np.concatenate((~same, [True]))
            dest, ranks, source, priority = (v[keep] for v in (dest, ranks, source, priority))
            interior_extensions[target] = mesh_grid._freeze(dest[priority == 100])
            if not np.array_equal(np.sort(dest), np.sort(ids)):
                raise mesh_grid.TopologyError('Incomplete physical shell coverage')
            for rank in np.unique(ranks):
                owner = names[int(rank)]
                use = ranks == rank
                if owner == target:
                    use &= source != dest
                if use.any():
                    result.append(
                        (
                            owner,
                            target,
                            mesh_grid._freeze(source[use]),
                            mesh_grid._freeze(dest[use]),
                        )
                    )
        return tuple(result), MappingProxyType(interior_extensions)


# compatible 角计划
def projector(normals):
    """全部入射对称法向的正交零空间投影（重正交化避免顺序漂移）。"""
    count = normals.shape[0]
    result = np.broadcast_to(np.eye(3), (count, 3, 3)).copy()
    basis = []
    for face in range(normals.shape[1]):
        v = normals[:, face].copy()
        for _ in range(2):
            for b in basis:
                v -= np.sum(v * b, axis=1)[:, None] * b
        length = np.sqrt(np.sum(v * v, axis=1))
        v /= np.where(length > 1.0e-12, length, 1.0)[:, None]
        v[length <= 1.0e-12] = 0.0
        result -= v[:, :, None] * v[:, None, :]
        basis.append(v)
    return result


# 在主机上把仲裁结果变成可上传的联合投影与棱角镜像表。
def node_plans(boundary, geometry):
    rows = {}
    for name, (local, wall, temperature, has_open, sources) in boundary.node_constraints.items():
        normals = np.zeros((local.size, 6, 3))
        for face, source, index, padded in sources:
            data = geometry[source].data.reshape(11, -1)
            v = data[3 * (face // 2) : 3 * (face // 2) + 3, np.asarray(padded)].T.copy()
            length = np.sqrt(np.sum(v * v, axis=1))
            if not bool(np.all(np.isfinite(length) & (length > 0.0))):
                raise ValueError(f'Invalid compatible boundary normal on {source}:{FACES[face]}')
            normals[np.asarray(index), face] = v / length[:, None]
        matrix = projector(normals)
        matrix[np.asarray(wall)] = 0.0
        ids, tw, algebraic = np.asarray(local), np.asarray(temperature), np.asarray(has_open)
        rows[name] = (ids, matrix, tw, algebraic)
    return rows


def edge_plans(boundary, geometry):
    mesh = boundary.mesh
    rows = {}
    specs = [None] + [json.loads(s) for s in boundary.signatures]

    for name, work in mesh.blocks.items():
        grid = work.grid
        ids = mesh.halo_plan.unresolved[name]
        xyz = tuple(a - grid.halo for a in np.unravel_index(ids, grid.padded_shape))
        outside = np.stack([(a < 0) | (a >= n) for a, n in zip(xyz, grid.shape)])
        use = outside.sum(axis=0) >= 2
        anchor = tuple(np.clip(a, 0, n - 1) for a, n in zip(xyz, grid.shape))
        labels = np.zeros((6, ids.size), dtype=np.int64)
        for face_index, face in enumerate(FACES):
            dim = 2 - face_index // 2
            active = xyz[dim] >= grid.shape[dim] if face_index % 2 else xyz[dim] < 0
            tangent = tuple(a for d, a in enumerate(anchor) if d != dim)
            labels[face_index] = np.where(active, boundary.face_codes[name, face][tangent], 0)
            use &= ~active | (labels[face_index] != 0)
        use &= ~np.isin(ids, boundary.interior_extensions[name])
        if not use.any():
            continue
        xyz = tuple(a[use] for a in xyz)
        anchor = tuple(a[use] for a in anchor)
        labels = labels[:, use]
        destination = ids[use]
        donor = [a.copy() for a in anchor]
        normals = np.zeros((destination.size, 6, 3))
        parity = np.ones(destination.size)
        # 等温壁棱角热镜像(fs_viscous):对数复合 T←Tw²/T,
        # tpow:0 无变换;1 T=c/T;2 T=c·T;新等温反射 c←Tw²/c 且
        # 1↔2 翻转(双壁同温精确可逆回到原热状态)
        tpow = np.zeros(destination.size, dtype=np.int64)
        tconst = np.ones(destination.size)
        prescribed = np.zeros(destination.size, dtype=bool)
        fixed = np.zeros((5, destination.size))
        metric_ids = np.asarray(
            np.ravel_multi_index(tuple(a + grid.halo for a in anchor), grid.padded_shape)
        )
        metric = geometry[name].data.reshape(11, -1)
        # 入口 × custom 的顶点:不用入口的常量均值,复制发布后的节点(custom 的交线归属:共用节点取该阶段的入口态)。
        # 判定用锚点节点的共享物理根是否真有 custom 入射(不是只看 ghost 越过的面,也不能拿锚点的切向下标去查六张面表——
        # 那会把远处的 custom 面算进来)
        with_custom = np.zeros(destination.size, dtype=bool)
        roots, flags = getattr(
            boundary, 'custom_roots', (np.empty(0, dtype=np.int64), np.empty(0, dtype=bool))
        )
        if roots.size:
            names = mesh.ownership.names
            offsets = np.r_[0, np.cumsum([np.prod(mesh.blocks[n].grid.shape) for n in names])]
            ranks, local = mesh_grid.resolve_owners(mesh, name, tuple(anchor))
            root = offsets[ranks] + local
            position = np.minimum(np.searchsorted(roots, root), roots.size - 1)
            hit = roots[position] == root
            with_custom[hit] = flags[position[hit]]
        for face_index in range(6):
            dim = 2 - face_index // 2
            for code in np.unique(labels[face_index]):
                if code == 0:
                    continue
                spec = specs[code]
                selected = labels[face_index] == code
                if spec['type'] in (
                    'supersonic_inlet',
                    'turbulent_inlet',
                ):  # 棱角用均值 state(文档化契约)
                    selected = selected & ~with_custom  # 与 custom 相交的顶点除外:复制发布后的节点
                    state = np.asarray(spec['parameters']['state'])[:, None]
                    overlap = selected & prescribed
                    if overlap.any() and not np.all(fixed[:, overlap] == state):
                        raise ValueError(f'Incompatible prescribed inlets at edge of {name}')
                    fixed[:, selected] = state
                    prescribed |= selected
                if spec['type'] not in SOLID:
                    continue
                donor[dim][selected] = (
                    2 * (grid.shape[dim] - 1) - xyz[dim][selected]
                    if face_index % 2
                    else -xyz[dim][selected]
                )
                if spec['type'] == 'wall':
                    parity[selected] *= -1.0
                    tw = spec['parameters']['temperature']
                    if tw > 0.0:
                        first = selected & (tpow == 0)
                        rest = selected & (tpow != 0)
                        tconst[first] = tw * tw
                        tpow[first] = 1
                        tconst[rest] = tw * tw / tconst[rest]
                        tpow[rest] = 3 - tpow[rest]
                else:
                    v = metric[
                        3 * (face_index // 2) : 3 * (face_index // 2) + 3, metric_ids
                    ].T.copy()
                    v /= np.sqrt(np.sum(v * v, axis=1))[:, None]
                    normals[np.asarray(selected), face_index] = v[np.asarray(selected)]
        matrix = (2 * projector(normals) - np.eye(3)) * np.asarray(parity)[:, None, None]
        source = np.ravel_multi_index(tuple(a + grid.halo for a in donor), grid.padded_shape)
        rows[name] = (source, destination, matrix, tconst, tpow, fixed, prescribed)
    return rows


def direct_plans(grid, edges):
    if edges is None or not len(edges['nodes']):
        return None, None
    halo, shape = grid.halo, grid.shape
    nodes = edges['nodes']
    ids = np.ravel_multi_index(nodes.T, shape)
    projection = []
    temperatures = []
    for solids in edges['solids']:
        walls = [s for s in solids if s[1] == 'wall']
        projection.append(np.zeros((3, 3)) if walls else _joint_projector([s[3] for s in solids]))
        temperatures.append(next((s[2] for s in walls if s[2] > 0), 0.0))
    one_way, one_source, targets, sources, transformations = [], [], [], [], []
    for k, xyz in enumerate(nodes):
        incident_solid = {s[0]: s for s in edges['solids'][k]}
        for face in edges['opens'][k]:  # 入射开放面的单向 ghost = 发布后的节点
            dim, side = 2 - face // 2, face % 2
            for layer in range(1, halo + 1):
                ghost = xyz.copy()
                ghost[dim] = shape[dim] - 1 + layer if side else -layer
                one_way.append(ghost)
                one_source.append(k)
        for (
            face,
            solid,
        ) in (
            incident_solid.items()
        ):  # 入射固壁面在本节点切向位置上的单向 ghost:镜像 donor 是沿法向里面第 L 层的节点,
            dim, side = (
                2 - face // 2,
                face % 2,
            )  # 按本节点处的固壁变换(同面分段的几段在第一遍都会写这些 ghost,顺序不定)
            for layer in range(1, halo + 1):
                ghost, donor = xyz.copy(), xyz.copy()
                ghost[dim] = shape[dim] - 1 + layer if side else -layer
                donor[dim] = shape[dim] - 1 - layer if side else layer
                targets.append(ghost)
                sources.append(donor)
                transformations.append([solid])
        for solid in edges['foot'][k]:  # 固壁单向 ghost,镜像 donor 恰是本节点(节点距该面 1…halo)
            face = solid[0]
            dim, side = 2 - face // 2, face % 2
            distance = shape[dim] - 1 - xyz[dim] if side else xyz[dim]
            if 1 <= distance <= halo:  # 类型、壁温、法向都取自目标越过的固壁在脚点处的值
                ghost = xyz.copy()
                ghost[dim] = shape[dim] - 1 + distance if side else -distance
                targets.append(ghost)
                sources.append(xyz)
                transformations.append([solid])
        for count in (2, 3):  # 越过两个或三个面的顶点 ghost
            for subset in itertools.combinations(list(incident_solid) + edges['opens'][k], count):
                for layers in itertools.product(range(1, halo + 1), repeat=count):
                    ghost, donor = xyz.copy(), xyz.copy()
                    for face, layer in zip(subset, layers):
                        dim, side = 2 - face // 2, face % 2
                        ghost[dim] = shape[dim] - 1 + layer if side else -layer
                        donor[dim] = (
                            (shape[dim] - 1 - layer if side else layer)
                            if face in incident_solid
                            else (shape[dim] - 1 if side else 0)
                        )
                    targets.append(ghost)
                    sources.append(donor)
                    transformations.append(
                        [incident_solid[f] for f in subset if f in incident_solid]
                    )
    sources.extend(nodes[one_source])
    targets.extend(one_way)
    transformations.extend([[] for _ in one_way])
    matrices, powers, constants = [], [], []
    for solids in transformations:
        walls = [s for s in solids if s[1] == 'wall']
        mat = 2 * _joint_projector([s[3] for s in solids if s[1] != 'wall']) - np.eye(3)
        matrices.append(-mat if len(walls) % 2 else mat)
        power, constant = 0, 1.0
        for _, _, tw, _ in walls:
            if tw > 0:
                constant = tw**2 / constant
                power = 1 if power == 0 else 3 - power
        powers.append(power)
        constants.append(constant)

    def index(points):
        return np.ravel_multi_index(np.asarray(points).T + halo, grid.padded_shape)

    # 多条路径到同一格时，保留最后一条镜像记录。
    dest = index(targets)
    idx = len(dest) - 1 - np.unique(dest[::-1], return_index=True)[1]
    return (
        (ids, np.asarray(projection), np.asarray(temperatures), np.zeros(len(ids), bool)),
        (
            index(sources)[idx],
            dest[idx],
            np.asarray(matrices)[idx],
            np.asarray(constants)[idx],
            np.asarray(powers)[idx],
            np.zeros((5, len(idx))),
            np.zeros(len(idx), bool),
        ),
    )
