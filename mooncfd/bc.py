"""物理边界的设备执行、自定义场提供者和流场刷新。"""

from math import prod
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from . import backend as runtime_backend
from . import exchange as exchanges
from . import grid as mesh_grid
from . import variables as flow_vars
from .bc_plan import (
    _INLET_TYPES,
    _KINDS,
    direct_plans,
    face_slice,
    region_masks,
    single_block_edges,
)
from .bc_plan import OPEN as OPEN
from .bc_plan import REGION_TYPES as REGION_TYPES
from .bc_plan import SEGMENT_SOLID as SEGMENT_SOLID
from .bc_plan import SOLID as SOLID
from .bc_plan import SOLID_TYPES as SOLID_TYPES
from .bc_plan import Boundaries as Boundaries
from .bc_plan import BoundaryRegion as BoundaryRegion
from .bc_plan import SegmentedBoundary as SegmentedBoundary
from .bc_plan import conservative_open as conservative_open
from .bc_plan import edge_plans as edge_plans
from .bc_plan import merge_codes as merge_codes
from .bc_plan import node_constraints as node_constraints
from .bc_plan import node_plans as node_plans
from .bc_plan import open_priority_keep as open_priority_keep
from .bc_plan import projector as projector
from .bc_plan import reconcile as reconcile
from .bc_plan import rectangles as rectangles
from .grid import FACES

# custom 边界（五个主变量直接赋值）的场提供者注册表。


PROVIDERS = {}


def register_provider(name):
    """装饰器：注册一个场提供者工厂。"""

    def decorate(factory):
        PROVIDERS[name] = factory
        return factory

    return decorate


def provider_for(parameters, physics):
    """按区域参数构造 state(x, y, z, t)。"""
    name = parameters['provider']
    if name not in PROVIDERS:
        raise ValueError(
            f"Unknown custom boundary provider {name!r}; registered: {sorted(PROVIDERS)}"
        )
    return PROVIDERS[name](parameters.get('args', {}), physics)


@register_provider('constant')
def _constant(args, physics):
    import numpy as np

    state = np.asarray(args['state'])[:, None]
    return lambda x, y, z, t: np.broadcast_to(state, (5, x.shape[0]))


def _copy_cupy_field(field):
    import cupy as cp
    import jax.dlpack
    import jax.numpy as jnp

    field = cp.ascontiguousarray(field)
    borrowed = jax.dlpack.from_dlpack(field)
    # 保留源数组直到设备副本就绪，防止 CuPy 池在 JAX 读完之前复用内存。
    return jnp.array(borrowed, copy=True).block_until_ready()


def cupy_provider(factory):
    """用 DLPack 传入只读坐标，返回由 JAX 持有的设备外态副本。"""

    def wrap(args, physics):
        import cupy as cp

        provider = factory(args, physics)

        def evaluate(x, y, z, t):
            field = provider(*(cp.from_dlpack(v) for v in (x, y, z)), t)
            return _copy_cupy_field(field)

        return evaluate

    return wrap


# 单块与多块的物理边界。发布顺序由调度器决定，核只改写计划表列出的点。
def _surface_point(i, shape):
    """依次枚举 z、y、x 两侧，已枚举的棱角不再写入。"""
    nz, ny, nx = shape
    if min(shape) <= 2:
        return i // (nx * ny), i // nx % ny, i % nx
    plane, strip, side = nx * ny, (nz - 2) * nx, (nz - 2) * (ny - 2)
    j = jnp.maximum(0, i - 2 * plane)
    k = jnp.maximum(0, j - 2 * strip)
    on_z, on_y = i < 2 * plane, j < 2 * strip
    x = jnp.where(on_z | on_y, i % nx, (k // side) * (nx - 1))
    y = jnp.where(on_z, i // nx % ny, jnp.where(on_y, (j // strip) * (ny - 1), 1 + k % (ny - 2)))
    inner_z = 1 + jnp.where(on_y, j // nx, k // (ny - 2)) % (nz - 2)
    z = jnp.where(on_z, (i // plane) * (nz - 1), inner_z)
    return z, y, x


def primitives(q, cv, indices, prior=None):
    """首次填满周期延拓。边界投影和属主发布后仅换算不重复的表面点。"""
    from .mosaic import PARAMS, WIDTH, lanes, mg, read, write

    core = q.shape[1:]
    _, ny, nx = core
    extend = prior is None
    padded = tuple(len(v) for v in indices[::-1]) if extend else prior.shape[1:]
    _, sy, sx = padded
    h = (sx - nx) // 2
    count = prod(padded) if extend else prod(core) - prod(max(0, n - 2) for n in core)
    out = jax.ShapeDtypeStruct((5, prod(padded)), q.dtype) if extend else ()

    @mg.kernel(
        out_type=out, grid=((count + WIDTH - 1) // WIDTH,),
        grid_names=('block',), compiler_params=PARAMS,
    )
    def convert_nodes(values, heat, maps, result):
        lane = jax.lax.axis_index('block') * WIDTH + lanes()
        i = jnp.minimum(lane, count - 1)
        if extend:
            ix, iy, iz = maps
            x = read(ix, i % sx)
            y = read(iy, i // sx % sy)
            z = read(iz, i // (sx * sy))
            dst = i
        else:
            z, y, x = _surface_point(i, core)
            dst = ((z + h) * sy + y + h) * sx + x + h
        src = (z * ny + y) * nx + x
        rho = read(values.at[0], src)
        u = tuple(read(values.at[d], src) / rho for d in range(1, 4))
        temp = (read(values.at[4], src) - 0.5 * rho * flow_vars.dot(u, u)) / (rho * heat[()])
        for d, v in enumerate((rho, *u, temp)):
            write(result.at[d], dst, v, lane < count)

    if extend:
        result = convert_nodes(q.reshape(5, -1), cv, indices)
    else:
        ref = jax.new_ref(prior.reshape(5, -1))
        convert_nodes(q.reshape(5, -1), cv, (), ref)
        result = jax.freeze(ref)
    return result.reshape(5, *padded)


def project_nodes(q, nodes, cv):
    """同一节点的入射约束已合并，仅回写动量和等温壁的能量。"""
    from .mosaic import PARAMS, WIDTH, lanes, mg, read, write

    ids, matrix, wall, _ = nodes
    count = ids.size
    total = q.size // 5

    @mg.kernel(
        grid=((count + WIDTH - 1) // WIDTH,), grid_names=('block',), compiler_params=PARAMS,
    )
    def project_surface(state, index, projection, tw, heat):
        lane = jax.lax.axis_index('block') * WIDTH + lanes()
        j = jnp.minimum(lane, count - 1)
        pos = read(index, j)
        active = (lane < count) & (pos < total)
        i = jnp.minimum(pos, total - 1)
        v = tuple(read(state.at[d], i) for d in range(1, 4))
        for d in range(3):
            row = tuple(read(projection, 9 * j + 3 * d + k) for k in range(3))
            write(state.at[d + 1], i, flow_vars.dot(row, v), active)
        temp = read(tw, j)
        write(state.at[4], i, read(state.at[0], i) * heat[()] * temp, active & (temp > 0))

    ref = jax.new_ref(q.reshape(5, -1))
    project_surface(ref, ids, matrix.reshape(-1), wall, cv)
    return jax.freeze(ref).reshape(q.shape)


# 逐面边界的主机装配和 JAX 状态变换。索引、掩码、法向和外态均为动态实参。
class Face(NamedTuple):
    region: object
    node: object
    padded: object
    stride: object
    normal: object
    kind: object
    keep: object
    copy: object
    temperature: object
    pressure: object
    backflow: object
    has_backflow: object
    state: object
    bound: object
    field: object


class Plan(NamedTuple):
    faces: Face
    nodes: tuple
    edges: tuple
    periodic: tuple
    extend: tuple
    reconstruction: tuple
    endpoints: tuple
    conservative: object
    reference: tuple = ()
    sensor: object = None


def device(rows, dtype):
    def cast(a):
        a = np.asarray(a)
        if a.dtype.kind == 'f':
            a = a.astype(dtype, copy=False)
        if a.dtype.kind in 'iu':
            a = a.astype(np.int32, copy=False)
        return jax.device_put(a)

    return jax.tree.map(cast, rows)


def surface_size(g):
    return int(np.prod(g.shape) - np.prod(np.subtract(g.shape, 2)))


def pad_rows(rows, axis=0, *, size=None):
    # 边界表容量只取决于外形。无效目的在 scatter 时丢弃。
    length = rows[axis].size
    if size is None:
        size = length
    result = []
    for i, a in enumerate(rows):
        dim = -1 if a.ndim == 2 else 0
        pads = [(0, 0)] * a.ndim
        pads[dim] = (0, size - length)
        result.append(np.pad(a, pads, constant_values=2**31 - 1 if i == axis else 0))
    return tuple(result)


def shell(grid, periodic):
    h = grid.halo
    lines = []
    for axis, n in enumerate(grid.shape[::-1]):
        x = np.arange(-h, n + h)
        lines.append(x % n if periodic[axis] else x.clip(0, n - 1))
    return tuple(lines)


def extensions(grid, periodic):
    # 直接单块第二遍后，跨多面的 ghost 按 x、y、z 次序延拓，再回卷周期方向。

    xyz = mesh_grid.shell_indices(grid)
    outside = [(x < 0) | (x >= n) for x, n in zip(xyz, grid.shape)]
    multiple = sum(outside) > 1
    source = list(xyz)
    for d in range(3):
        axis = 2 - d
        if periodic[axis]:
            source[d] = xyz[d] % grid.shape[d]
        else:
            # z 优先复制夹取后的 y、x 值。第一条越界的非周期轴保留单向 ghost。
            earlier = (
                np.logical_or.reduce(
                    [outside[k] for k in range(d + 1, 3) if not periodic[2 - k]], axis=0
                )
                if any(not periodic[2 - k] for k in range(d + 1, 3))
                else False
            )
            source[d] = np.where(multiple & earlier, xyz[d].clip(0, grid.shape[d] - 1), xyz[d])

    def ids(pts):
        return np.ravel_multi_index(tuple(a + grid.halo for a in pts), grid.padded_shape)

    src, dst = ids(source), ids(xyz)
    changed = src != dst
    return src[changed], dst[changed]


class Physical:
    def __init__(self, name, geo, bc, pc, conservative_open, nodes=None, edges=None):
        self.name = name
        self.grid = g = geo.grid
        self.dtype = dtype = geo.data.dtype
        if g.halo >= min(g.shape):
            raise ValueError('Mirror layers exceed donor nodes')
        self.multi = hasattr(bc, 'mesh')
        self.regions = regions = bc.regions[name] if self.multi else bc.regions
        if self.multi:
            masks = {}
            external = (np.empty(0, int),) * 2
            reconstruction = {f: bc.reconstruction_masks[name, f] for f in FACES}
        else:
            custom = single_block_edges(g, regions, geo)
            masks = (custom and custom['masks']) or {}
            nodes, edges = direct_plans(g, custom)
            external = extensions(g, geo.periodic) if regions else (np.empty(0, int),) * 2
            reconstruction = region_masks(g, regions)
        empty = np.empty(0, int)
        if nodes is None:
            nodes = (empty, np.empty((0, 3, 3)), np.empty(0), np.empty(0, bool))
        if edges is None:
            edges = (
                empty,
                empty,
                np.empty((0, 3, 3)),
                np.empty(0),
                empty,
                np.empty((5, 0)),
                np.empty(0, bool),
            )
        self.fields = {}
        self.sites = {}
        self.providers = []
        records = []
        ep = []
        width = max(np.prod([n for k, n in enumerate(g.shape) if k != d]) for d in range(3))
        region_ids = {id(r): i for i, r in enumerate(regions, 1)}
        self.face_rows = []
        for face_index, face in enumerate(FACES):
            axis, side = divmod(face_index, 2)
            d = 2 - axis
            shape = tuple(n for k, n in enumerate(g.shape) if k != d)
            # 直接单块允许同面重叠，按声明顺序分层执行。
            planes = []
            for r in (r for r in regions if r.face == face):
                at = tuple(slice(a, b) for a, b in zip(r.start, r.stop))
                if not planes or planes[-1][0][at].any():
                    planes.append((np.zeros(shape, bool), []))
                planes[-1][0][at] = True
                planes[-1][1].append(r)
            endpoint_rows = []
            if not planes:
                planes = [(np.zeros(shape, bool), [])]
            indices = np.indices(shape).reshape(2, -1)
            coords = list(indices)
            coords.insert(d, np.full(np.prod(shape), g.shape[d] - 1 if side else 0))
            core = np.ravel_multi_index(tuple(coords), g.shape)
            padded = np.ravel_multi_index(tuple(v + g.halo for v in coords), g.padded_shape)
            stride = int(np.prod(g.padded_shape[d + 1 :])) * (1 - 2 * side)
            normal = geo.area_vectors[axis].reshape(3, -1)[:, padded] * (2 * side - 1)
            size = len(core)
            for _, rects in planes:

                def zeros(*prefix, dtype=dtype):
                    return np.zeros((*prefix, width), dtype)

                row = Face(
                    zeros(dtype=int),
                    zeros(dtype=int),
                    zeros(dtype=int),
                    zeros(dtype=int),
                    zeros(3),
                    np.full(width, -1),
                    zeros(dtype=bool),
                    zeros(dtype=bool),
                    zeros(),
                    zeros(),
                    zeros(5),
                    zeros(dtype=bool),
                    zeros(5),
                    zeros(dtype=bool),
                    zeros(5),
                )
                row.node[:size] = core
                row.padded[:size] = padded
                row.stride[:size] = stride
                row.normal[:, :size] = normal
                for r in rects:
                    at = tuple(slice(a, b) for a, b in zip(r.start, r.stop))
                    idx = np.arange(size).reshape(shape)[at].ravel()
                    param = r.parameters
                    row.region[idx] = region_ids[id(r)]
                    row.kind[idx] = _KINDS[r.type]
                    row.keep[idx] = True
                    if self.multi:
                        if (name, face) in bc.open_keep:
                            row.keep[idx] = bc.open_keep[name, face][at].ravel()
                        if (name, face) in bc.custom_anchors:
                            row.copy[idx] = bc.custom_anchors[name, face][at].ravel()
                    elif id(r) in masks:
                        row.keep[idx] = masks[id(r)].ravel()
                    row.temperature[idx] = param.get('temperature', 0.0)
                    row.pressure[idx] = param.get('pressure', 0.0)
                    if 'backflow_state' in param:
                        row.has_backflow[idx] = True
                        row.backflow[:, idx] = np.asarray(param['backflow_state'])[:, None]
                    if 'state' in param:
                        row.state[:, idx] = np.asarray(param['state'])[:, None]
                    if r.type == 'custom' and row.keep[idx].any():
                        fn = provider_for(param, pc)
                        xyz = geo.coordinates[face_slice(g, r, padded=False)].reshape(3, -1)
                        self.providers.append(
                            (
                                fn,
                                tuple(jax.device_put(np.ascontiguousarray(v)) for v in xyz),
                                len(records),
                                idx,
                            )
                        )
                        row.bound[idx] = True
                        row.copy[idx] = True
                    if r.type in _INLET_TYPES:
                        self.sites[r.name] = (len(records), idx, r)
                endpoint_rows.append(
                    (row.kind[:size].reshape(shape), row.state[:, :size].reshape((5, *shape)))
                )
                self.face_rows.append(face_index)
                records.append(row)
            ep.append(tuple(endpoint_rows))
        faces = Face(*(np.stack(values) for values in zip(*records)))
        if not self.multi and not regions:
            # 无声明时唯一的填充来源是周期索引。没有物理面、角点或覆盖层。
            faces = Face(*(v[:0] for v in faces))
            ep = [()] * 6
            external = (empty, empty)
        h = g.halo
        # 两个及三个方向越界的壳层。直接单块还要重建 custom 交线的单向 ghost 及脚点。
        edge_size = 4 * h * h * sum(g.shape) + 8 * h**3
        node_size = surface_size(g)
        if not self.multi:
            node_size = 4 * sum(g.shape)
            edge_size += 8 * h * sum(g.shape) + 24 * h
            if custom is None:
                node_size = edge_size = 0
        self.plan = device(
            Plan(
                faces,
                pad_rows(nodes, size=node_size),
                pad_rows(edges, 1, size=edge_size),
                shell(g, geo.periodic),
                pad_rows(external, 1),
                tuple(reconstruction[f] for f in FACES),
                tuple(ep),
                conservative_open,
            ),
            dtype,
        )
        self.width = width

    def bind_inlet_field(self, name, field):
        if name not in self.sites:
            raise ValueError(f'Unknown or non-inlet region {name}')
        row, idx, r = self.sites[name]
        field = jnp.asarray(field, dtype=self.dtype)
        if field.shape != (5, len(idx)):
            raise ValueError(f'Inflow field for {name} must have shape (5, {len(idx)})')
        self.fields[name] = field
        f = self.plan.faces
        f = f._replace(
            bound=f.bound.at[row, idx].set(True), field=f.field.at[row, :, idx].set(field.T)
        )
        ep = list(self.plan.endpoints)
        # R1 直接单块端点保持常量均值。多块使用绑定值。
        if self.multi:
            ((k, m),) = ep[r.face_index]
            ep[r.face_index] = ((k, m.reshape(5, -1).at[:, idx].set(field).reshape(m.shape)),)
        self.plan = self.plan._replace(faces=f, endpoints=tuple(ep))

    def at_time(self, time, *, face=None, values=None):
        for r in self.regions:
            if r.type == 'turbulent_inlet' and r.name not in self.fields:
                raise ValueError(
                    f'Region {r.name} is turbulent_inlet but no synthetic field is bound'
                )
        if values is None:
            values = self.plan.faces.field
        for fn, xyz, row, idx in self.providers:
            if face is not None and self.face_rows[row] != face:
                continue
            x = jnp.asarray(fn(*xyz, time), dtype=self.dtype)
            if x.shape != (5, len(idx)):
                raise ValueError('custom state must have shape (5,n)')
            values = values.at[row, :, idx].set(x.T)
        return values


def physical(v):
    return jnp.all(jnp.isfinite(v), axis=0) & (v[0] > 0) & (v[4] > 0)


def pad(core, indices):
    for axis, idx in enumerate(indices):
        core = jnp.take(core, idx, axis=-1 - axis, mode='clip')
    return core


def _select(test, a, b):
    return tuple(jnp.where(test, x, y) for x, y in zip(a, b))


def _open_value(p, n, r, gas, power):
    """单个边界点的开口和壁面公式，分量可为普通数组或 Mosaic 线程块。"""
    rho, v, t = p[0], p[1:4], p[4]
    g, m = gas.gamma, gas.mach
    denominator = g * m * m
    un = flow_vars.dot(v, n)
    tangent = tuple(x - y * un for x, y in zip(v, n))

    solid = tuple(jnp.where(r.kind == 0, 0.0, x) for x in tangent)
    delta = sum(x * x - y * y for x, y in zip(v, solid))
    thermal = jnp.where(
        (r.kind == 0) & (r.temperature > 0), r.temperature, t + delta / (2 * gas.cv)
    )
    value = _select(r.kind == 2, r.state, _select(r.kind == 3, p, (rho, *solid, thermal)))

    def acoustic():
        ci = flow_vars.sqrt(t) / m

        def entropy_of(density, temperature):
            # 防止 XLA 将除法重排成乘以负次幂，放大声学特征相消时的舍入误差。
            pressure, divisor = density * temperature / denominator, power(density, g)
            if power is pow:
                pressure, divisor = jax.lax.optimization_barrier((pressure, divisor))
            return pressure / divisor

        # 压力出口由内部熵和外传特征决定，反流单独使用给定外态。
        entropy = entropy_of(rho, t)
        density = power(r.pressure / entropy, 1 / g)
        temp = r.pressure * denominator / density
        jp = un + 2 * ci / (g - 1)
        outgoing = jp - 2 * flow_vars.sqrt(temp) / m / (g - 1)
        velocity = tuple(x + y * outgoing for x, y in zip(tangent, n))
        pressure = _select(outgoing <= 0, r.backflow, (density, *velocity, temp))

        rf, vf, tf = r.state[0], r.state[1:4], r.state[4]
        cf = flow_vars.sqrt(tf) / m
        unf = flow_vars.dot(vf, n)
        jm = unf - 2 * cf / (g - 1)
        vn = 0.5 * (jp + jm)
        sound = 0.25 * (g - 1) * (jp - jm)
        mix = vn * 1e6

        def blend(a, b):
            return jnp.where(mix >= 1, a, jnp.where(mix <= -1, b, b + 0.5 * (mix + 1) * (a - b)))

        ent = entropy_of(blend(rho, rf), blend(t, tf))
        far = (
            power(sound * sound / (g * ent), 1 / (g - 1)),
            *(blend(x, y - z * unf) + z * vn for x, y, z in zip(tangent, vf, n)),
            (m * sound) ** 2,
        )
        far = _select(unf + cf <= 0, r.state, _select(unf - cf < 0, far, p))
        output = _select(r.kind == 4, pressure, _select(r.kind == 5, far, value))
        back = (r.kind == 4) & (outgoing <= 0) & ~r.has_backflow
        subsonic = (r.kind == 5) & (unf + cf > 0) & (unf - cf < 0)
        bad = subsonic & ~((abs(sound) < jnp.inf) & (sound > 0))
        return output, back.astype(jnp.int32) * 4 | bad.astype(jnp.int32) * 8

    # 只有压力出口和特征远场需要熵与声学特征。按块跳过无关的幂运算。
    # 利用同一掩码的布局构造零错误码，保证分支输出分布一致。
    return jax.lax.cond(jnp.max(r.kind) >= 4, acoustic, lambda: (value, r.kind - r.kind))


def open_value(p, n, r, gas):
    value, error = _open_value(p, n, r, gas, pow)
    return jnp.stack(value), error


def _finite_state(v):
    ok = abs(v[0]) < jnp.inf
    for x in v[1:]:
        ok &= abs(x) < jnp.inf
    return ok


def _physical_state(v):
    return (v[0] > 0) & (v[4] > 0) & _finite_state(v)


def _face_values(state, r, gas, conservative, multi, ghosts, halo, power=pow):
    """两遍共用边界状态、镜像层与错误码。state(k) 读取内侧第 k 层。"""
    solid = (r.kind == 0) | (r.kind == 1)
    active = (r.kind >= 0) & (solid | multi if ghosts else r.keep & (~solid if multi else True))
    length = flow_vars.sqrt(flow_vars.dot(r.normal, r.normal))
    n = tuple(x / length for x in r.normal)
    if ghosts:
        inside = value = state(0)
        flags = jnp.zeros_like(r.kind)
        use = r.bound & ~r.copy & (r.kind == 2)
    else:
        inside = state(jnp.where(solid | conservative, jnp.int32(0), jnp.int32(1)))
        value, flags = _open_value(inside, n, r, gas, power)
        use = r.bound
    value = _select(use, r.field, value)
    flags |= (~use & ~((length > 0) & (abs(length) < jnp.inf))).astype(jnp.int32)
    flags |= (~use & ~_physical_state(inside)).astype(jnp.int32) * 2
    flags |= (~_physical_state(value)).astype(jnp.int32) * 16
    rho, u, t = value[0], value[1:4], value[4]
    energy = rho * (0.5 * flow_vars.dot(u, u) + gas.cv * t)
    cq = (rho, *(rho * x for x in u), energy)
    flags |= (~_finite_state(cq)).astype(jnp.int32) * 64
    hot = (r.kind == 0) & (r.temperature > 0)
    layers = []
    for k in range(1, halo + 1):
        ghost = value
        if ghosts or not multi:
            donor = state(k)
            v = donor[1:4]
            vn = flow_vars.dot(v, n)
            mirror = tuple(jnp.where(r.kind == 0, -x, x - 2 * y * vn) for x, y in zip(v, n))
            temp = jnp.where(hot, r.temperature**2 / donor[4], donor[4])
            density = jnp.where(
                hot, (donor[0] * donor[4] / gas.denominator) * gas.denominator / temp, donor[0]
            )
            ghost = _select(solid, (density, *mirror, temp), value)
            flags |= (solid & ~_physical_state(donor)).astype(jnp.int32) * 32
        flags |= (~_physical_state(ghost)).astype(jnp.int32) * 32
        layers.append(ghost)
    # 高位为区域号，低九位中只保留优先级最高的一项。
    code = (r.region << 9) | (flags & -flags)
    failure = jnp.where(active & (flags != 0), code, jnp.int32(0x7FFFFFFF))
    return active, solid, hot, value, cq, layers, failure


def first_error(previous, current):
    return jnp.where(previous != 0, previous, current)


def check_open(p, faces, gas):
    """多块守恒开口首遍只读发布态。每行保留原区域及错误位优先级。"""
    inside = jnp.take(p.reshape(5, -1), faces.padded, axis=1, mode='clip')
    normal = faces.normal.swapaxes(0, 1)
    length = flow_vars.sqrt(flow_vars.dot(normal, normal))
    prescribed = jnp.where(faces.bound[:, None], faces.field, faces.state).swapaxes(0, 1)
    value = jnp.where(faces.kind == 2, prescribed, inside)
    flags = (~faces.bound & ~((length > 0) & jnp.isfinite(length))).astype(jnp.int32)
    flags |= (~faces.bound & ~physical(inside)).astype(jnp.int32) * 2
    # 开口各层 ghost 都是 value。若不合法，16 总先于重复的 32。
    flags |= (~physical(value)).astype(jnp.int32) * 16
    flags |= (~jnp.isfinite(flow_vars.conservative(value, gas)).all(axis=0)).astype(jnp.int32) * 64
    active = faces.keep & (faces.kind >= 2) & (flags != 0)
    code = (faces.region << 9) | (flags & -flags)
    sentinel = jnp.int32(0x7FFFFFFF)
    bad = jnp.min(jnp.where(active, code, sentinel), axis=1)
    return jnp.where(bad == sentinel, jnp.int32(0), bad)


def sweep(q, p, faces, gas, conservative, multi, ghosts, halo):
    """有重叠的面按声明行发布。多块第二遍只写各自的镜像层，可并行处理所有行。"""
    from .mosaic import LAYOUT, PARAMS, WIDTH, lanes, mg, read, write

    rows, width = faces.node.shape
    blocks = (width + WIDTH - 1) // WIDTH
    parallel = multi and ghosts
    nrows = rows if parallel else 1
    status = jax.ShapeDtypeStruct((nrows, blocks), jnp.int32)
    sentinel = jnp.int32(0x7FFFFFFF)
    params = jnp.stack(gas[:4])
    policy = jnp.asarray(conservative, jnp.int32)

    table = jax.tree.map(lambda x: x.reshape(-1), faces)
    # Pallas 的动态指数由 Mosaic 逐点求幂，保留压力出口和特征远场的指数运算。

    @mg.inline_mgpu(
        arg_types=(LAYOUT, mg.Layout.WG_SPLAT(())),
        return_type=mg.ShapeDtypeStruct((WIDTH,), p.dtype, layout=LAYOUT),
    )
    def power(_, x, exponent):
        return x**exponent

    @mg.kernel(
        out_type=status, grid=(blocks, nrows), grid_names=('block', 'row'), compiler_params=PARAMS,
    )
    def boundary_sweep(state, core, fields, constants, keep_open, order, codes):
        block = jax.lax.axis_index('block')
        row = jax.lax.axis_index('row')
        index = row if parallel else order[()]
        lane = block * WIDTH + lanes()
        col = jnp.minimum(lane, width - 1)
        valid = lane < width
        pos = index * width + col

        def scalar(field):
            return read(field, pos)

        def vector(field, size=5):
            return tuple(read(field, (index * size + d) * width + col) for d in range(size))

        r = Face(
            scalar(fields.region), scalar(fields.node), scalar(fields.padded), scalar(fields.stride),
            vector(fields.normal, 3), scalar(fields.kind), scalar(fields.keep),
            scalar(fields.copy), scalar(fields.temperature),
            scalar(fields.pressure) if not ghosts else None,
            vector(fields.backflow) if not ghosts else None,
            scalar(fields.has_backflow) if not ghosts else None,
            vector(fields.state) if not ghosts else None,
            scalar(fields.bound), vector(fields.field),
        )
        local = gas._replace(
            gamma=constants[0], mach=constants[1], cv=constants[2], denominator=constants[3]
        )
        policy = keep_open[()] != 0

        def donor(k):
            j = r.padded + k * r.stride
            return tuple(read(state.at[d], j) for d in range(5))

        active, solid, hot, value, cq, layers, code = _face_values(
            donor, r, local, policy, multi, ghosts, halo, power
        )
        active &= valid
        for k, layer in enumerate(layers, 1):
            for d, v in enumerate(layer):
                write(state.at[d], r.padded - k * r.stride, v, active)
        if not ghosts:
            publish = active & ~(policy & (r.kind == 2))
            update = active & (solid | ~policy)
            for d in range(5):
                write(state.at[d], r.padded, value[d], publish)
                # 固壁不改密度，除等温壁外还要保留总能量。
                mask = ~solid if d == 0 else (~solid | hot) if d == 4 else True
                write(core.at[d], r.node, cq[d], update & mask)
        codes[row, block] = jnp.min(jnp.where(valid, code, jnp.int32(0x7FFFFFFF)))

    def one(i, carry):
        old, state, error = carry
        p_ref = jax.new_ref(state.reshape(5, -1))
        q_ref = () if ghosts else jax.new_ref(old.reshape(5, -1))
        codes = boundary_sweep(p_ref, q_ref, table, params, policy, i)
        state = jax.freeze(p_ref).reshape(p.shape)
        new = old if ghosts else jax.freeze(q_ref).reshape(q.shape)
        by_row = codes.min(axis=1)
        bad = by_row[jnp.argmax(by_row != sentinel)] if parallel else by_row[0]
        return new, state, jnp.where(error == sentinel, bad, error)

    start = (q, p, sentinel)
    if parallel:
        q, p, error = one(jnp.int32(0), start)
    else:
        q, p, error = jax.lax.fori_loop(jnp.int32(0), jnp.int32(rows), one, start)
    return q, p, jnp.where(error == sentinel, jnp.int32(0), error)


def face_pass(q, p, faces, gas, conservative_open, multi, ghosts, halo):
    if not faces.node.shape[0]:
        return q, p, jnp.int32(0)
    if p.dtype in (jnp.float32, jnp.float64) and runtime_backend.use_mosaic():
        return sweep(q, p, faces, gas, conservative_open, multi, ghosts, halo)

    def body(carry, r):
        q, p, error = carry

        def donor(k):
            return jnp.take(p, r.padded + k * r.stride, axis=1, mode='clip')

        active, solid, hot, value, cq, layers, codes = _face_values(
            donor, r, gas, conservative_open, multi, ghosts, halo
        )
        failure = jnp.min(codes)
        error = first_error(error, jnp.where(failure == 0x7FFFFFFF, jnp.int32(0), failure))
        offsets = jnp.arange(1, halo + 1, dtype=jnp.int32)[:, None] * r.stride
        ghost = jnp.stack([jnp.stack(layer) for layer in layers], axis=1)
        p = p.at[:, jnp.where(active, r.padded - offsets, -1)].set(
            ghost, mode='drop', wrap_negative_indices=False
        )
        if not ghosts:
            write = active & ~(conservative_open & (r.kind == 2))
            p = p.at[:, jnp.where(write, r.padded, -1)].set(
                jnp.stack(value), mode='drop', wrap_negative_indices=False
            )
            old = jnp.take(q, r.node, axis=1, mode='clip')
            rho = jnp.where(solid, old[0], cq[0])
            energy = jnp.where(solid & ~hot, old[4], cq[4])
            update = active & (solid | jnp.logical_not(conservative_open))
            q = q.at[:, jnp.where(update, r.node, -1)].set(
                jnp.stack((rho, *cq[1:4], energy)), mode='drop', wrap_negative_indices=False
            )
        return (q, p, error), None

    result, _ = jax.lax.scan(body, (q.reshape(5, -1), p.reshape(5, -1), jnp.int32(0)), faces)
    return result[0].reshape(q.shape), result[1].reshape(p.shape), result[2]


def apply_nodes(q, rows, gas, increment=False, conservative_open=True):
    ids, matrix, tw, algebraic = rows
    if not ids.size:
        return q
    flat = q.reshape(5, -1)
    v = jnp.take(flat, ids, axis=1, mode='clip')
    momentum = jnp.einsum('nij,jn->in', matrix, v[1:4])
    wall_energy = gas.cv * tw * v[0] if increment else v[0] * gas.cv * tw
    value = jnp.stack((v[0], *momentum, jnp.where(tw > 0, wall_energy, v[4])))
    if increment:
        value = jnp.where(algebraic & jnp.logical_not(conservative_open), 0.0, value)
    return flat.at[:, ids].set(value, mode='drop', wrap_negative_indices=False).reshape(q.shape)


def apply_edges(p, rows):
    src, dst, matrix, constant, power, fixed, prescribed = rows
    if not src.size:
        return p, jnp.int32(0)
    flat = p.reshape(5, -1)
    v = jnp.where(prescribed, fixed, jnp.take(flat, src, axis=1, mode='clip'))
    velocity = jnp.einsum('nij,jn->in', matrix, v[1:4])
    t = jnp.where(power == 1, constant / v[4], jnp.where(power == 2, constant * v[4], v[4]))
    value = jnp.stack((jnp.where(power == 0, v[0], v[0] * v[4] / t), *velocity, t))
    error = jnp.where(
        jnp.all(physical(value) | (dst >= runtime_backend.extent(flat, 1))),
        jnp.int32(0),
        jnp.int32(32),
    )
    return flat.at[:, dst].set(value, mode='drop', wrap_negative_indices=False).reshape(
        p.shape
    ), error


@jax.jit
def convert(q, gas, indices):
    if q.dtype in (jnp.float32, jnp.float64) and runtime_backend.use_mosaic():
        return primitives(q, gas.cv, indices)
    return pad(flow_vars.primitive(q, gas), indices)


def direct_prepare(q, plan, field, gas, core=None):
    h = (plan.periodic[0].shape[0] - q.shape[-1]) // 2
    p = convert(q, gas, plan.periodic) if core is None else pad(core, plan.periodic)
    if not plan.faces.node.shape[0]:
        return q, p, jnp.int32(0)
    faces = plan.faces._replace(field=field)
    q, p, error = face_pass(q, p, faces, gas, plan.conservative, False, False, h)
    q, p, err = face_pass(q, p, faces, gas, plan.conservative, False, True, h)
    src, dst = plan.extend
    flat = p.reshape(5, -1)
    p = (
        flat.at[:, dst]
        .set(jnp.take(flat, src, axis=1, mode='clip'), mode='drop', wrap_negative_indices=False)
        .reshape(p.shape)
    )
    if plan.nodes[0].size:
        ids, matrix, tw, _ = plan.nodes
        core = p[:, h:-h, h:-h, h:-h].reshape(5, -1)
        v = jnp.take(core, ids, axis=1, mode='clip')
        u = v[1:4]
        projected = jnp.einsum('nij,jn->in', matrix, u)
        temp = jnp.where(
            tw > 0,
            tw,
            v[4] + (flow_vars.dot(u, u) - flow_vars.dot(projected, projected)) / (2 * gas.cv),
        )
        v = jnp.stack((v[0], *projected, temp))
        q = (
            q.reshape(5, -1)
            .at[:, ids]
            .set(flow_vars.conservative(v, gas), mode='drop', wrap_negative_indices=False)
            .reshape(q.shape)
        )
        core = core.at[:, ids].set(v, mode='drop', wrap_negative_indices=False)
        p = p.at[:, h:-h, h:-h, h:-h].set(core.reshape(q.shape))
        p, bad = apply_edges(p, plan.edges)
        error = first_error(error, bad)
        # 角修正后再回卷周期轴，单向物理 ghost 不被夹取。
        for i, idx in enumerate(plan.periodic):
            wrap = idx[0] != 0
            p = jnp.where(wrap, jnp.take(p, idx + h, axis=-1 - i, mode='clip'), p)
    return q, p, first_error(error, err)


# 守恒开口节点参与演化。入口给 ghost 与端点通量，等温壁施加节点约束。
def publish(a):
    return jnp.concatenate((a[:, :-1], a[:, :1]), axis=1)


def physical_boundary(p):
    return jnp.isfinite(p).all() & (p[0] > 0).all() & (p[4] > 0).all()


def prepare(q, gas, plan, inlet):
    return prepare_state(q, gas, plan, inlet, check=False)[:2]


def prepare_state(q, gas, plan, inlet, *, check=True):
    q = publish(q)
    tw = plan.wall_temperature
    wall = q[:, :, :1, :]
    rho = wall[0]
    wall = jnp.stack((rho, *([jnp.zeros_like(rho)] * 3), rho * (tw * gas.cv)))
    q = jnp.concatenate((wall, q[:, :, 1:]), axis=2)
    p = flow_vars.primitive(q, gas).at[4, :, 0].set(tw)
    # 等温壁以 Tw²/T 镜像，保持法向压力。
    inside = p[:, :, 4:0:-1]
    tg = tw * tw / inside[4]
    ghost = jnp.stack((inside[0] * inside[4] / tg, *(-inside[1:4]), tg))
    slab = jnp.concatenate((ghost, p, jnp.repeat(p[:, :, -1:], 4, axis=2)), axis=2)
    # 入口与上下物理面的角点使用边界常量 state。
    r, u, v, w, t = plan.state
    lower = jnp.stack((r * t * t / (tw * tw), -u, -v, -w, tw * tw / t))
    shape = (5, q.shape[1], 4)
    entrance = jnp.concatenate(
        (
            jnp.broadcast_to(lower[:, None, None], shape),
            inlet,
            jnp.broadcast_to(plan.state[:, None, None], shape),
        ),
        axis=2,
    )
    padded = jnp.concatenate(
        (jnp.repeat(entrance[..., None], 4, axis=-1), slab, jnp.repeat(slab[..., -1:], 4, axis=-1)),
        axis=-1,
    )
    p = jnp.take(padded, plan.periodic, axis=1, mode='clip')
    return q, p, physical_boundary(p) if check else None


# 边界刷新和缓冲区复用。
@jax.jit
def error_batch(flags):
    result = jnp.stack(flags)
    if jax.default_backend() == 'gpu':
        result = jax.device_put(result, jax.memory.Space.Host)
    return result


def verify_errors(errors):
    """按原先调用次序判首错，固定宽度避免区域数量进入编译签名。"""
    width = 8
    results = []
    for begin in range(0, len(errors), width):
        flags = tuple(v for _, v in errors[begin : begin + width])
        results.append(error_batch(flags + flags[:1] * (width - len(flags))))
    for (boundary, _), code in zip(errors, np.asarray(jax.device_get(results)).flat):
        verify(code, boundary)


@jax.jit
def initial_direct(core, plan, field, gas):
    return direct_prepare(flow_vars.conservative(core, gas), plan, field, gas, core)


@jax.jit
def check(q, p, gas):
    return jnp.all(physical(p)) & jnp.all(physical(flow_vars.primitive(q, gas)))


@jax.jit
def open_pass(q, p, faces, field, gas, conservative, first, count, indices=None, nodes=None):
    if indices is not None:
        p = convert(q, gas, indices)
        bad = check_open(p, faces._replace(field=field), gas)
        return project(q, nodes, gas), p, bad
    halo = (p.shape[-1] - q.shape[-1]) // 2
    use = (jnp.arange(faces.node.shape[0]) >= first) & (
        jnp.arange(faces.node.shape[0]) < first + count
    )
    faces = faces._replace(field=field, keep=faces.keep & use[:, None])
    return face_pass(q, p, faces, gas, conservative, True, False, halo)


@jax.jit
def ghost_pass(q, p, faces, gas, conservative, edges, checks=None):
    if checks is not None:
        p = repack(q, p, gas)
    halo = (p.shape[-1] - q.shape[-1]) // 2
    _, p, error = face_pass(q, p, faces, gas, conservative, True, True, halo)
    p, bad = apply_edges(p, edges)
    error = first_error(error, bad)
    if checks is not None:
        error = jnp.concatenate((checks, error[None]))
        if jax.default_backend() == 'gpu':
            error = jax.device_put(error, jax.memory.Space.Host)
    return p, error


@jax.jit
def project(q, nodes, gas):
    if nodes[0].size and q.dtype in (jnp.float32, jnp.float64) and runtime_backend.use_mosaic():
        return project_nodes(q, nodes, gas.cv)
    return apply_nodes(q, nodes, gas)


@jax.jit
def repack(q, p, gas):
    if q.dtype in (jnp.float32, jnp.float64) and runtime_backend.use_mosaic():
        return primitives(q, gas.cv, None, p)
    h = (p.shape[-1] - q.shape[-1]) // 2
    return p.at[:, h:-h, h:-h, h:-h].set(flow_vars.primitive(q, gas))


# 只在显式调度中复用已无其他消费者的阶段工作区。外部调用及隐式追踪仍走纯函数。
_open_owned = jax.jit(open_pass, donate_argnums=(0, 1))


_repack_owned = jax.jit(repack, donate_argnums=(1,))


_project_owned = jax.jit(project, donate_argnums=(0,))


_ghost_owned = jax.jit(ghost_pass, donate_argnums=(1,))


class LocalRoutes(NamedTuple):
    publication: object
    halo: object
    owners: object
    shell: tuple
    faces: tuple
    check: object
    metrics: tuple
    mach_ref: object
    transverse: object


def local_routes(s):
    owners = [p.self_indices() for p in s.owners]
    width = max(len(v) for v in owners)
    limit = np.prod(next(iter(s.assembly.geometry.values())).grid.shape)

    def extend(v):
        if len(v) == width:
            return v
        empty = (
            jnp.zeros((width - len(v), 2, exchanges.CHUNK), jnp.int32).at[:, 1].set(np.int32(limit))
        )
        return jnp.concatenate((v, empty))

    return LocalRoutes(
        s.publication.self_indices(),
        s.halo.self_indices(),
        jnp.stack([extend(v) for v in owners]),
        tuple(p.self_indices() for p in s.shell),
        tuple(p.self_indices() for p in s.face_plans),
        np.bool_(s.donor_checks),
        next(iter(s.metrics.values())),
        s.mach_ref,
        np.bool_(s.shock_transverse_hll),
    )


def self_exchange(v, indices, check, error):
    if not len(indices):
        return v, error

    # 所有接收点都读本轮发布前的供体，一次 gather 后再 scatter。
    si, di = (indices[:, side].reshape(-1) for side in (0, 1))
    result, ok = exchanges._copy(v, v, si, di, check)
    return result, first_error(error, jnp.where(ok, jnp.int32(0), jnp.int32(256)))


def local_refresh(q, field, plan, gas, routes):
    """多块入口只有一个物理块时，把自连接的发布和 halo 交换内联到整步。"""
    q, error = self_exchange(q, routes.publication, routes.check, jnp.int32(0))
    p, error = self_exchange(convert(q, gas, plan.periodic), routes.halo, routes.check, error)
    count = 6 if len(routes.owners) == 1 else 1

    def publish(carry, inputs):
        q, p, error = carry
        face, indices = inputs
        q, p, bad = open_pass(q, p, plan.faces, field, gas, plan.conservative, face, count)
        q, error = self_exchange(q, indices, routes.check, first_error(error, bad))
        q, error = self_exchange(q, routes.publication, routes.check, error)
        return (q, repack(q, p, gas) if count == 1 else p, error), None

    (q, p, error), _ = jax.lax.scan(
        publish, (q, p, error), (jnp.arange(len(routes.owners), dtype=jnp.int32), routes.owners)
    )
    q, error = self_exchange(project(q, plan.nodes, gas), routes.publication, routes.check, error)
    p, error = self_exchange(repack(q, p, gas), routes.halo, routes.check, error)
    p, bad = ghost_pass(q, p, plan.faces, gas, plan.conservative, plan.edges)
    for indices in routes.shell:
        p, error = self_exchange(p, indices, routes.check, error)
    return q, p, first_error(error, bad)


def verify(error, boundary=None):
    flag = int(error)
    if flag == -32:
        raise ValueError('Invalid global sensor normalization')
    if flag < 0:
        raise exchanges.InvalidStateError(f'Invalid FSP stencil/reference/flux (code {-flag})')
    if flag:
        descriptions = (
            'face normal is not finite/positive',
            'interior node is not physical',
            'pressure outlet backflow without backflow_state',
            'characteristic sound speed',
            'boundary value is not physical',
            'mirrored ghost is not physical',
            'boundary energy or momentum is not finite',
            'accepted state',
            'nonfinite donor',
        )
        reason = ', '.join(v for i, v in enumerate(descriptions) if flag & (1 << i))
        if flag >> 9:
            r = boundary.regions[(flag >> 9) - 1]
            reason = f'Boundary region {r.name} ({r.type} on {r.face}) failed: {reason}'
        raise exchanges.InvalidStateError(reason)


def bind_inlet_field(self, label, fields):
    # 参考 solver_mb.bind_inlet_field 只更新绑定。合成与回收控制器在发布后另行清戳。
    # 手动重新绑定不改已准备的同一时刻的原始场。
    if self.direct:
        return self.bc['block'].bind_inlet_field(label, fields)
    patches = [p for p in self.mesh.boundaries if p.label == label]
    if not patches:
        raise ValueError(f'No inlet patches for {label}')
    count = 0
    for p in patches:
        if p.block not in fields:
            raise ValueError(f'Missing inlet field on {p.block}')
        array = fields[p.block]
        if array.shape != (5, *(b - a for a, b in zip(p.start, p.stop))):
            raise ValueError('Inlet shape mismatch')
        for r in self.bc[p.block].regions:
            if r.face != p.face or any(
                a < lo or b > hi for a, b, lo, hi in zip(r.start, r.stop, p.start, p.stop)
            ):
                continue
            at = tuple(slice(a - lo, b - lo) for a, b, lo in zip(r.start, r.stop, p.start))
            self.bc[p.block].bind_inlet_field(r.name, array[(slice(None), *at)].reshape(5, -1))
            count += 1
    return count


def _refresh_open(self, q, time, consume):
    # 入口只写 ghost，外推写回自身。物理属主和各副本在发布后相等，
    # 投影之前没有第二次 q 写入。保留首遍原始场供未覆盖的延拓点使用。
    p, checks = {}, {}
    opening = _open_owned if consume else open_pass
    for n, b in self.bc.items():
        plan = b.plan
        q[n], p[n], checks[n] = opening(
            q[n],
            None,
            plan.faces,
            b.at_time(time),
            self.gas,
            plan.conservative,
            None,
            None,
            plan.periodic,
            plan.nodes,
        )
    q = self.publication.apply(q, consume=consume)
    # 单向镜像与棱角计划只从内区取值。最后按依赖做 halo 及外部路由，
    # 包括外部 donor 位于 halo 目的时不可合并的两跳。
    for n, b in self.bc.items():
        plan = b.plan
        p[n], checks[n] = _ghost_owned(
            q[n], p[n], plan.faces, self.gas, plan.conservative, plan.edges, checks[n]
        )
    for route in self.shell:
        p = route.apply(p, consume=True)
    # 各块的错误码随 ghost 一同提交回读，仍按物理面次序处理。
    errors = tuple(map(np.asarray, checks.values()))
    if self.merged:
        for b, flags in zip(self.bc.values(), errors):
            for flag in flags[:-1]:
                verify(flag, b)
    else:
        for row in zip(*(flags[:-1] for flags in errors)):
            for b, flag in zip(self.bc.values(), row):
                verify(flag, b)
    for b, flags in zip(self.bc.values(), errors):
        verify(flags[-1], b)
    self.q, self.p = q, p


def refresh(self, time, *, report=None, consume=False):
    if self.stamp == time:
        return
    self.loaded_properties = None

    q = self.exchange(self.publication, self.q, consume)
    if report is None and self.conservative_open and not self.donor_checks:
        return _refresh_open(self, q, time, consume)
    # 第一遍开口只读内区，镜像和棱角的供体也都在内区。shell 的第一跳
    # 已包含 halo。仅在中间供体也需要检查时保留两次额外的发布。
    check_halo = report is not None or self.donor_checks
    p = {n: convert(v, self.gas, self.bc[n].plan.periodic) for n, v in q.items()}
    if check_halo:
        p = self.exchange(self.halo, p, consume=True)
    owned = report is None and consume
    pack_core = _repack_owned if report is None else repack
    opening = _open_owned if owned else open_pass
    projection = _project_owned if owned else project
    ghost = _ghost_owned if report is None else ghost_pass
    if report is None:
        fields = {n: b.plan.faces.field for n, b in self.bc.items()}
        for face in range(6):
            for n, b in self.bc.items():
                fields[n] = b.at_time(time, face=face, values=fields[n])
    else:
        fields = {n: b.field for n, b in self.bc.items()}
    errors = []
    for i, owners in enumerate(self.owners):
        bounds = (
            self._open_ranges[i]
            if report is None
            else (np.int32(i), np.int32(6 if self.merged else 1))
        )
        start = len(errors)
        for n, b in self.bc.items():
            if not self.merged and not any(
                r.face_index == i and r.type not in ('wall', 'slip', 'symmetry') for r in b.regions
            ):
                continue
            plan = b.plan
            q[n], p[n], bad = opening(
                q[n],
                p[n],
                plan.faces,
                fields[n],
                self.gas,
                plan.conservative,
                *bounds,
            )
            errors.append((b, bad))
        # 本轮无开口写入也无物理属主路由时，q 仍是上次发布后的快照。
        if len(errors) == start and not owners:
            continue
        q = self.exchange(owners, q, owned)
        q = self.exchange(self.publication, q, owned)
        # 最后一次发布之后直接投影，随后统一换算受影响的边界节点。
        if i + 1 < len(self.owners):
            p = {n: pack_core(q[n], v, self.gas) for n, v in p.items()}
    q = self.exchange(
        self.publication,
        {n: projection(v, self.bc[n].plan.nodes, self.gas) for n, v in q.items()},
        owned,
    )
    p = {n: pack_core(q[n], v, self.gas) for n, v in p.items()}
    if check_halo:
        p = self.exchange(self.halo, p, consume=True)
    for n, b in self.bc.items():
        plan = b.plan
        p[n], bad = ghost(q[n], p[n], plan.faces, self.gas, plan.conservative, plan.edges)
        errors.append((b, bad))
    for route in self.shell:
        p = self.exchange(route, p, consume=True)
    if report is None:
        verify_errors(errors)
    else:
        for boundary, flag in errors:
            report(flag, boundary)
    self.q, self.p = q, p


to_q = jax.jit(flow_vars.conservative)


prepare_direct = jax.jit(direct_prepare)


# 单块边界与多块候选场的准备。


def apply_boundary(self, q, *, time=None):
    """直接单块用当前原始场更新边界，返回同步后的守恒场。"""
    b = self.bc['block']
    t = self.time if time is None else time
    core = self.p['block'][(slice(None), *b.grid.interior)]
    candidate, p, error = prepare_direct(q, b.plan, b.at_time(t), self.gas, core)
    verify(error, b)
    self.p['block'] = p
    self.loaded_properties = None
    if q is self.q['block']:
        self.q['block'] = candidate
    return candidate


def prepare_into(self, q, *, time=None):
    value = self.time if time is None else time
    if self.direct:
        b = self.bc['block']
        candidate, p, error = prepare_direct(q['block'], b.plan, b.at_time(value), self.gas)
        verify(error, b)
        self.p = {'block': p}
        self.loaded_properties = None
        return {'block': candidate}
    self.q = dict(q)
    self.stamp = None
    refresh(self, value)
    self.stamp = value
    return self.q
