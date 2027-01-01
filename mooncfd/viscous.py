"""黏性离散、梯度、应力与热通量。"""

from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from . import backend as runtime_backend
from . import bc as boundary_ops
from . import bc_plan
from . import grid as mesh_grid
from . import variables as flow_vars


# 单块黏性度量。
def viscous_geometry(xyz, spacing, dtype):
    # 几何权威坐标先上传，再以设备场精度组装黏性几何。
    coords = xyz.astype(dtype, copy=False)
    deriv = [
        np.moveaxis(
            derivative_line(mesh_grid.core_line(coords, i), h, i != 2, np), -1, 3 - i
        ).astype(float)
        for i, h in enumerate(spacing)
    ]
    area, jac = mesh_grid.metrics(deriv)
    # 八阶 Lagrange 外推，在物理面外建立四层对称张量。
    offsets = -np.arange(1, 5, dtype=float)
    coeff = np.ones((4, 8))
    for k in range(1, 9):
        for j in range(9):
            if j != k:
                coeff[:, k - 1] *= (offsets - j) / (k - j)
    return mesh_grid.ViscousGeometry(
        area.astype(dtype),
        jac.astype(dtype),
        mesh_grid.curl_area(coords, spacing),
        coeff.astype(dtype),
    )


# CD8 物理端闭合、Newton 应力与 Fourier 热传导。
def derivative_line(row, h, closed, xp):
    n = row.shape[-1] - 8

    def diff(k):
        return row[..., 4 + k : 4 + k + n] - row[..., 4 - k : 4 - k + n]

    cd8 = (672 * diff(1) - 168 * diff(2) + 32 * diff(3) - 3 * diff(4)) / 840 / h
    if not closed:
        return cd8

    def edge(a, sign):
        f = [a[..., j] for j in range(7)]
        return xp.stack(
            (
                sign * (f[1] - f[0]) / h,
                sign * (f[2] - f[0]) * 0.5 / h,
                (
                    (sign * f[0] - 8 * sign * f[1] + 8 * sign * f[3] - sign * f[4]) / (12 * h)
                    if sign == 1
                    else (f[4] - 8 * f[3] + 8 * f[1] - f[0]) / (12 * h)
                ),
                sign * (f[6] - f[0] - 9 * (f[5] - f[1]) + 45 * (f[4] - f[2])) / (60 * h),
            ),
            axis=-1,
        )

    core = row[..., 4:-4]
    return xp.concatenate(
        (edge(core, 1), cd8[..., 4:-4], edge(core[..., ::-1], -1)[..., ::-1]), axis=-1
    )


def logical(p, spacing):
    return jnp.stack(
        [
            jnp.moveaxis(
                derivative_line(flow_vars.line(p[1:5], i), spacing[i], i != 2, jnp), -1, -1 - i
            )
            for i in range(3)
        ],
        axis=1,
    )


def physical(d, geom):
    return sum(d[:, i, None] * geom.area[i] for i in range(3)) / geom.jacobian


def constitutive(p, d, mu, gas):
    (ux, uy, uz), (vx, vy, vz), (wx, wy, wz), grad_t = d
    trace = (2 / 3) * (ux + vy + wz)
    stress = mu * jnp.stack(
        (2 * ux - trace, uy + vx, uz + wx, 2 * vy - trace, vz + wy, 2 * wz - trace)
    )
    xx, xy, xz, yy, yz, zz = stress
    u, v, w = p[1:4]
    heat = (mu * gas.heat) * grad_t
    energy = heat + jnp.stack(
        (u * xx + v * xy + w * xz, u * xy + v * yy + w * yz, u * xz + v * yz + w * zz)
    )
    return stress, energy, heat


def extrapolate(row, coefficients):
    delta = row[..., 1 : 1 + coefficients.shape[-1]] - row[..., :1]
    return row[..., :1] + jnp.sum(coefficients * delta[..., None, :], axis=-1)


# 各笛卡尔方向的动量和能量通量。交换只需六个独立应力和三个能量分量。
_ROWS = ((0, 1, 2, 6), (1, 3, 4, 7), (2, 4, 5, 8))
_CHANNELS = tuple(k for row in _ROWS for k in row)
_COMPACT = tuple(_CHANNELS.index(k) for k in range(9))


def _stress_tensor(stress, energy):
    t = tuple(stress)
    return jnp.stack([jnp.stack((t[i], t[j], t[k], energy[e - 6])) for i, j, k, e in _ROWS])


def _projections(stress, energy, vg, plan):
    tensor = _stress_tensor(stress, energy)
    for axis in range(3):
        row = jnp.moveaxis(tensor, -1 - axis, -1)
        if axis == 2:
            row = jnp.take(row, plan.periodic, axis=-1, mode='clip')
        else:
            row = jnp.concatenate(
                (
                    extrapolate(row, vg.extrapolation)[..., ::-1],
                    row,
                    extrapolate(row[..., ::-1], vg.extrapolation),
                ),
                axis=-1,
            )
        area = flow_vars.line(vg.curl[axis], axis)
        yield sum(row[i] * area[i] for i in range(3))


def divergence(stress, energy, geo, vg, plan):
    rhs = jnp.zeros_like(stress[:4])
    for axis, projected in enumerate(_projections(stress, energy, vg, plan)):
        n = projected.shape[-1] - 7
        face = sum(
            (w / 840) * projected[..., k : k + n]
            for k, w in enumerate((-3, 29, -139, 533, 533, -139, 29, -3))
        )
        rhs = rhs + geo.inverse * jnp.moveaxis(jnp.diff(face), -1, -1 - axis) / geo.spacing[axis]
    return rhs


def viscous_rhs(p, geo, vg, gas, plan, mu=None):
    # 显式传入黏度时沿用给定的场。单块 GPU 核在内部按气体参数计算黏度。
    if mu is None:
        if runtime_backend.use_mosaic():
            return _periodic_viscous(p, geo, vg, gas, plan)
        mu = flow_vars.properties(p[:, 4:-4, 4:-4, 4:-4], gas)[2]
    grad = physical(logical(p, geo.spacing), vg)
    stress, energy, _ = constitutive(p[:, 4:-4, 4:-4, 4:-4], grad, mu, gas)
    return divergence(stress, energy, geo, vg, plan)


def surface_index(coords, shape, xp):
    """按 z 面、去 z 边的 y 面、去 z/y 边的 x 面排列。内部点映射到安全槽位。"""
    z, y, x = coords
    nz, ny, nx = shape
    iz = (z != 0).astype(xp.int32) * (ny * nx) + y * nx + x
    iy = (y != 0).astype(xp.int32) * ((nz - 2) * nx) + (z - 1) * nx + x
    ix = (x != 0).astype(xp.int32) * ((nz - 2) * (ny - 2)) + (z - 1) * (ny - 2) + (y - 1)
    return xp.where(
        (z == 0) | (z == nz - 1),
        iz,
        2 * ny * nx + xp.where((y == 0) | (y == ny - 1), iy, 2 * (nz - 2) * nx + ix),
    )


def wall_samples(stress, energy, grad, viscosity, vg, indices, wall):
    """壁面仅采集沿法向的八点模板，不展开两套全场应力。"""
    stencil, node, free, side = wall
    h, degree = vg.extrapolation.shape
    if h < 3 or not runtime_backend.use_mosaic():
        return sample_tensor(pack_tensor(stress, energy, grad, viscosity, vg, indices, h), stencil)
    _, ny, nx = viscosity.shape
    sy, sx = ny + 2 * h, nx + 2 * h
    z, y, x = node // (ny * nx), node // nx % ny, node % nx
    step = free - node
    mask = False
    for a, (stride, line) in enumerate(zip((1, nx, nx * ny), (z * ny + y, z * nx + x, y * nx + x))):
        for k in range(2):
            flags = vg.closed[2 * a + k].reshape(-1)
            mask |= (step == (1 - 2 * k) * stride) & jnp.take(flags, line, mode='clip')
    px, py, pz = (
        jnp.take(v, i, mode='clip')
        for v, i in zip(indices, (stencil % sx, stencil // sx % sy, stencil // (sx * sy)))
    )
    source = (pz * ny + py) * nx + px
    k = jnp.arange(8, dtype=jnp.int32)
    depth = jnp.where(step[:, None] < 0, 4 - k, k - 3)
    inward = node[:, None] + step[:, None] * jnp.arange(degree + 1, dtype=jnp.int32)

    def samples(data):
        row = data.reshape(len(data), -1)
        values = jnp.take(row, source, axis=1, mode='clip')
        normal = jnp.take(row, inward, axis=1, mode='clip')
        extra = extrapolate(normal, vg.extrapolation)
        layer = jnp.broadcast_to(jnp.maximum(-depth - 1, 0), values.shape)
        return jnp.where(
            mask[:, None] & (depth < 0), jnp.take_along_axis(extra, layer, axis=-1), values
        )

    values = jnp.concatenate((samples(stress), samples(energy)))
    fields = None
    if vg.edges:
        pair = jnp.stack((jnp.where(side > 0, free, node), jnp.where(side > 0, node, free)), axis=1)
        fields = jnp.concatenate(
            (
                jnp.take(grad.reshape(12, -1), pair, axis=1, mode='clip'),
                jnp.take(viscosity.reshape(1, -1), pair, axis=1, mode='clip'),
            )
        )
    return values, fields


def sample_tensor(tensor, stencil):
    values = jnp.take(tensor[:9].reshape(9, -1), stencil, axis=1, mode='clip')
    fields = None
    if tensor.shape[0] == 22:
        fields = jnp.take(tensor[9:].reshape(13, -1), stencil[:, 3:5], axis=1, mode='clip')
    return values, fields


def face_weights(scheme):
    """节点导数系数 -> 对应的面插值权重（D f_i = H f_(i+1/2) - H f_(i-1/2)）。"""

    order = int(scheme[2:])
    offsets, formula = mesh_grid._CD_COEFFICIENTS[order]
    radius = order // 2
    weights = np.zeros(9)
    for index, offset in enumerate(offsets):
        samples = [0.0] * len(offsets)
        samples[index] = 1.0
        weights[offset + 4] = formula(*samples)
    result = -np.cumsum(weights)[:8]
    # 最后一个导数系数后的舍入不应扩大支撑
    result[: 4 - radius] = 0.0
    result[4 + radius :] = 0.0
    result = 0.5 * (result + result[::-1])
    return result


def constraint_nodes(grid, regions):
    """返回（受绝热/对称约束的边界节点 id，入射零热流逻辑轴位掩码）。"""

    rows, axes = [], []
    for region in regions:
        insulated = region.type in ('symmetry', 'slip') or (
            region.type == 'wall' and region.parameters['temperature'] <= 0.0
        )
        if not insulated:
            continue
        at = bc_plan.face_slice(grid, region, padded=False)[1:]
        coordinates = np.meshgrid(
            *(np.arange(v.start, v.stop) if isinstance(v, slice) else np.array([v]) for v in at),
            indexing='ij',
        )
        ids = np.ravel_multi_index(tuple(coordinates), grid.shape).ravel()
        rows.append(ids)
        axes.append(np.full(ids.size, 1 << region.axis, dtype=np.int8))
    if not rows:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int8)
    nodes, inverse = np.unique(np.concatenate(rows), return_inverse=True)
    flags = np.zeros(nodes.size, dtype=np.int8)
    np.bitwise_or.at(flags, inverse, np.concatenate(axes))
    return nodes, flags


def logical_projectors(metric, flags, normals=None):
    """联立求解入射约束 grad(T).A_axis = 0，保留无约束的逻辑导数。"""
    gram = metric @ (metric if normals is None else normals).swapaxes(1, 2)
    gram = gram.swapaxes(1, 2)
    result = np.broadcast_to(np.eye(3), gram.shape).copy()
    for flag in np.unique(flags):
        use = np.flatnonzero(flags == flag)
        fixed = np.array([a for a in range(3) if flag & (1 << a)])
        free = np.array([a for a in range(3) if not flag & (1 << a)], dtype=int)
        result[np.ix_(use, fixed, np.arange(3))] = 0.0
        if free.size:
            result[np.ix_(use, fixed, free)] = -np.linalg.solve(
                gram[np.ix_(use, fixed, fixed)], gram[np.ix_(use, fixed, free)]
            )
    return result


class ZYXEdge(NamedTuple):
    delta: object
    area: object


class ViscousPlan(NamedTuple):
    area: object
    jacobian: object
    curl: object
    weights: tuple
    thermal: tuple
    closed: tuple
    extrapolation: object
    order: object
    edges: tuple


def _periodic_viscous(p, geo, vg, gas, plan):
    """回收单块的 x、y 端使用一阶闭合，z 周期。沿用专用几何和 CD8 面权重。"""
    shape = geo.inverse.shape
    h = vg.extrapolation.shape[0]
    closed, weights = [], []
    for d in (2, 1, 0):
        closed.extend((jnp.full(shape[:d] + shape[d + 1 :], d != 0),) * 2)
        weights.append(
            jnp.broadcast_to(jnp.asarray(mesh_grid.FACE[:, None], p.dtype), (8, shape[d] + 1))
        )
    indices = tuple(
        jnp.clip(jnp.arange(-h, n + h, dtype=jnp.int32), 0, n - 1) for n in shape[:0:-1]
    ) + (plan.periodic,)
    data = ViscousPlan(
        vg.area,
        vg.jacobian,
        vg.curl,
        tuple(weights),
        (),
        tuple(closed),
        vg.extrapolation,
        jnp.int32(1),
        (),
    )
    from . import viscous_gpu

    core = viscous_gpu.nodes(p, geo, data, gas, periodic=True)
    tensor = viscous_gpu.extend(core, data, indices)
    # 保持先累加三个方向的黏性项、再与无黏项相加的次序。
    return viscous_gpu.accumulate(jnp.zeros((5, *shape), p.dtype), tensor, geo, data, _ROWS)[1:]


def viscous_plan(geo, bc, name, regions, order, scheme='CD8'):
    return boundary_ops.device(
        viscous_tables(geo, bc, name, regions, order, scheme), geo.data.dtype
    )


def viscous_tables(geo, bc, name, regions, order, scheme='CD8'):
    """上传前的黏性几何，壁面模型可在本块装配时直接抽取壁柱模板。"""
    g = geo.grid
    dtype = geo.data.dtype
    degree = int(scheme[2:])
    width = degree // 2 if degree < 6 else 4
    if geo.conservative is None:
        xyz = geo.coordinate_authority
        corners = ((False, False),) * 3
    else:
        xyz = geo.conservative.authority
        corners = geo.conservative.corner_closure
    xyz = xyz.astype(dtype, copy=False)
    spacing = geo.spacing
    multi = hasattr(bc, 'mesh')
    closed = []
    deriv = []
    for i in range(3):
        dim = 2 - i
        shape = tuple(v for d, v in enumerate(g.shape) if d != dim)
        flags = [
            bc.closure_masks[name, f] if multi else np.full(shape, not geo.periodic[i])
            for f in mesh_grid.FACES[2 * i : 2 * i + 2]
        ]
        closed.extend(flags)
        base = np.empty((3, *g.shape))
        end = np.empty_like(base)
        mesh_grid.derivative_numpy(xyz, base, g, i, scheme=scheme, spacing=spacing[i])
        mesh_grid.derivative_numpy(
            xyz, end, g, i, scheme=scheme, spacing=spacing[i], closure=(order, order)
        )
        line = np.moveaxis(base, 3 - i, -1)
        boundary = np.moveaxis(end, 3 - i, -1)
        for mask, sl in zip(flags, (slice(width), slice(-width, None))):
            np.copyto(line[..., sl], boundary[..., sl], where=mask[..., None])
        deriv.append(base)
    del end, boundary, line
    area, jac = mesh_grid.metrics(deriv)
    del deriv, base
    weights = face_weights(scheme)
    curl = mesh_grid.curl_areas(xyz, g, spacing, corners, weights)
    faces = tuple(
        mesh_grid.face_coefficients(g.shape[2 - i], corners[i], weights) for i in range(3)
    )
    ids, flags = constraint_nodes(g, regions)
    normals = area if multi else geo.area_vectors[(slice(None), slice(None), *g.interior)]

    def at(a):
        return a.reshape(3, 3, -1)[:, :, ids].transpose(2, 0, 1).astype(dtype)

    # 固定六面表的槽位可从坐标直接求得。棱和角只保留一次联立投影。
    thermal = (
        np.full(boundary_ops.surface_size(g), 2**31 - 1, np.int32),
        np.zeros((boundary_ops.surface_size(g), 3, 3), dtype),
    )
    slots = surface_index(np.unravel_index(ids, g.shape), g.shape, np)
    thermal[0][slots] = ids
    thermal[1][slots] = logical_projectors(at(area), flags, at(normals))
    coeff = np.ones((g.halo, degree))
    for k in range(1, degree + 1):
        for m in range(degree + 1):
            if m != k:
                coeff[:, k - 1] *= (-np.arange(1, g.halo + 1) - m) / (k - m)
    edges = []
    if degree == 2:
        for i in range(3):

            def samples(v):
                key = list(g.interior)
                key[2 - i] = slice(g.halo - 1, g.halo + g.shape[2 - i] + 1)
                return np.moveaxis(v[(slice(None), *key)], -1 - i, -1).astype(dtype)

            delta = np.diff(samples(xyz), axis=-1)
            a = samples(curl[i])
            a = 0.5 * (a[..., :-1] + a[..., 1:])
            ad = (a * delta).sum(axis=0)
            for side, (k, l) in enumerate(((0, 1), (-1, -2))):
                ad[..., k] = np.where(closed[2 * i + side], ad[..., l], ad[..., k])
            if not (np.isfinite(ad) & (ad > 0)).all():
                raise ValueError(
                    'CD2 viscous correction requires positive finite face-area dot edge'
                )
            edges.append((delta, a))
    return ViscousPlan(area, jac, curl, faces, thermal, tuple(closed), coeff, order, tuple(edges))


def derivative(p, vg, spacing, i):
    return logical_derivative(
        p[1:],
        vg.closed,
        vg.extrapolation.shape[1],
        vg.order,
        spacing,
        i,
        fused=p.dtype == jnp.float64,
    )


def logical_derivative(values, masks, degree, order, spacing, i, *, fused=False):
    row = flow_vars.line(values, i)
    h = spacing[i]
    offsets, formula = mesh_grid._CD_COEFFICIENTS[degree]
    n = row.shape[-1] - 8
    samples = tuple(row[..., 4 + k : 4 + k + n] for k in offsets)
    if degree == 4:
        # 生成树 CD4 的 __fdiv_rn。常量倒数相乘的一位差可改变 Pope 修正的近消三重积。
        divisor = jax.lax.optimization_barrier(jnp.asarray(12, dtype=row.dtype))
    if fused:
        # 保留原双精度中心差分的乘加顺序及整条线共享的缩放。
        weights, denominator = {
            2: ((1,), 2),
            4: ((8, -1), 12),
            6: ((45, -9, 1), 60),
            8: ((672, -168, 32, -3), 840),
        }[degree]
        mid = len(weights)
        numerator = weights[0] * (samples[mid] - samples[mid - 1])
        for k, weight in enumerate(weights[1:], 1):
            numerator = flow_vars.fma64(weight, samples[mid + k] - samples[mid - k - 1], numerator)
        central = numerator * ((1.0 / denominator) / h)
    elif degree == 4:
        m2, m1, p1, p2 = samples
        central = (8 * (p1 - m1) - (p2 - m2)) / divisor / h
    else:
        central = formula(*samples) / h
    if degree <= 4:
        width = degree // 2
        ends = []
        for side, values in enumerate((row[..., 4:-4], row[..., 4:-4][..., ::-1])):
            a, b, c = (values[..., j] - values[..., 0] for j in range(1, 4))
            if degree == 2:
                part = (4 * a - b)[..., None] / 2
            else:
                d = values[..., 4] - values[..., 0]
                part = jnp.stack(
                    (
                        (48 * a - 36 * b + 16 * c - 3 * d) / divisor,
                        (
                            -3 * (values[..., 0] - values[..., 1])
                            + 18 * (values[..., 2] - values[..., 1])
                            - 6 * (values[..., 3] - values[..., 1])
                            + (values[..., 4] - values[..., 1])
                        )
                        / divisor,
                    ),
                    axis=-1,
                )
            part = (-part[..., ::-1] if side else part) / h
            ends.append(
                jnp.where(
                    masks[2 * i + side][..., None],
                    part,
                    central[..., -width:] if side else central[..., :width],
                )
            )
        return jnp.moveaxis(
            jnp.concatenate((ends[0], central[..., width:-width], ends[1]), axis=-1), -1, -1 - i
        )
    boundary = derivative_line(row, h, True, jnp)
    ends = []
    for side, a in enumerate((row[..., 4:-4], row[..., 4:-4][..., ::-1])):
        sign = 1 - 2 * side
        second = sign * 0.5 * (4 * (a[..., 1] - a[..., 0]) - (a[..., 2] - a[..., 0])) / h
        end_order = order[side] if isinstance(order, tuple) else order
        closed = jnp.where(end_order == 2, second, boundary[..., -1 if side else 0])
        part = (
            jnp.concatenate((boundary[..., -4:-1], closed[..., None]), axis=-1)
            if side
            else jnp.concatenate((closed[..., None], boundary[..., 1:4]), axis=-1)
        )
        ends.append(
            jnp.where(
                masks[2 * i + side][..., None],
                part,
                central[..., -4:] if side else central[..., :4],
            )
        )
    if n == 7:
        # 两端的第 4 点重合。任一端闭合时都在这一点用 CD6。
        center = jnp.where(masks[2 * i], ends[0][..., 3], ends[1][..., 0])
        combined = jnp.concatenate((ends[0][..., :3], center[..., None], ends[1][..., 1:]), axis=-1)
    else:
        combined = jnp.concatenate((ends[0], central[..., 4:-4], ends[1]), axis=-1)
    return jnp.moveaxis(combined, -1, -1 - i)


def physical_gradients(p, geo, vg):
    if runtime_backend.use_mosaic():
        from . import viscous_gpu

        return viscous_gpu.nodes(p, geo, vg)
    h = (p.shape[-1] - geo.inverse.shape[-1]) // 2
    d = jnp.stack([derivative(flow_vars.trim(p, h), vg, geo.spacing, i) for i in range(3)], axis=1)
    if vg.thermal and vg.thermal[0].size:
        ids, matrix = vg.thermal
        temp = d[3].reshape(3, -1)
        vals = jnp.einsum('nij,jn->in', matrix, jnp.take(temp, ids, axis=1, mode='clip'))
        d = d.at[3].set(
            temp.at[:, ids].set(vals, mode='drop', wrap_negative_indices=False).reshape(d[3].shape)
        )
    if d.dtype == jnp.float64:
        return sum(d[:, i, None] * vg.area[i] for i in range(3)) * (1 / vg.jacobian)
    return physical(d, vg)


@partial(jax.jit, static_argnames=('compact',))
def tensor(p, geo, vg, gas, indices, compact=False):
    h = (p.shape[-1] - geo.inverse.shape[-1]) // 2
    if runtime_backend.use_mosaic():
        from . import viscous_gpu

        core = viscous_gpu.nodes(p, geo, vg, gas)
        padded = viscous_gpu.extend(core, vg, indices)
        return padded if compact else expand_tensor(padded, vg)
    core = p[:, h:-h, h:-h, h:-h]
    grad = physical_gradients(p, geo, vg)
    mu = flow_vars.properties(core, gas)[2]
    stress, energy, _ = constitutive(core, grad, mu, gas)
    return pack_tensor(stress, energy, grad, mu, vg, indices, h, compact=compact)


def pack_tensor(
    stress, energy, grad, viscosity, vg, indices, h, conductivity=None, *, compact=True
):
    """分子和模型应力使用相同的张量延拓、界面交换与 CD2 邻面修正。"""
    if compact and runtime_backend.use_mosaic():
        from . import viscous_gpu

        core = viscous_gpu.pack(stress, energy, grad, viscosity, conductivity, h, bool(vg.edges))
        return viscous_gpu.extend(core, vg, indices)
    # 非紧凑的模型诊断沿用各轴索引映射，包含周期重合端点。
    data = _stress_tensor(stress, energy)
    padded = boundary_ops.pad(data, indices)
    for axis in range(3):
        row = jnp.moveaxis(data, -1 - axis, -1)
        for side, values in enumerate((row, row[..., ::-1])):
            extra = extrapolate(values, vg.extrapolation)
            at = [slice(None), slice(None)] + [slice(h, -h)] * 3
            at[-1 - axis] = slice(-h, None) if side else slice(h)
            ext = jnp.moveaxis(extra if side else extra[..., ::-1], -1, -1 - axis)
            mask = jnp.expand_dims(vg.closed[2 * axis + side], 2 - axis)
            starts = [0, 0, h, h, h]
            starts[-1 - axis] = padded.shape[-1 - axis] - h if side else 0
            padded = jax.lax.dynamic_update_slice(
                padded,
                jnp.where(mask, ext, padded[tuple(at)]),
                starts,
                allow_negative_indices=False,
            )
    if vg.edges:
        packed = jnp.concatenate((grad.reshape(12, *viscosity.shape), viscosity[None]))
        if conductivity is not None:
            packed = jnp.concatenate((packed, conductivity[None]))
        padded = jnp.concatenate(
            (padded.reshape(12, *padded.shape[-3:]), boundary_ops.pad(packed, indices)), axis=0
        )
    if compact:
        return compact_tensor(padded)
    return padded


@jax.jit
def add_viscous(rhs, tensor, geo, vg, p=None, gas=None):
    compact = tensor.ndim == 4 and tensor.shape[0] in (9, 22, 23)
    if runtime_backend.use_mosaic():
        from . import viscous_gpu

        if not compact:
            tensor = compact_tensor(tensor)
        rhs = viscous_gpu.accumulate(rhs, tensor, geo, vg, _ROWS)
        if not vg.edges:
            return rhs
        return _correct(rhs, tensor[9:], geo, vg, p, gas)
    if compact:
        tensor = expand_tensor(tensor, vg)
    h = (tensor.shape[-1] - rhs.shape[-1]) // 2
    if vg.edges:
        packed = tensor[12:]
        tensor = tensor[:12].reshape((3, 4, *tensor.shape[1:]))
    # 按 x、y、z 顺序逐次累加。
    result = rhs[1:]
    radius = vg.extrapolation.shape[1] // 2
    for i in range(3):
        row = flow_vars.line(flow_vars.trim(tensor, h), i)
        area = flow_vars.line(flow_vars.trim(vg.curl[i], h), i)
        projected = sum(row[m] * area[m] for m in range(3))
        n = projected.shape[-1] - 7
        face = 0
        for k in range(4 - radius, 4 + radius):
            w, v = vg.weights[i][k], projected[..., k : k + n]
            face = flow_vars.fma64(w, v, face) if rhs.dtype == jnp.float64 else w * v + face
        result += geo.inverse * jnp.moveaxis(jnp.diff(face), -1, -1 - i) / geo.spacing[i]
    rhs = jnp.concatenate((rhs[:1], result))
    return _correct(rhs, packed, geo, vg, p, gas) if vg.edges else rhs


def _correct(rhs, packed, geo, vg, p, gas):
    """CD2 面修正。常规逐行几何和分布式 ZYX 几何共用计算顺序。"""
    h = vg.extrapolation.shape[0]
    result = rhs[1:]
    thermal = []
    for i, edge in enumerate(vg.edges):
        delta, area = edge
        natural = isinstance(edge, ZYXEdge)
        axis = -1 - i if natural else -1

        def along(v, start, end):
            return jax.lax.slice_in_dim(v, start, end, axis=axis % v.ndim)

        if natural:
            at = [slice(h, -h)] * 3
            at[axis] = slice(h - 1, h + rhs.shape[axis] + 1)
            state = p[(slice(1, None), *at)]
            fields = packed[(slice(None), *at)]
        else:
            state = flow_vars.line(flow_vars.trim(p, h), i)[1:, ..., 3:-3]
            fields = flow_vars.line(flow_vars.trim(packed, h), i)[..., 3:-3]
        avg = 0.5 * (along(fields, 0, -1) + along(fields, 1, None))
        gradient = avg[:12].reshape(4, 3, *avg.shape[1:])
        error = jnp.diff(state, axis=axis)
        for j in range(3):
            error -= gradient[:, j] * delta[j]
        aa, ad = flow_vars.dot(area, area), flow_vars.dot(area, delta)
        mom = avg[12] * (aa * error[:3] + area * flow_vars.dot(error, area) / 3) / ad
        work = flow_vars.dot(0.5 * (along(state[:3], 0, -1) + along(state[:3], 1, None)), mom)
        conduction = avg[13] if avg.shape[0] == 14 else gas.heat * avg[12]
        heat = conduction * error[3] * aa / ad

        # 三轴动量修正和功都算完后，按轴累加传热。
        def divergence(correction):
            low = jnp.where(
                jnp.expand_dims(vg.closed[2 * i], axis),
                -along(correction, 1, 2),
                along(correction, 0, 1),
            )
            high = jnp.where(
                jnp.expand_dims(vg.closed[2 * i + 1], axis),
                -along(correction, -2, -1),
                along(correction, -1, None),
            )
            faces = jnp.concatenate((low, along(correction, 1, -1), high), axis=axis)
            diff = jnp.moveaxis(jnp.diff(faces, axis=axis), axis, -1 - i)
            return geo.inverse * diff / geo.spacing[i]

        result += divergence(jnp.stack((*mom, work)))
        thermal.append(divergence(heat[None])[0])
    energy = result[3]
    for term in thermal:
        energy += term
    result = jnp.stack((*result[:3], energy))
    return jnp.concatenate((rhs[:1], result))


# 黏性散度的原地累加。


add_viscous_owned = jax.jit(add_viscous, donate_argnums=(0,))


# 对称应力的存储与还原。
def compact_tensor(t):
    """交换六个独立应力、三个能量通量及 CD2 的梯度、黏度和可选热导率。"""
    t = t.reshape(-1, *t.shape[-3:])
    return jnp.stack([t[k] for k in (*_COMPACT, *range(12, len(t)))])


def stress_rows(t):
    """把已选取的六个独立应力和三个能量通量排成三个方向的四分量。"""
    return jnp.stack([t[k] for k in _CHANNELS]).reshape(3, 4, *t.shape[1:])


def expand_tensor(t, vg):
    full = stress_rows(t)
    if vg.edges:
        return jnp.concatenate((full.reshape(12, *t.shape[1:]), t[9:]))
    return full
