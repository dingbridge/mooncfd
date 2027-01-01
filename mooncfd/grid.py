"""网格与度量、拓扑关系、坐标延拓和网格输入。"""

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any, NamedTuple

import numpy as np


# 网格与边界计划中的设备数组。
class DeviceGeometry(NamedTuple):
    area: Any
    inverse: Any
    jacobian: Any
    spacing: Any


class BoundaryPlan(NamedTuple):
    wall_temperature: Any
    state: Any
    periodic: Any
    recycle: Any


class ViscousGeometry(NamedTuple):
    area: Any
    jacobian: Any
    curl: Any
    extrapolation: Any


# 网格尺寸与存储布局。


# 网格与物理
@dataclass
class Grid:
    nx: int
    ny: int
    nz: int
    halo: int = 4

    def __post_init__(self):
        self.nx, self.ny, self.nz, self.halo = (
            int(v) for v in (self.nx, self.ny, self.nz, self.halo)
        )

    @property
    def shape(self):
        """(nz, ny, nx)，存储顺序 z 最慢、x 最快。"""
        return (self.nz, self.ny, self.nx)

    @property
    def conservative_shape(self):
        return (5, *self.shape)

    @property
    def padded_shape(self):
        return tuple(n + 2 * self.halo for n in self.shape)

    @property
    def primitive_shape(self):
        return (5, *self.padded_shape)

    @property
    def interior(self):
        return tuple(slice(self.halo, self.halo + n) for n in self.shape)

    @property
    def spacing(self):
        return (1.0 / (self.nx - 1), 1.0 / (self.ny - 1), 1.0 / (self.nz - 1))


# 主机坐标、CD6 物理度量、角闭合和守恒 CD8 curl。检查在上传设备之前进行。


_CD_COEFFICIENTS = {
    2: ((-1, 1), lambda m1, p1: (p1 - m1) / 2),
    4: ((-2, -1, 1, 2), lambda m2, m1, p1, p2: (8 * (p1 - m1) - (p2 - m2)) / 12),
    6: (
        (-3, -2, -1, 1, 2, 3),
        lambda m3, m2, m1, p1, p2, p3: (45 * (p1 - m1) - 9 * (p2 - m2) + (p3 - m3)) / 60,
    ),
    8: (
        (-4, -3, -2, -1, 1, 2, 3, 4),
        lambda m4, m3, m2, m1, p1, p2, p3, p4: (
            (672 * (p1 - m1) - 168 * (p2 - m2) + 32 * (p3 - m3) - 3 * (p4 - m4)) / 840
        ),
    ),
}


def _low_order_closure(field, out, grid, axis, *, closure, spacing, order):
    """CD2/CD4 端部单侧带（一阶距离用同侧节点展开）。"""
    dim, g, n = field.ndim - 1 - axis, grid.halo, grid.shape[2 - axis]
    index = [slice(None)] * (field.ndim - 3) + list(grid.interior)
    index[dim] = slice(g, g + n)
    line = np.moveaxis(field[tuple(index)], dim, -1)
    dest = np.moveaxis(out, dim, -1)
    for upper, enabled in enumerate(closure):
        if not enabled:
            continue
        direction = -1 if upper else 1
        for distance in range(order // 2):
            i = n - 1 - distance if upper else distance

            def f(k):
                return line[..., i + direction * k] - line[..., i]

            if order == 2:
                value = (4 * f(1) - f(2)) / 2
            elif distance == 0:
                value = (48 * f(1) - 36 * f(2) + 16 * f(3) - 3 * f(4)) / 12
            else:
                value = (-3 * f(-1) + 18 * f(1) - 6 * f(2) + f(3)) / 12
            dest[..., i] = direction * value / spacing


def derivative_numpy(field, out, grid, axis, *, scheme="CD6", closure=(False, False), spacing=None):
    """主机导数（几何 setup / curl 度量用）。"""
    order = int(scheme[2:])
    offsets, formula = _CD_COEFFICIENTS[order]
    h = grid.spacing[axis] if spacing is None else spacing
    dim, g = field.ndim - 1 - axis, grid.halo
    n = grid.shape[2 - axis]

    def shifted(k):
        selection = [slice(None)] * (field.ndim - 3) + list(grid.interior)
        selection[dim] = slice(g + k, g + n + k)
        return field[tuple(selection)]

    out[:] = formula(*(shifted(k) for k in offsets)) / h
    if any(closure):
        if order in (2, 4):
            _low_order_closure(field, out, grid, axis, closure=closure, spacing=h, order=order)
        else:
            _high_order_closure(field, out, grid, axis, closure=closure, spacing=h)
    return out


def _high_order_closure(field, out, grid, axis, *, closure, spacing):
    """CD6/CD8 的 4 节点端部带（第一/二/四/六阶单侧），与 C 的闭合一致。
    closure 的某一端取 2 时（viscous_end_order = 2），端节点改用二阶单侧导数。"""
    dim, n, g = field.ndim - 1 - axis, grid.shape[2 - axis], grid.halo
    line_slice = [slice(None)] * (field.ndim - 3) + list(grid.interior)
    line_slice[dim] = slice(None)
    line = np.moveaxis(field[tuple(line_slice)], dim, -1)
    dest = np.moveaxis(out, dim, -1)
    for upper in (False, True):
        if not closure[int(upper)]:
            continue
        for distance in range(4):
            q = n - 1 - distance if upper else distance

            def f(offset):
                return line[..., g + q + offset]

            if distance == 0:
                if closure[int(upper)] == 2:
                    # 先作差再组合（与 GPU 核、CD2 的写法一致）：常值场精确归零；差都朝着域内取
                    # （高端是 (f_N - f_{N-1})、(f_N - f_{N-2})，2026-11-30 之前写反了）
                    value = (
                        0.5 * (4 * (f(0) - f(-1)) - (f(0) - f(-2)))
                        if upper
                        else 0.5 * (4 * (f(1) - f(0)) - (f(2) - f(0)))
                    )
                else:
                    value = f(0) - f(-1) if upper else f(1) - f(0)
                dest[..., q] = value / spacing
            elif distance == 1:
                dest[..., q] = (f(1) - f(-1)) * 0.5 / spacing
            elif distance == 2:
                dest[..., q] = (f(-2) - 8 * f(-1) + 8 * f(1) - f(2)) / (12 * spacing)
            else:
                dest[..., q] = (f(3) - f(-3) - 9 * (f(2) - f(-2)) + 45 * (f(1) - f(-1))) / (
                    60 * spacing
                )


def mesh_derivative_numpy(field, out, grid, axis, *, closure=(True, True), spacing=None):
    """几何专用 CD6（含端部闭合），独立于流场导数选择。"""
    return derivative_numpy(field, out, grid, axis, scheme="CD6", closure=closure, spacing=spacing)


NO_CORNERS = ((False, False),) * 3


FACE_WEIGHTS = np.asarray((-3.0, 29.0, -139.0, 533.0, 533.0, -139.0, 29.0, -3.0)) / 840


# 角闭合度量
# 块端角附近 CD8 支撑跨界时改用相邻两节点的面对（角闭合），保证混合差分
# 交换、D_i A_i = 0 仍成立（来自 v1 的 mesh/_corner_metrics.py，setup 专用）。
def face_coefficients(n, corners, weights):
    result = np.broadcast_to(weights[:, None], (8, n + 1)).copy()
    q = np.arange(n + 1) - 1
    crossing = np.zeros(n + 1, dtype=bool)
    for enabled, location in zip(corners, (0, n - 1)):
        if enabled:
            crossing |= (q - 3 < location) & (q + 4 > location)
    result[:, crossing] = 0.0
    result[3:5, crossing] = 0.5
    return result


def derivative_coefficients(n, corners, weights):
    faces = face_coefficients(n, corners, weights)
    result = np.zeros((9, n))
    result[1:] += faces[:, 1:]
    result[:-1] -= faces[:, :-1]
    return result


def curl_areas(coordinates, grid, spacing, corners, weights):
    """与导数面对配套的张量积 curl 面积（粘性/守恒通量共用）。"""
    h = grid.halo
    coefficients = tuple(
        derivative_coefficients(grid.shape[2 - a], corners[a], weights) for a in range(3)
    )

    def cut(field, axis, offset=0):
        at = [slice(None)] * 4
        at[3 - axis] = slice(h + offset, h + grid.shape[2 - axis] + offset)
        return field[tuple(at)]

    def terms(axis):
        shape = [1] * 4
        shape[3 - axis] = grid.shape[2 - axis]
        for offset, row in zip(range(-4, 5), coefficients[axis]):
            if offset and np.any(row):
                yield offset, row.reshape(shape) / spacing[axis]

    def diff(field, axis):
        center = cut(field, axis)
        result = np.zeros_like(center)
        for offset, weight in terms(axis):
            result += weight * (cut(field, axis, offset) - center)
        return result

    area = np.empty((3, 3, *grid.padded_shape))
    for i, j, k in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
        center = cut(cut(coordinates, k), j)
        slab = np.zeros_like(center)
        for outer, inner, sign in ((j, k, 1), (k, j, -1)):
            along, gradient = cut(coordinates, inner), diff(coordinates, inner)
            for offset, weight in terms(outer):
                slab += (
                    0.5
                    * sign
                    * weight
                    * cross(cut(along, outer, offset) - center, cut(gradient, outer, offset))
                )
        for axis in (j, k):
            ids = np.clip(np.arange(-h, grid.shape[2 - axis] + h), 0, grid.shape[2 - axis] - 1)
            slab = np.take(slab, ids, axis=3 - axis)
        area[i] = slab
    return area


@dataclass
class Geometry:
    """一个块的物理几何。

    data: (11, nz+2g, ny+2g, nx+2g)；前 9 通道按 (3 轴, 3 分量) 重排即面积向量。
    conservative: 守恒 curl 度量（仅守恒通量路径使用，否则 None）。
    """

    grid: Grid
    coordinates: object  # (3, nz, ny, nx) 内部坐标（设备或主机）
    data: object  # (11, padded)
    periodic: tuple
    jac_bound: tuple  # 各轴度量导数端部是否单侧闭合
    coordinate_halo: str
    backend: str = "numpy"
    conservative: object = None
    coordinate_authority: object = None  # 含 halo 的坐标权威副本

    @property
    def area_vectors(self):
        return self.data[:9].reshape(3, 3, *self.grid.padded_shape)

    @property
    def jacobian(self):
        return self.data[9]

    @property
    def inverse_jacobian(self):
        return self.data[10]

    @property
    def spacing(self):
        return self.grid.spacing if self.conservative is None else self.conservative.spacing

    @property
    def metric_scheme(self):
        if self.conservative is not None and any(
            any(pair) for pair in self.conservative.corner_closure
        ):
            return "CD6_corner_closure"
        return "CD6"


def extend_coordinates_numpy(coordinates, grid):
    out = coordinates.copy()
    for axis in range(3):
        dim = 3 - axis
        n = grid.shape[2 - axis]
        q = np.arange(-grid.halo, n + grid.halo)
        left = np.clip(q, 0, n - 2)
        weight_shape = [1] * 4
        weight_shape[dim] = q.size
        weight = (q - left).reshape(weight_shape)
        out = (1 - weight) * np.take(out, left, axis=dim) + weight * np.take(
            out, left + 1, axis=dim
        )
    return np.ascontiguousarray(out)


def legacy_coordinate_halo_numpy(coordinates, grid, periodic, dtype=np.float64):
    out = np.ones((3, *grid.padded_shape), dtype=dtype)
    out[(slice(None), *grid.interior)] = coordinates
    g = grid.halo
    if g > min(grid.shape):
        raise ValueError("Legacy exchange requires at least halo nodes per direction")
    for axis in range(3):
        if not periodic[axis] or not g:
            continue
        dim, n = 3 - axis, grid.shape[2 - axis]
        for upper in (False, True):
            dest = [slice(None), *grid.interior]
            donor = [slice(None), *grid.interior]
            dest[dim] = slice(g + n, 2 * g + n) if upper else slice(0, g)
            donor[dim] = slice(g, 2 * g) if upper else slice(n, n + g)
            out[tuple(dest)] = out[tuple(donor)].copy()
    return out


# curl 守恒度量（主机）
def periodic_pad(field, grid):
    padded = np.empty((*field.shape[:-3], *grid.padded_shape))
    padded[(Ellipsis, *grid.interior)] = field
    _numpy_fill_halo(padded, grid, (True,) * 3)
    return padded


def _numpy_fill_halo(field, grid, periodic):
    """主机版 halo 填充（与 GPU halo_kernel 同语义，setup 期用）。"""
    g = grid.halo
    if not g:
        return field
    for axis in range(3):
        dim = field.ndim - 1 - axis
        n = grid.shape[2 - axis]
        indices = np.arange(-g, n + g)
        indices = indices % n if periodic[axis] else np.clip(indices, 0, n - 1)
        source = [slice(None)] * field.ndim
        source[dim] = slice(g, g + n)
        values = np.take(field[tuple(source)], indices, axis=dim)
        field[...] = values
    return field


def _numpy_curl_derivative(field, grid, axis, scheme='CD8'):
    """主机 CD8 导数（周期 padding 后内部求导），curl 度量专用。"""
    out = np.empty_like(field)
    derivative_numpy(periodic_pad(field, grid), out, grid, axis, scheme=scheme)
    return out


def cross(a, b):
    return np.stack(
        (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])
    )


def is_tensor_product(coordinates, grid, *, rtol=1e-9):
    """坐标是否是固定基向量的张量积映射 x = x0 + b1 X(xi) + b2 Y(eta) + b3 Z(zeta)（含虚网格）。

    判据：沿任一方向的相邻坐标差只依赖该方向的下标，与另外两个方向的位置无关。
    这类网格（直角盒、拉伸平板、整体旋转或仿射斜盒）每个方向的面积沿自身方向是常数。
    误差以该方向最大的坐标增量为尺度；一般的正交曲线网格（如极坐标）不满足，返回 False。"""
    field = np.asarray(coordinates)
    for axis in range(3):
        increments = np.diff(field, axis=3 - axis)  # 沿 axis 的相邻差
        lines = np.moveaxis(increments, 3 - axis, -1).reshape(3, -1, increments.shape[3 - axis])
        scale = float(np.abs(lines[:, 0, :]).max())
        if float(np.abs(lines - lines[:, :1, :]).max()) > rtol * scale:
            return False
    return True


def face_values(padded, grid, axis, *, corners=(False, False)):
    """节点面积 -> 面面积（8 点 CD8 型权重，两端闭合到单侧差）。"""
    n = grid.shape[2 - axis]
    g = grid.halo
    values = []
    for offset in range(-3, 5):
        s = [slice(None), *grid.interior]
        s[3 - axis] = slice(g - 1 + offset, g + n + offset)
        values.append(padded[tuple(s)])
    anchor = values[3]
    if any(corners):
        weights = face_coefficients(n, corners, FACE_WEIGHTS)
        shape = [1] * 4
        shape[3 - axis] = n + 1
        return np.ascontiguousarray(
            anchor + sum(w.reshape(shape) * (v - anchor) for w, v in zip(weights, values))
        )
    return np.ascontiguousarray(
        anchor + sum(w * (v - anchor) for w, v in zip(FACE_WEIGHTS, values))
    )


def metric_divergence_error(faces, spacing, *, xp=np):
    """离散度量恒等式 sum_a D_a A_a = 0 的面归一化残差（setup 检查）。"""
    pairs = []
    scale = None
    for axis, face in enumerate(faces):
        lo = [slice(None)] * 4
        hi = lo.copy()
        lo[3 - axis] = slice(None, -1)
        hi[3 - axis] = slice(1, None)
        left, right = face[tuple(lo)], face[tuple(hi)]
        pairs.append((left, right))
        magnitude = xp.maximum(xp.max(abs(left), axis=0), xp.max(abs(right), axis=0))
        scale = magnitude if scale is None else xp.maximum(scale, magnitude)
    if not bool(xp.all(xp.isfinite(scale) & (scale > 0))):
        raise ValueError('Conservative face metric scale must be finite and positive')
    residual = xp.zeros_like(pairs[0][0])
    for (left, right), h in zip(pairs, spacing):
        residual += (right - left) / scale / h
    error = float(xp.max(abs(residual)))
    if not np.isfinite(error):
        raise ValueError('Nonfinite conservative metric divergence')
    return error


@dataclass(eq=False)
class ConservativeMetrics:
    """CD8 curl 面积度量（守恒无粘通量专用）。"""

    grid: Grid
    area: object  # (3, 3, padded) 节点面积
    faces: tuple  # 3 个 (3, nz, ny, nx+1 型) 面面积
    authority: object  # 含 halo 坐标权威
    affine: object
    origin: object
    backend: str = 'numpy'
    version: str = 'curl-cd8-local-difference-v2'
    periodic: tuple = (True, True, True)
    construction: str = 'periodic_displacement'
    spacing: tuple = None
    corner_closure: tuple = NO_CORNERS

    def __post_init__(self):
        if self.spacing is None:
            self.spacing = self.grid.spacing

    def metadata(self):
        result = dict(
            version=self.version,
            affine=np.asarray(self.affine).tolist(),
            origin=np.asarray(self.origin).tolist(),
            periodic=list(self.periodic),
            construction=self.construction,
            spacing=list(self.spacing),
        )
        if self.corner_closure != NO_CORNERS:
            result['corner_closure'] = [list(pair) for pair in self.corner_closure]
        return result


def _vector_agreement(actual, expected, *, atol, xp=np):
    scale = xp.maximum(xp.max(abs(actual), axis=0), xp.max(abs(expected), axis=0))
    safe = xp.where(scale > 0, scale, 1.0)
    error = xp.max(abs(actual / safe - expected / safe), axis=0)
    return bool(xp.all(xp.isfinite(error) & (error <= atol)))


def from_periodic_displacement(displacement, grid, affine, *, origin=None, dtype=np.float64):
    """周期位移构造：x = M*xi + origin + 位移（主机 curl，之后整体上载设备）。"""
    origin = np.zeros(3) if origin is None else np.asarray(origin, dtype=dtype)
    g = grid.halo
    z, y, x = np.meshgrid(
        *(np.arange(-g, n + g) * h for n, h in zip(grid.shape, grid.spacing[::-1])), indexing='ij'
    )
    padded = (
        np.einsum('ab,bzyx->azyx', affine, np.stack((x, y, z)))
        + origin[:, None, None, None]
        + periodic_pad(displacement, grid)
    )
    gradients = np.empty((3, 3, *grid.shape), dtype=dtype)
    temp = np.empty((3, *grid.shape), dtype=dtype)
    for axis in range(3):
        mesh_derivative_numpy(
            np.ascontiguousarray(padded), temp, grid, axis, closure=(False, False)
        )
        gradients[:, axis] = temp
    internal = np.empty((11, *grid.shape), dtype=dtype)
    _numpy_metrics_from_derivatives(gradients, internal)
    data = np.full((11, *grid.padded_shape), np.nan)
    data[(slice(None), *grid.interior)] = internal
    _numpy_fill_halo(data, grid, (True,) * 3)
    du = np.stack([_numpy_curl_derivative(displacement, grid, a) for a in range(3)], axis=1)
    rows = []
    for i, j, k in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
        mj = affine[:, j, None, None, None]
        mk = affine[:, k, None, None, None]
        rows.append(
            cross(mj, mk)
            + cross(mj, du[:, k])
            + cross(du[:, j], mk)
            + 0.5
            * (
                _numpy_curl_derivative(cross(displacement, du[:, k]), grid, j)
                - _numpy_curl_derivative(cross(displacement, du[:, j]), grid, k)
            )
        )
    area = periodic_pad(np.ascontiguousarray(np.stack(rows)), grid)
    faces = tuple(face_values(area[a], grid, a) for a in range(3))
    if metric_divergence_error(faces, grid.spacing) > 1e-12:
        raise ValueError('Conservative metric identity exceeds 1e-12')
    metrics = ConservativeMetrics(
        grid,
        np.asarray(area),
        tuple(np.asarray(a) for a in faces),
        np.asarray(padded),
        np.asarray(affine).copy(),
        origin.copy(),
    )
    return Geometry(
        grid,
        data[(slice(None), *grid.interior)].astype(dtype),
        np.asarray(data, dtype=dtype),
        (True,) * 3,
        (False,) * 3,
        'periodic_affine_displacement',
        'numpy',
        metrics,
    )


def _numpy_metrics_from_derivatives(gradients, out):
    (xi, xj, xk), (yi, yj, yk), (zi, zj, zk) = gradients
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        det = xi * (yj * zk - yk * zj) - xj * (yi * zk - yk * zi) + xk * (yi * zj - yj * zi)
        if not np.all(np.isfinite(det) & (det > 0)):
            raise ValueError("mesh determinant must be finite and positive")
        out[0], out[1], out[2] = yj * zk - zj * yk, zj * xk - xj * zk, xj * yk - yj * xk
        out[3], out[4], out[5] = yk * zi - zk * yi, zk * xi - xk * zi, xk * yi - yk * xi
        out[6], out[7], out[8] = yi * zj - zi * yj, zi * xj - xi * zj, xi * yj - yi * xj
        out[9] = det
        out[10] = 1.0 / det
    return out


def from_supplied_coordinates(
    coordinates,
    grid,
    *,
    periodic=(False, False, False),
    spacing=None,
    origin=None,
    corner_closure=NO_CORNERS,
    dtype=np.float64,
):
    """由显式坐标 halo 构造（主机 curl + 物理度量，之后整体上载设备）。

    位移构造的 curl 只需要两个横向轴的导数；法向 halo 保留。
    """
    corner = any(any(pair) for pair in corner_closure)
    spacing = grid.spacing if spacing is None else tuple(float(v) for v in spacing)
    h = grid.halo
    base = np.asarray(coordinates[:, h, h, h].copy() if origin is None else origin, dtype=dtype)
    coefficients = ((1, 4 / 5), (2, -1 / 5), (3, 4 / 105), (4, -1 / 280))

    def cut(field, axis, offset=0):
        s = [slice(None)] * 4
        s[3 - axis] = slice(h + offset, h + grid.shape[2 - axis] + offset)
        return field[tuple(s)]

    def diff(field, axis):
        value = None
        for k, coef in coefficients:
            term = coef * (cut(field, axis, k) - cut(field, axis, -k))
            value = term if value is None else value + term
        return value / spacing[axis]

    area = np.empty((3, 3, *grid.padded_shape)) if not corner else None
    for i, j, k in () if corner else ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
        center = cut(cut(coordinates, k), j)
        slab = np.zeros_like(center)
        # 两项 curl 都先减 x_p：大坐标原点不进入度量算术（被消去的部分
        # 是 x_p×(D_j D_k x - D_k D_j x) = 0）。
        for outer, inner, sign in ((j, k, 1), (k, j, -1)):
            along = cut(coordinates, inner)
            gradient = diff(coordinates, inner)
            for offset, coef in coefficients:
                plus = cross(cut(along, outer, offset) - center, cut(gradient, outer, offset))
                minus = cross(cut(along, outer, -offset) - center, cut(gradient, outer, -offset))
                slab += sign * 0.5 * coef / spacing[outer] * (plus - minus)
                del plus, minus
            del gradient
        for axis in (j, k):
            ids = np.clip(np.arange(-h, grid.shape[2 - axis] + h), 0, grid.shape[2 - axis] - 1)
            slab = np.take(slab, ids, axis=3 - axis)
        area[i] = slab
        del slab
    if corner:
        area = curl_areas(coordinates, grid, spacing, corner_closure, FACE_WEIGHTS)
    faces = tuple(face_values(area[a], grid, a, corners=corner_closure[a]) for a in range(3))
    if metric_divergence_error(faces, spacing) > 1e-12:
        raise ValueError('Supplied coordinate metric identity exceeds 1e-12')
    for a, per in enumerate(periodic):
        if not per:
            continue
        lo, hi = np.take(faces[a], 0, axis=3 - a), np.take(faces[a], -1, axis=3 - a)
        if not _vector_agreement(lo, hi, atol=1e-12):
            raise ValueError('Periodic conservative metric faces disagree')
    gradients = np.empty((3, 3, *grid.shape))
    for axis in range(3):
        mesh_derivative_numpy(
            coordinates,
            gradients[:, axis],
            grid,
            axis,
            spacing=spacing[axis],
            closure=corner_closure[axis],
        )
    data = np.empty((11, *grid.padded_shape))
    _numpy_metrics_from_derivatives(gradients, data[(slice(None), *grid.interior)])
    del gradients
    _numpy_fill_halo(data, grid, periodic)
    metrics = ConservativeMetrics(
        grid,
        area,
        faces,
        np.asarray(coordinates),
        np.eye(3),
        base,
        version='curl-cd8-segment-faces-v1' if corner else 'curl-cd8-local-difference-v2',
        periodic=periodic,
        construction='supplied_halo',
        spacing=spacing,
        corner_closure=corner_closure,
    )
    return Geometry(
        grid,
        coordinates[(slice(None), *grid.interior)].astype(dtype),
        np.asarray(data, dtype=dtype),
        periodic,
        (False,) * 3,
        'supplied_flux_curl',
        'numpy',
        metrics,
    )


def from_padded_coordinates(
    padded,
    grid,
    *,
    periodic=(False,) * 3,
    jac_bound=(True,) * 3,
    coordinate_halo='supplied',
    dtype=np.float64,
):
    xyz = np.asarray(padded, dtype=dtype)
    grad = np.empty((3, 3, *grid.shape), dtype)
    for axis, end in enumerate(jac_bound):
        mesh_derivative_numpy(xyz, grad[:, axis], grid, axis, closure=(end, end))
    data = np.empty((11, *grid.padded_shape), dtype)
    _numpy_metrics_from_derivatives(grad, data[(slice(None), *grid.interior)])
    _numpy_fill_halo(data, grid, periodic)
    return Geometry(
        grid,
        xyz[(slice(None), *grid.interior)].copy(),
        data,
        periodic,
        jac_bound,
        coordinate_halo,
        coordinate_authority=xyz,
    )


def from_host_mesh(
    coordinates,
    grid,
    *,
    periodic=(False,) * 3,
    jac_bound=(True,) * 3,
    coordinate_halo='linear',
    dtype=np.float64,
):
    if grid.halo < 3 or min(grid.shape) < 8:
        raise ValueError('CD6 geometry requires halo >= 3 and each size >= 8')
    xyz = np.asarray(coordinates, dtype=dtype)
    if coordinate_halo == 'linear':
        padded = extend_coordinates_numpy(xyz, grid)
    elif coordinate_halo == 'legacy':
        padded = legacy_coordinate_halo_numpy(xyz, grid, periodic, dtype)
    else:
        raise ValueError('coordinate_halo must be linear or legacy')
    return from_padded_coordinates(
        padded,
        grid,
        periodic=periodic,
        jac_bound=jac_bound,
        coordinate_halo=coordinate_halo,
        dtype=dtype,
    )


# 多块拓扑：块、带符号索引接口、共享节点 ownership、halo 路由、坐标 halo 生成。


COORD_ATOL = 1e-9


class TopologyError(ValueError):
    pass


def _axis(face):
    return FACES.index(face) // 2


FACES = ("x-low", "x-high", "y-low", "y-high", "z-low", "z-high")


def _freeze(a):
    a = np.ascontiguousarray(a)
    a.flags.writeable = False
    return a


def _coordinate_matches(actual, expected, scales):
    """逐点坐标一致（scale 按块、按分量广播）。"""
    actual = np.asarray(actual)
    expected = np.asarray(expected)
    scales = np.broadcast_to(np.asarray(scales), actual.shape)
    return np.all(np.abs(actual - expected) <= COORD_ATOL * scales)


def coordinate_check_scales(xyz):
    extent = np.max(xyz, axis=(1, 2, 3)) - np.min(xyz, axis=(1, 2, 3))
    return np.maximum(extent, 1.0)


# IndexMap
@dataclass(frozen=True)
class IndexMap:
    permutation: tuple = (0, 1, 2)
    signs: tuple = (1, 1, 1)
    offset: tuple = (0, 0, 0)

    @property
    def determinant(self):
        inversions = sum(
            self.permutation[i] > self.permutation[j] for i in range(3) for j in range(i + 1, 3)
        )
        return (-1) ** inversions * self.signs[0] * self.signs[1] * self.signs[2]

    def inverse(self):
        permutation = tuple(self.permutation.index(k) for k in range(3))
        return IndexMap(
            permutation,
            tuple(self.signs[k] for k in permutation),
            tuple(-self.signs[k] * self.offset[k] for k in permutation),
        )

    def compose(self, other):
        return IndexMap(
            tuple(other.permutation[k] for k in self.permutation),
            tuple(self.signs[i] * other.signs[k] for i, k in enumerate(self.permutation)),
            tuple(
                self.signs[i] * other.offset[k] + self.offset[i]
                for i, k in enumerate(self.permutation)
            ),
        )

    def apply(self, indices):
        return tuple(
            self.signs[k] * indices[self.permutation[k]] + self.offset[k] for k in range(3)
        )

    def matrix(self):
        result = np.zeros((3, 3), dtype=np.int64)
        result[np.arange(3), self.permutation] = self.signs
        return result

    def reorder_face(self, values, source_face, target_face):
        source_t = [k for k in range(3) if k != 2 - _axis(source_face)]
        target_t = [k for k in range(3) if k != 2 - _axis(target_face)]
        permutation = [source_t.index(self.permutation[k]) for k in target_t]
        prefix = values.ndim - 2
        value = np.transpose(values, (*range(prefix), *(prefix + k for k in permutation)))
        return value[
            (
                *(slice(None) for _ in range(prefix)),
                *(slice(None, None, self.signs[k]) for k in target_t),
            )
        ]


def from_connection(connection, left_grid, right_grid):
    left, right = connection.left, connection.right
    ld, rd = 2 - _axis(left.face), 2 - _axis(right.face)
    lt = [k for k in range(3) if k != ld]
    rt = [k for k in range(3) if k != rd]
    permutation, signs, offset = [0] * 3, [1] * 3, [0] * 3
    side_l = 1 if left.face.endswith("high") else -1
    side_r = 1 if right.face.endswith("high") else -1
    permutation[rd], signs[rd] = ld, -side_l * side_r
    ln = left_grid.shape[ld] - 1 if side_l > 0 else 0
    rn = right_grid.shape[rd] - 1 if side_r > 0 else 0
    offset[rd] = rn - signs[rd] * ln
    for k, dim in enumerate(rt):
        p, s = connection.tangential_permutation[k], connection.tangential_signs[k]
        length = right.stop[k] - right.start[k]
        if length != left.stop[p] - left.start[p]:
            raise TopologyError("Nonconforming mapped tangential counts")
        permutation[dim], signs[dim] = lt[p], s
        offset[dim] = right.start[k] - s * left.start[p] + (length - 1 if s < 0 else 0)
    result = IndexMap(tuple(permutation), tuple(signs), tuple(offset))
    if result.determinant != 1:
        raise TopologyError("Index orientation is incompatible with positive-J blocks")
    return result


# 块与补丁
@dataclass(frozen=True, eq=False)
class FacePatch:
    block: str
    face: str
    start: tuple
    stop: tuple
    label: str = ''

    @property
    def key(self):
        return (self.block, self.face)


@dataclass(frozen=True, eq=False)
class Connection:
    left: FacePatch
    right: FacePatch
    tangential_permutation: tuple
    tangential_signs: tuple


@dataclass(frozen=True, eq=False)
class MeshBlock:
    """一个块：网格尺寸 + 含 halo 坐标（curved）或核心坐标（affine）。"""

    name: str
    grid: Grid
    spacing: tuple
    coordinates: object  # curved: (3, padded)；affine: (3, core) 且 affine_basis 给出度量
    curved: bool = True
    affine_basis: object = None  # affine: (3,3) 常数 dx/dxi

    @property
    def coordinate_sha256(self):
        return hashlib.sha256(np.ascontiguousarray(self.coordinates).tobytes()).hexdigest()


@dataclass(frozen=True, eq=False)
class Interface:
    owner: FacePatch
    replica: FacePatch
    index_map: IndexMap


def block_signs(mesh):
    """相对连通分量首块的逻辑轴方向（zyx）。物理坐标系始终不变。"""
    links = {name: [] for name in mesh.blocks}
    for rec in mesh.interfaces:
        if rec.index_map.permutation != (0, 1, 2):
            raise NotImplementedError('Segmented boundary requires aligned logical axes')
        a, b = rec.owner.block, rec.replica.block
        links[a].append((b, rec.index_map.signs))
        links[b].append((a, rec.index_map.signs))
    result = {}
    for seed in mesh.ownership.names:
        if seed in result:
            continue
        result[seed] = (1, 1, 1)
        pending = [seed]
        while pending:
            name = pending.pop()
            for other, signs in links[name]:
                axes = tuple(a * b for a, b in zip(result[name], signs))
                if other not in result:
                    result[other] = axes
                    pending.append(other)
                elif result[other] != axes:
                    raise TopologyError(
                        'Inconsistent logical axis directions around interface loop'
                    )
    return MappingProxyType(result)


# ownership
def _face_indices(grid, face, start=None, stop=None):
    dim = 2 - _axis(face)
    tangent = [i for i in range(3) if i != dim]
    shape = grid.shape
    start = (0, 0) if start is None else start
    stop = tuple(v if d != dim else v + 1 for d, v in enumerate(shape)) if stop is None else stop
    stride = (shape[1] * shape[2], shape[2], 1)
    fixed = shape[dim] - 1 if face.endswith("high") else 0
    indices = fixed * stride[dim] + (
        np.arange(start[0], stop[0], dtype=np.int64)[:, None] * stride[tangent[0]]
        + np.arange(start[1], stop[1], dtype=np.int64)[None, :] * stride[tangent[1]]
    )
    return indices.ravel()


def _padded_indices(indices, grid):
    z, y, x = np.unravel_index(indices, grid.shape)
    return np.ravel_multi_index((z + grid.halo, y + grid.halo, x + grid.halo), grid.padded_shape)


def padded_publications(mesh):
    """K5:ownership 发布路由的 padded 索引版（kw 面扩散直接写 padded 内部）。

    逐端 interior→padded 转换,保持顺序/块名/长度——与
    mesh.ownership.publications 一一对应;halo_plan/boundary 路由
    本就是 padded 索引,原样使用。
    """
    return tuple(
        NodePublication(
            r.owner,
            r.target,
            _padded_indices(r.source, mesh.blocks[r.owner].grid),
            _padded_indices(r.destination, mesh.blocks[r.target].grid),
        )
        for r in mesh.ownership.publications
    )


def _component_roots(size, left, right):
    parent = np.arange(size, dtype=np.int64)
    while True:
        previous = parent.copy()
        lo = np.minimum(parent[left], parent[right])
        hi = np.maximum(parent[left], parent[right])
        np.minimum.at(parent, hi, lo)
        while True:
            jumped = parent[parent]
            if np.array_equal(jumped, parent):
                break
            parent = jumped
        if np.array_equal(previous, parent):
            return parent


def shell_indices(grid):
    """三层互不重叠的外壳（含棱角），供 halo 路由枚举。"""
    result = []
    for dim in range(3):
        for high in (False, True):
            axes = []
            for k, n in enumerate(grid.shape):
                if k == dim:
                    axes.append(np.arange(n, n + grid.halo) if high else np.arange(-grid.halo, 0))
                elif k < dim:
                    axes.append(np.arange(n))
                else:
                    axes.append(np.arange(-grid.halo, n + grid.halo))
            result.append(tuple(a.ravel() for a in np.meshgrid(*axes, indexing='ij')))
    return tuple(np.concatenate([r[k] for r in result]) for k in range(3))


@dataclass(frozen=True, eq=False)
class NodePublication:
    owner: str
    target: str
    source: np.ndarray
    destination: np.ndarray


@dataclass(frozen=True, eq=False)
class HaloRoute:
    owner: str
    target: str
    source: np.ndarray  # donor padded 索引
    destination: np.ndarray  # target padded 索引


@dataclass(frozen=True, eq=False)
class HaloPlan:
    routes: tuple
    unresolved: dict
    resolved_count: int


@dataclass(frozen=True, eq=False)
class Ownership:
    names: tuple
    nodes: dict  # name -> 排序的副本节点内部索引
    owner_blocks: dict
    owner_indices: dict
    publications: tuple
    replica_count: int

    def lookup(self, name, index):
        nodes = self.nodes[name]
        pos = int(np.searchsorted(nodes, index))
        if pos == nodes.size or nodes[pos] != index:
            return name, index
        return self.names[int(self.owner_blocks[name][pos])], int(self.owner_indices[name][pos])


def build_ownership(blocks, interfaces, coordinate_check='strict'):
    names = tuple(sorted(blocks))
    sizes = np.array([np.prod(blocks[n].grid.shape) for n in names], dtype=np.int64)
    offsets = np.concatenate(([0], np.cumsum(sizes)))
    rank = {n: i for i, n in enumerate(names)}
    pairs = []
    for rec in interfaces:
        a, b = rec.owner, rec.replica
        ai = _face_indices(blocks[a.block].grid, a.face, a.start, a.stop) + offsets[rank[a.block]]
        bi = _face_indices(blocks[b.block].grid, b.face, b.start, b.stop).reshape(
            b.stop[0] - b.start[0], b.stop[1] - b.start[1]
        )  # 补丁矩形(部分面)
        bi = (
            rec.index_map.inverse().reorder_face(bi, b.face, a.face).ravel()
            + offsets[rank[b.block]]
        )
        pairs.append((ai, bi))
    keys = (
        np.unique(np.concatenate([v for a, b in pairs for v in (a, b)]))
        if pairs
        else np.empty(0, dtype=np.int64)
    )
    left = (
        np.concatenate([np.searchsorted(keys, a) for a, _ in pairs])
        if pairs
        else np.empty(0, dtype=np.int64)
    )
    right = (
        np.concatenate([np.searchsorted(keys, b) for _, b in pairs])
        if pairs
        else np.empty(0, dtype=np.int64)
    )
    roots = _component_roots(keys.size, left, right)
    ids = np.searchsorted(offsets[1:], keys, side='right')
    local = keys - offsets[ids]
    owners = np.searchsorted(offsets[1:], keys[roots], side='right')
    owner_local = keys[roots] - offsets[owners]
    node_dict, ob, oi, pubs = {}, {}, {}, []
    for dest_rank, name in enumerate(names):
        mask = ids == dest_rank
        node_dict[name], ob[name], oi[name] = (
            _freeze(v[mask]) for v in (local, owners, owner_local)
        )
        for owner_rank in np.unique(owners[mask]):
            use = mask & (owners == owner_rank)
            src = names[int(owner_rank)]
            a, b = blocks[src], blocks[name]
            # 平移连接：owner 与副本坐标必须一致（identity 变换）
            xyz = a.coordinates.reshape(3, -1)[:, _padded_indices(owner_local[use], a.grid)].T
            actual = b.coordinates.reshape(3, -1)[:, _padded_indices(local[use], b.grid)].T
            scales = np.maximum(coordinate_check_scales(np.asarray(a.coordinates)), 1.0)
            if coordinate_check != 'periodic' and not _coordinate_matches(xyz, actual, scales):
                raise TopologyError(f'Shared node coordinates disagree between {src} and {name}')
            use &= keys != keys[roots]
            if use.any():
                pubs.append(
                    NodePublication(src, name, _freeze(owner_local[use]), _freeze(local[use]))
                )
    return Ownership(
        names,
        *(MappingProxyType(d) for d in (node_dict, ob, oi)),
        tuple(pubs),
        int(np.count_nonzero(keys != keys[roots])),
    )


# halo 路由
def build_halo_plan(mesh):
    """每个 halo 节点沿接口 BFS 找 donor（含跨多块路径）；找不到的进 unresolved。"""
    links = {n: [] for n in mesh.blocks}
    for rec in mesh.interfaces:
        links[rec.owner.block].append((rec.owner, rec.replica, rec.index_map))
        links[rec.replica.block].append((rec.replica, rec.owner, rec.index_map.inverse()))
    routes, unresolved, total = [], {}, 0
    for target, block in mesh.blocks.items():
        xyz = shell_indices(block.grid)
        all_ids = np.ravel_multi_index(
            tuple(a + block.grid.halo for a in xyz), block.grid.padded_shape
        )
        pending = [(target, xyz, all_ids, IndexMap(), 0)]
        candidates = []
        while pending:
            name, points, dest, indices, depth = pending.pop()
            grid = mesh.blocks[name].grid
            inside = np.logical_and.reduce([(a >= 0) & (a < n) for a, n in zip(points, grid.shape)])
            if inside.any():
                ranks, source = resolve_owners(mesh, name, tuple(a[inside] for a in points))
                candidates.append((dest[inside], ranks, source))
            if inside.all():
                continue
            if depth >= 2 * len(mesh.blocks) + 6:
                raise TopologyError('Halo route cycle/depth bound reached')
            for recv, donor, mapping in links[name]:
                dim = 2 - _axis(recv.face)
                use = ~inside & (
                    (points[dim] >= grid.shape[dim])
                    if recv.face.endswith('high')
                    else (points[dim] < 0)
                )
                tangent = [k for k in range(3) if k != dim]
                for k, d in enumerate(tangent):
                    a, b = recv.start[k], recv.stop[k]
                    use &= ((points[d] >= a) | (a == 0)) & ((points[d] < b) | (b == grid.shape[d]))
                if use.any():
                    pending.append(
                        (
                            donor.block,
                            mapping.apply(tuple(a[use] for a in points)),
                            dest[use],
                            indices.compose(mapping),
                            depth + 1,
                        )
                    )
        if not candidates:
            unresolved[target] = _freeze(all_ids)
            continue
        ids, owners, source = (np.concatenate([v[k] for v in candidates]) for k in range(3))
        order = np.argsort(ids, kind='stable')
        ids, owners, source = (v[order] for v in (ids, owners, source))
        same = ids[1:] == ids[:-1]
        if np.any(same & ((owners[1:] != owners[:-1]) | (source[1:] != source[:-1]))):
            raise TopologyError('Halo paths disagree on final owner')
        keep = np.concatenate(([True], ~same))
        ids, owners, source = (v[keep] for v in (ids, owners, source))
        unresolved[target] = _freeze(np.setdiff1d(all_ids, ids))
        total += len(ids)
        for owner_rank in np.unique(owners):
            use = owners == owner_rank
            owner = mesh.ownership.names[int(owner_rank)]
            src = _padded_indices(source[use], mesh.blocks[owner].grid)
            # 平移连接：donor 坐标与目标 halo 坐标一致（curved 已由文件供给）
            coordinates = mesh.blocks[owner].coordinates.reshape(3, -1)[:, src].T
            expected = block.coordinates.reshape(3, -1)[:, ids[use]].T
            scales = np.maximum(coordinate_check_scales(np.asarray(block.coordinates)), 1.0)
            if mesh.coordinate_check != 'periodic' and not _coordinate_matches(
                coordinates, expected, scales
            ):
                # 补全排序修正(真实值优先)后,
                # forwadstep 全部 50,344 个已路由 halo 点在**原严格检查**
                # 下通过——不需要任何放宽/覆写分支
                raise TopologyError(f'Complete halo coordinate mismatch into {target} from {owner}')
            routes.append(HaloRoute(owner, target, _freeze(src), _freeze(ids[use])))
    return HaloPlan(tuple(routes), MappingProxyType(unresolved), total)


def resolve_owners(mesh, name, xyz):
    """一批内部节点解析到最终 owner（返回 rank 与 owner 本地索引）。"""
    ids = np.ravel_multi_index(xyz, mesh.blocks[name].grid.shape)
    rank = mesh.ownership.names.index(name)
    ranks = np.full(ids.size, rank, dtype=np.int64)
    source = ids.copy()
    nodes = mesh.ownership.nodes[name]
    if nodes.size:
        pos = np.searchsorted(nodes, ids)
        use = (pos < nodes.size) & (nodes[np.minimum(pos, nodes.size - 1)] == ids)
        ranks[use] = mesh.ownership.owner_blocks[name][pos[use]]
        source[use] = mesh.ownership.owner_indices[name][pos[use]]
    return ranks, source


# 拓扑装配
@dataclass(frozen=True, eq=False)
class Topology:
    blocks: object  # dict name -> MeshBlock（按名排序）
    connections: tuple
    boundaries: tuple = ()  # FacePatch（物理补丁，带 label）
    coordinate_check: str = 'strict'  # 'strict'=逐点坐标一致;
    # 'periodic'=允许接口差为恒定向量
    # (回绕周期接口,z=0<->z=L 类)
    interfaces: tuple = field(init=False)
    ownership: object = field(init=False)
    halo_plan: object = field(init=False)
    identity: str = field(init=False)

    def __post_init__(self):
        if not self.blocks or any(not isinstance(b, MeshBlock) for b in self.blocks.values()):
            raise TopologyError('Explicit nonempty MeshBlock mapping required')
        if len({b.grid.halo for b in self.blocks.values()}) != 1:
            raise TopologyError('Equal halo widths required')
        records, claimed = [], set()
        for c in self.connections:
            for p in (c.left, c.right):
                if p.block not in self.blocks:
                    raise TopologyError('Unknown connection block')
                claimed.add(p.key)
            a, b = self.blocks[c.left.block], self.blocks[c.right.block]
            mapping = from_connection(c, a.grid, b.grid)
            if (c.left.key, c.left.start, c.left.stop) < (c.right.key, c.right.start, c.right.stop):
                records.append(Interface(c.left, c.right, mapping))
            else:
                records.append(Interface(c.right, c.left, mapping.inverse()))
        # 接口坐标一致性校验(owner 面与 replica 面逐点)。
        # periodic 模式:回绕周期接口(两侧物理坐标差一个周期向量)合法,
        # 校验降为"逐点差恒定"(索引图为准)。
        periodic = self.coordinate_check == 'periodic'
        for rec in records:
            a, b = self.blocks[rec.owner.block], self.blocks[rec.replica.block]
            ai = _face_indices(a.grid, rec.owner.face, rec.owner.start, rec.owner.stop)
            bi = _face_indices(
                b.grid, rec.replica.face, rec.replica.start, rec.replica.stop
            ).reshape(
                rec.replica.stop[0] - rec.replica.start[0],
                rec.replica.stop[1] - rec.replica.start[1],
            )  # 补丁矩形(部分面)
            bi = rec.index_map.inverse().reorder_face(bi, rec.replica.face, rec.owner.face).ravel()
            av = a.coordinates.reshape(3, -1)[:, _padded_indices(ai, a.grid)].T
            bv = b.coordinates.reshape(3, -1)[:, _padded_indices(bi, b.grid)].T
            scales = np.maximum(coordinate_check_scales(np.asarray(a.coordinates)), 1.0)
            if periodic:
                delta = av - bv
                if not np.allclose(delta, delta[0], rtol=0.0, atol=1e-6 * float(scales.max())):
                    raise TopologyError(
                        f'Periodic interface offset is not constant on {rec.owner.key}'
                    )
            elif not _coordinate_matches(av, bv, scales):
                raise TopologyError(f'Interface coordinates disagree on {rec.owner.key}')
        records = tuple(
            sorted(records, key=lambda r: (r.owner.key, r.replica.key, r.owner.start, r.owner.stop))
        )
        object.__setattr__(self, 'interfaces', records)
        object.__setattr__(
            self, 'ownership', build_ownership(self.blocks, records, self.coordinate_check)
        )
        object.__setattr__(self, 'halo_plan', build_halo_plan(self))
        data = dict(
            format='v3-translation-topology-v1',
            blocks=[
                dict(
                    name=b.name,
                    shape=b.grid.shape,
                    halo=b.grid.halo,
                    curved=b.curved,
                    sha=b.coordinate_sha256,
                )
                for b in self.blocks.values()
            ],
            interfaces=[
                dict(
                    left=(r.owner.key, r.owner.start, r.owner.stop),
                    right=(r.replica.key, r.replica.start, r.replica.stop),
                    permutation=r.index_map.permutation,
                    signs=r.index_map.signs,
                    offset=r.index_map.offset,
                )
                for r in records
            ],
            boundaries=[(p.block, p.face, p.start, p.stop, p.label) for p in self.boundaries],
        )
        object.__setattr__(
            self,
            'identity',
            hashlib.sha256(
                json.dumps(data, sort_keys=True, separators=(',', ':')).encode()
            ).hexdigest(),
        )


# 坐标 halo 生成
def polynomial_extension(xyz, grid):
    """物理边三次多项式外推（8 点最小二乘拟合），生成 core 外的坐标 halo。"""
    if min(grid.shape) < 8:
        raise ValueError('Cubic coordinate extension needs eight fitted nodes')
    result = xyz.copy()
    h = grid.halo
    for axis in range(3):
        dim = 3 - axis
        n = grid.shape[2 - axis]
        shape = list(result.shape)
        shape[dim] = n + 2 * h
        output = np.empty(shape)
        inside = [slice(None)] * 4
        inside[dim] = slice(h, h + n)
        output[tuple(inside)] = result
        for upper in (False, True):
            ids = np.arange(n - 8, n) if upper else np.arange(8)
            targets = np.arange(n, n + h) if upper else np.arange(-h, 0)
            samples = np.take(result, ids, axis=dim)
            center = 0.5 * (ids[0] + ids[-1])
            scale = 0.5 * (ids[-1] - ids[0])
            design = np.vander((ids - center) / scale, 4, increasing=True)
            target = np.vander((targets - center) / scale, 4, increasing=True)
            weights = np.linalg.lstsq(design.T, target.T, rcond=None)[0].T
            moved = np.moveaxis(samples, dim, -1)
            anchor = moved[..., 0:1]
            values = anchor + np.einsum('...j,ij->...i', moved - anchor, weights)
            dst = [slice(None)] * 4
            dst[dim] = slice(h + n, None) if upper else slice(0, h)
            output[tuple(dst)] = np.moveaxis(values, -1, dim)
        result = output
    return np.ascontiguousarray(result)


def _link_offset(link, blocks):
    """接口两侧坐标差(恒定向量)。

    重合接口:差在容差内→精确归零(拷贝坐标逐位不变,兼容已有网格);
    周期回绕接口:差=周期向量,complete_coordinates 跨该接口取 donor
    坐标时必须加上(否则回绕 halo 坐标落在对侧物理位置,度量全错);
    非恒定差(坏网格)在此即拒。
    """
    a, b = blocks[link.left.block], blocks[link.right.block]
    m = from_connection(link, a.grid, b.grid)
    ai = _face_indices(a.grid, link.left.face, link.left.start, link.left.stop)
    # round73+:部分面 1-to-1(接口拆成多个矩形,如楼梯网格)——reshape
    # 目标是**补丁**切向矩形而非整面(旧代码隐含整面假设,补丁≠整面即
    # 崩;reorder_face 只做轴置换/翻转,与补丁在面内的偏移无关)
    bi = _face_indices(b.grid, link.right.face, link.right.start, link.right.stop).reshape(
        link.right.stop[0] - link.right.start[0], link.right.stop[1] - link.right.start[1]
    )
    bi = m.inverse().reorder_face(bi, link.right.face, link.left.face).ravel()
    av = a.coordinates.reshape(3, -1)[:, _padded_indices(ai, a.grid)].T
    bv = b.coordinates.reshape(3, -1)[:, _padded_indices(bi, b.grid)].T
    delta = (av - bv).mean(axis=0)
    scales = np.maximum(coordinate_check_scales(np.asarray(a.coordinates)), 1.0)
    tol = COORD_ATOL * scales
    if np.all(np.abs(delta) <= tol):
        return np.zeros(3)
    if not np.all(np.abs((av - bv) - delta).max(axis=0) <= tol):
        raise TopologyError(
            f'Interface offset is not constant on {link.left.key}<-{link.right.key}'
        )
    return delta


def complete_coordinates(blocks, connections, boundaries):
    """无 rind 输入的完整坐标：接口 donor 优先（可跨多块），物理端用外推值。

    跨接口取 donor 坐标时按 _link_offset 平移:重合接口加精确 0,
    周期回绕接口加周期向量——回绕网格的 halo 坐标落在正确的
    周期延拓位置。
    """
    names = tuple(sorted(blocks))
    links = {n: [] for n in names}
    masks = {}
    scales = {n: coordinate_check_scales(np.asarray(b.coordinates)) for n, b in blocks.items()}
    for n in names:
        g = blocks[n].grid
        for face in FACES:
            masks[n, face] = np.zeros(
                tuple(v for d, v in enumerate(g.shape) if d != 2 - _axis(face)), dtype=bool
            )
    for p in boundaries:
        masks[p.block, p.face][tuple(slice(a, b) for a, b in zip(p.start, p.stop))] = True
    for link in connections:
        a, b = blocks[link.left.block], blocks[link.right.block]
        m = from_connection(link, a.grid, b.grid)
        offset = _link_offset(link, blocks)
        links[link.left.block].append((link.left, link.right, m, offset))
        links[link.right.block].append((link.right, link.left, m.inverse(), -offset))
    result = {n: b.coordinates.copy() for n, b in blocks.items()}

    def physical(n, face, point):
        g = blocks[n].grid
        dim = 2 - _axis(face)
        tangent = tuple(
            np.clip(p, 0, s - 1) for d, (p, s) in enumerate(zip(point, g.shape)) if d != dim
        )
        return masks[n, face][tangent]

    for target in names:
        g = blocks[target].grid
        xyz = shell_indices(g)
        ids = np.ravel_multi_index(tuple(p + g.halo for p in xyz), g.padded_shape)
        pending = [(target, xyz, ids, IndexMap(), frozenset(), np.zeros(3))]
        candidates = []
        while pending:
            name, point, dest, indices, visited, shift = pending.pop()
            b = blocks[name]
            inside = np.logical_and.reduce(
                [(p >= 0) & (p < n) for p, n in zip(point, b.grid.shape)]
            )
            terminal = ~inside
            for d, (p, n) in enumerate(zip(point, b.grid.shape)):
                terminal &= ((p >= 0) | physical(name, FACES[2 * (2 - d)], point)) & (
                    (p < n) | physical(name, FACES[2 * (2 - d) + 1], point)
                )
            for selected, priority in ((inside, 100), (terminal, 0)):
                if not selected.any():
                    continue
                here = tuple(p[selected] + b.grid.halo for p in point)
                if any(np.any(p < 0) or np.any(p >= n) for p, n in zip(here, b.grid.padded_shape)):
                    raise TopologyError('Coordinate halo route exceeds donor rind')
                source = np.ravel_multi_index(here, b.grid.padded_shape)
                values = b.coordinates.reshape(3, -1)[:, source] + shift[:, None]
                candidates.append(
                    (
                        dest[selected],
                        np.full(source.size, priority),
                        np.full(source.size, names.index(name)),
                        source,
                        values,
                        np.full(source.size, len(visited)),
                    )
                )
            if inside.all():
                continue
            if len(visited) > 2 * len(names) + 8:
                raise TopologyError('Coordinate halo route cycle')
            for recv, donor, m, offset in links[name]:
                dim = 2 - _axis(recv.face)
                use = ~inside & (
                    (point[dim] >= b.grid.shape[dim] - 1)
                    if recv.face.endswith('high')
                    else (point[dim] <= 0)
                )
                for k, d in enumerate(a for a in range(3) if a != dim):
                    lo, hi = recv.start[k], recv.stop[k]
                    use &= ((point[d] >= lo) | (lo == 0)) & (
                        (point[d] < hi) | (hi == b.grid.shape[d])
                    )
                new_indices = m.compose(indices)
                key = (donor.block, new_indices.permutation, new_indices.signs, new_indices.offset)
                if use.any() and key not in visited:
                    pending.append(
                        (
                            donor.block,
                            m.apply(tuple(p[use] for p in point)),
                            dest[use],
                            new_indices,
                            visited | {key},
                            shift + offset,
                        )
                    )
        if not candidates:
            raise TopologyError('Coordinate halo has no valid continuation')
        dest = np.concatenate([r[0] for r in candidates])
        priority = np.concatenate([r[1] for r in candidates])
        source = np.concatenate([r[3] for r in candidates])
        hops = np.concatenate([r[5] for r in candidates])
        values = np.concatenate([r[4] for r in candidates], axis=1)
        # round73+(forwadstep 部分面接口):升序 priority + 同优先级 hops
        # 升序,keep 取组尾 → 组尾=最高优先级(真实坐标)、同优先级取
        # 跳数最多者(donor 几何信息量大)。注意 keep=np.r_[~same,True]
        # 保留的是每段**末位**——排序必须升序(否则
        # 降序排序+组尾 keep 会把外推值挤掉真实值,再靠放宽覆写掩盖)
        order = np.lexsort((source, hops, priority, dest))
        dest, priority, values, hops = (dest[order], priority[order], values[:, order], hops[order])
        same = dest[1:] == dest[:-1]
        # 真实坐标路径(100)之间仍 fail closed——不一致=真网格非协调;
        # 外推路径(0)在接口补丁与物理边交界的角区天然存在多条近似路径
        # (实测 Δ~1e-2 量级,取跳数最多的一条),不再整体拒绝
        comparable = same & (priority[1:] == priority[:-1]) & (priority[1:] == 100)
        if comparable.size and np.any(
            np.abs(values[:, 1:][:, comparable] - values[:, :-1][:, comparable]).max(axis=0)
            > COORD_ATOL * scales[target][:, None]
        ):
            raise TopologyError(
                'Coordinate continuation paths disagree; supply explicit consistent rind'
            )
        keep = np.r_[~same, True]
        dest, values = dest[keep], values[:, keep]
        if not np.array_equal(np.sort(dest), np.sort(ids)):
            raise TopologyError('Incomplete coordinate halo coverage')
        result[target].reshape(3, -1)[:, dest] = values
    return result


# 多块网格输入：native mesh.json 与 CGNS/HDF5。


FORMAT = 'mooncfd-independent-affine-nodal-blocks-v1'


def _is_affine(xyz, atol=None):
    """v1 auto 的逐 zone 仿射判定（原点 + 三轴基，COORD_ATOL 严格）。"""

    origin = xyz[:, 0, 0, 0]
    basis = np.stack(
        (xyz[:, 0, 0, 1] - origin, xyz[:, 0, 1, 0] - origin, xyz[:, 1, 0, 0] - origin), axis=1
    )
    return all(
        np.allclose(
            np.diff(xyz, axis=3 - axis), basis[:, axis, None, None, None], rtol=0.0, atol=COORD_ATOL
        )
        for axis in range(3)
    )


def _affine_continuation(xyz, grid):
    """v1 _coordinates 的 affine 分支：仿射门 + 精确向量延拓。"""
    if not _is_affine(xyz):
        raise NotImplementedError(
            'Curved-grid numerical gate remains open; affine CGNS subset only'
        )
    h = grid.halo
    origin = xyz[:, 0, 0, 0]
    basis = np.stack(
        (xyz[:, 0, 0, 1] - origin, xyz[:, 0, 1, 0] - origin, xyz[:, 1, 0, 0] - origin), axis=1
    )
    z, y, x = np.ogrid[-h : grid.nz + h, -h : grid.ny + h, -h : grid.nx + h]
    padded = (
        origin[:, None, None, None]
        + basis[:, 0, None, None, None] * x
        + basis[:, 1, None, None, None] * y
        + basis[:, 2, None, None, None] * z
    )
    padded[(slice(None), *grid.interior)] = xyz
    return np.ascontiguousarray(padded)


CURVED_FORMAT = 'mooncfd-independent-supplied-curved-nodal-blocks-v1'


def _face_from_range(grid, point_range):
    """CGNS PointRange (2,3)（1 基，i/j/k = nx/ny/nz 序）→ (face, start, stop)。

    v1 _patch 语义：sizes = grid.shape[::-1]（nx,ny,nz）；切向轴取 (2,1,0)
    去掉法向——得到 (z,y)/(z,x)/(y,x) 切向序，与 grid.shape 去掉法向轴一致。
    """
    point_range = np.asarray(point_range)
    sizes = np.array(grid.shape[::-1])
    if np.any(point_range < 1) or np.any(point_range > sizes):
        raise TopologyError('PointRange exceeds vertex extents')
    normal = np.flatnonzero(point_range[0] == point_range[1])
    if len(normal) != 1:
        raise TopologyError('PointRange must describe a rectangular face')
    axis = int(normal[0])
    index = int(point_range[0, axis])
    if index not in (1, sizes[axis]):
        raise TopologyError('PointRange must lie on an exterior block face')
    tangent = [a for a in (2, 1, 0) if a != axis]
    start = tuple(int(min(point_range[:, a])) - 1 for a in tangent)
    stop = tuple(int(max(point_range[:, a])) for a in tangent)
    face = 'xyz'[axis] + ('-low' if index == 1 else '-high')
    return face, start, stop


def _boundary_type(tree, base_name, node):
    """BC 节点的 CGNS 类型名（FamilySpecified 展开 base 级 Family 的 FamBC）。"""
    if _text(_data(node)) != 'FamilySpecified':
        return _text(_data(node))
    family_name = _text(_data(_one(node, 'FamilyName_t')))
    parts = family_name.strip('/').split('/')
    if len(parts) == 2 and parts[0] == base_name:
        parts = parts[1:]
    if len(parts) != 1:
        raise TopologyError('FamilySpecified BC requires a family in the selected base')
    family = _named(tree, base_name + '/' + parts[0])
    return _text(_data(_one(family, 'FamilyBC_t')))


def _nodes(parent, label):
    """CGNS 子节点：HDF5 组，类型在 label 属性里，key 不以空格开头。"""
    return [
        v
        for k, v in parent.items()
        if not k.startswith(' ')
        and hasattr(v, 'keys')
        and _text(v.attrs.get('label', b'')) == label
    ]


def _one(parent, label, *, optional=False):
    values = _nodes(parent, label)
    if not values and optional:
        return None
    if len(values) != 1:
        raise TopologyError(f'{parent.name}: expected one {label}')
    return values[0]


def _named(parent, name, label=None):
    """按子节点 key 取节点；label 给定时校验类型属性（v1 语义）。"""
    if name not in parent:
        raise TopologyError(f'Missing node {parent.name}/{name}')
    node = parent[name]
    if label is not None and _text(node.attrs.get('label', b'')) != label:
        raise TopologyError(f'{parent.name}/{name}: label != {label}')
    return node


def _data(node, *, shape=None, integer_data=False):
    if node is None or ' data' not in node:
        raise TopologyError('Missing data payload')
    value = node[' data'][...]
    if integer_data:
        value = value.astype(np.int64)
    if shape is not None and tuple(value.shape) != tuple(shape):
        raise TopologyError(f'Data shape {value.shape} != {shape}')
    return value


def _text(value):
    """CGNS 文本：数据集或属性字节（v1 语义，尾随 NUL/空格去除）。"""
    if isinstance(value, str):
        return value.rstrip(chr(0) + ' ')
    array = np.asarray(value)
    if array.dtype.kind not in 'Siu' or (array.dtype.kind in 'iu' and array.dtype.itemsize != 1):
        raise TopologyError('CGNS text requires character bytes')
    return array.tobytes().decode('ascii').rstrip(chr(0) + ' ')


def _connection(tree, base_name, node, blocks):
    left_name = node.parent.parent.name.rsplit('/', 1)[-1]
    right_name = _text(_data(node))
    if right_name not in blocks:
        raise TopologyError('Donor zone must be in the selected base')
    left_range = _data(_named(node, 'PointRange', 'IndexRange_t'), shape=(2, 3), integer_data=True)
    right_range = _data(
        _named(node, 'PointRangeDonor', 'IndexRange_t'), shape=(2, 3), integer_data=True
    )
    lface, lstart, lstop = _face_from_range(blocks[left_name].grid, left_range)
    rface, rstart, rstop = _face_from_range(blocks[right_name].grid, right_range)
    left = FacePatch(left_name, lface, lstart, lstop)
    right = FacePatch(right_name, rface, rstart, rstop)
    transform = (
        _data(node['Transform'], shape=(3,), integer_data=True)
        if 'Transform' in node
        else np.array([1, 2, 3])
    )
    if sorted(abs(transform).tolist()) != [1, 2, 3]:
        raise NotImplementedError('Explicit complete signed CGNS Transform required')
    matrix = np.zeros((3, 3), dtype=np.int64)
    matrix[abs(transform) - 1, np.arange(3)] = np.sign(transform)
    if not np.array_equal(
        right_range[1] - right_range[0], matrix @ (left_range[1] - left_range[0])
    ):
        raise TopologyError('PointRange endpoints disagree with Transform')
    lt = [a for a in (2, 1, 0) if a != _axis(left.face)]
    rt = [a for a in (2, 1, 0) if a != _axis(right.face)]
    source_axes = np.argmax(abs(matrix), axis=1)
    if any(int(source_axes[a]) not in lt for a in rt):
        raise TopologyError('Transform maps face tangent to normal')
    permutation = tuple(lt.index(int(source_axes[a])) for a in rt)
    signs = tuple(int(matrix[a, source_axes[a]]) for a in rt)
    result = Connection(left, right, permutation, signs)
    # 校验：IndexMap 与 CGNS Transform 的法向/偏移一致（共享节点延拓）

    m = from_connection(result, blocks[left_name].grid, blocks[right_name].grid)
    expected_offset = right_range[0] - 1 - matrix @ (left_range[0] - 1)
    if not np.array_equal(m.matrix()[::-1, ::-1], matrix) or tuple(m.offset[::-1]) != tuple(
        expected_offset
    ):
        raise TopologyError('CGNS transform normal direction/offset disagrees')
    return result


def connection_closures(blocks, connections, wall_patches, coordinates):
    """识别接口端的 piecewise-straight 壁面拐角 → 张量角闭合。"""
    result = {n: [[False, False] for _ in range(3)] for n in blocks}

    def has_corner(patch):
        block = blocks[patch.block]
        g, axis = block.grid, _axis(patch.face)
        dim, h = 2 - axis, g.halo
        node = g.shape[dim] - 1 if patch.face.endswith('high') else 0
        ranges = {
            d: (a, b) for d, a, b in zip((d for d in range(3) if d != dim), patch.start, patch.stop)
        }
        for wall in wall_patches:
            if wall.block != patch.block or _axis(wall.face) == axis:
                continue
            wd = 2 - _axis(wall.face)
            wn = g.shape[wd] - 1 if wall.face.endswith('high') else 0
            wr = {
                d: (a, b)
                for d, a, b in zip((d for d in range(3) if d != wd), wall.start, wall.stop)
            }
            if not (ranges[wd][0] <= wn < ranges[wd][1] and wr[dim][0] <= node < wr[dim][1]):
                continue
            along = next(d for d in range(3) if d not in (dim, wd))
            lo, hi = max(ranges[along][0], wr[along][0]), min(ranges[along][1], wr[along][1])
            if lo >= hi:
                continue
            at = [slice(None), *g.interior]
            at[dim + 1] = slice(h + node - 4, h + node + 5)
            at[wd + 1] = slice(h + wn, h + wn + 1)
            at[along + 1] = slice(h + lo, h + hi)
            edges = np.diff(coordinates[patch.block][tuple(at)], axis=dim + 1)
            lengths = np.linalg.norm(edges, axis=0)
            if np.any(lengths == 0):
                raise TopologyError('Repeated wall coordinates at connected corner')
            directions = np.moveaxis(edges / lengths, dim + 1, -1)
            left, right = directions[..., :4], directions[..., 4:]
            straight = np.max(abs(left - left[..., -1:]), axis=(0, 3)) < 1e-7
            straight &= np.max(abs(right - right[..., :1]), axis=(0, 3)) < 1e-7
            jump = np.linalg.norm(left[..., -1] - right[..., 0], axis=0) > 1e-5
            if np.any(straight & jump):
                return True
        return False

    for link in connections:
        if not (has_corner(link.left) or has_corner(link.right)):
            continue
        for patch in (link.left, link.right):
            grid = blocks[patch.block].grid
            tangential = tuple(n for d, n in enumerate(grid.shape) if d != 2 - _axis(patch.face))
            if patch.start != (0, 0) or patch.stop != tangential:
                raise NotImplementedError(
                    'Sharp wall corner closure requires full-face connections'
                )
            result[patch.block][_axis(patch.face)][int(patch.face.endswith('high'))] = True
    return {n: tuple(tuple(pair) for pair in rows) for n, rows in result.items()}


def load_cgns(
    path,
    *,
    halo=4,
    coordinate_policy='auto',
    spacing_by_zone=None,
    boundary_labels=None,
    coordinate_check='strict',
):
    """CGNS → (Topology, corner_closures, provenance)。

    16°/24°/v24 的生产子集：结构化 zone、GridConnectivity1to1（含 Transform
    校验）、Vertex BC、无 rind 时 polynomial3 坐标 halo（三次外推 + 接口 donor）。
    """
    from types import SimpleNamespace

    import h5py

    boundary_labels = boundary_labels or {}
    path = Path(path).resolve(strict=True)
    with h5py.File(path, 'r') as tree:
        bases = _nodes(tree, 'CGNSBase_t')
        if len(bases) != 1:
            raise TopologyError('CGNS has multiple bases; set cgns.base_name')
        base = bases[0]
        base_name = base.name.rsplit('/', 1)[-1]
        if not np.array_equal(_data(base, shape=(2,), integer_data=True), [3, 3]):
            raise NotImplementedError('Only CellDimension=PhysicalDimension=3 is supported')
        zones = _nodes(base, 'Zone_t')
        zone_names = {z.name.rsplit('/', 1)[-1] for z in zones}
        if spacing_by_zone is None:
            spacing = {name: (1.0, 1.0, 1.0) for name in zone_names}
        else:
            spacing = {name: tuple(spacing_by_zone[name]) for name in zone_names}
        blocks_core = {}
        for zone in zones:
            name = zone.name.rsplit('/', 1)[-1]
            zone_shape = _data(zone, shape=(3, 3), integer_data=True)
            if not np.array_equal(zone_shape[1], zone_shape[0] - 1) or np.any(zone_shape[2] != 0):
                raise TopologyError('Invalid structured ZoneSize')
            # v1 约定：ZoneSize[0] 直接作为 Grid 参数；坐标数据形状 = grid.shape
            grid = Grid(*(int(v) for v in zone_shape[0]), halo=halo)
            coords = _one(zone, 'GridCoordinates_t')
            rind = _one(coords, 'Rind_t', optional=True)
            rind_values = (
                np.zeros(6, dtype=np.int64)
                if rind is None
                else _data(rind, shape=(6,), integer_data=True)
            )
            dimensions = tuple(
                n + int(lo) + int(hi)
                for n, (lo, hi) in zip(grid.shape, rind_values.reshape(3, 2)[::-1])
            )
            arrays = _nodes(coords, 'DataArray_t')
            names = {a.name.rsplit('/', 1)[-1] for a in arrays}
            if names != {'CoordinateX', 'CoordinateY', 'CoordinateZ'}:
                raise NotImplementedError('Explicit Cartesian CoordinateX/Y/Z required')
            core = np.stack(
                [
                    _data(_named(coords, 'Coordinate' + a, 'DataArray_t'), shape=dimensions)
                    for a in 'XYZ'
                ]
            )
            blocks_core[name] = SimpleNamespace(
                name=name,
                grid=grid,
                spacing=spacing[name],
                coordinates=core,
                curved=bool(np.any(rind_values)),
            )
        if coordinate_policy == 'auto':
            # v1 auto 三分支：有 rind→rind；无 rind 且全部 zone 仿射→affine
            # （精确延拓、无 halo>=4 门槛）；其余→polynomial3
            if any(b.curved for b in blocks_core.values()):
                coordinate_policy = 'rind'
            elif all(_is_affine(b.coordinates) for b in blocks_core.values()):
                coordinate_policy = 'affine'
            else:
                coordinate_policy = 'polynomial3'
        if coordinate_policy == 'rind':
            # 供给 rind：截取内部（v1 的切片语义）
            for zone in zones:
                name = zone.name.rsplit('/', 1)[-1]
                coords = _one(zone, 'GridCoordinates_t')
                rind = _one(coords, 'Rind_t', optional=True)
                rind_values = (
                    np.zeros(6, dtype=np.int64)
                    if rind is None
                    else _data(rind, shape=(6,), integer_data=True)
                )
                if np.any(rind_values < halo):
                    raise TopologyError('Supplied rind does not cover the requested halo')
                grid = blocks_core[name].grid
                slices = tuple(
                    slice(int(lo) - halo, int(lo) + n + halo)
                    for n, (lo, hi) in zip(grid.shape, rind_values.reshape(3, 2)[::-1])
                )
                blocks_core[name].coordinates = np.ascontiguousarray(
                    blocks_core[name].coordinates[(slice(None), *slices)]
                )
        elif coordinate_policy == 'polynomial3' and any(b.curved for b in blocks_core.values()):
            raise ValueError('Choose rind policy for a file with coordinate rind')
        if coordinate_policy != 'affine' and halo < 4:
            raise ValueError('Curved coordinate policies require halo >=4')
        # 坐标 halo：affine 精确延拓（逐 zone 仿射门）；其余无 rind 的
        # 曲网格 core 外推 → 接口 donor 覆写
        for name, b in blocks_core.items():
            if b.curved:
                continue
            if coordinate_policy == 'affine':
                b.coordinates = _affine_continuation(b.coordinates, b.grid)
            else:
                b.coordinates = polynomial_extension(np.ascontiguousarray(b.coordinates), b.grid)
        # 连接与 BC
        links, patches, used_labels, wall_patches = [], [], set(), []
        for zone in zones:
            name = zone.name.rsplit('/', 1)[-1]
            connectivity = _one(zone, 'ZoneGridConnectivity_t')
            for node in _nodes(connectivity, 'GridConnectivity1to1_t'):
                links.append(_connection(tree, base_name, node, blocks_core))
        for zone in zones:
            name = zone.name.rsplit('/', 1)[-1]
            bc = _one(zone, 'ZoneBC_t')
            for node in _nodes(bc, 'BC_t'):
                # 标签键是 family 名（v1: boundary_labels[(zone, bc_node)] = label
                # 由 config 的 boundary_mapping 键即 family 标签驱动——实际 v1 用
                # FamilyName 解析出的标签作为键）。16° 的 dom-N 节点名不是标签；
                # 用 FamBC 的 FamilyName 文本。
                family = _one(node, 'FamilyName_t')
                label = _text(_data(family))
                if label not in boundary_labels:
                    raise TopologyError(
                        f'No explicit boundary label mapping for family {label!r} '
                        f'({name}/{node.name.rsplit("/", 1)[-1]})'
                    )
                used_labels.add(label)
                location = _one(node, 'GridLocation_t')
                if _text(_data(location)) != 'Vertex':
                    raise NotImplementedError('Only vertex BC PointRange is supported')
                grid = blocks_core[name].grid
                face, start, stop = _face_from_range(
                    grid, _data(_named(node, 'PointRange', 'IndexRange_t'), integer_data=True)
                )
                patch = FacePatch(name, face, start, stop, label)
                patches.append(patch)
                if _boundary_type(tree, base_name, node).startswith('BCWall'):
                    wall_patches.append(patch)
        if used_labels != set(boundary_labels):
            raise TopologyError('Unused/unknown boundary mapping keys')
        # 坐标 halo：接口 donor 覆写（外推已就位）→ 角闭合
        blocks = {
            n: MeshBlock(n, b.grid, b.spacing, b.coordinates, curved=True)
            for n, b in blocks_core.items()
        }
        coordinates = complete_coordinates(blocks, tuple(links), tuple(patches))
        blocks = {
            n: MeshBlock(n, b.grid, b.spacing, coordinates[n], curved=True)
            for n, b in blocks.items()
        }
        closures = connection_closures(blocks, tuple(links), wall_patches, coordinates)
        topology = Topology(blocks, tuple(links), tuple(patches), coordinate_check=coordinate_check)
    provenance = {'cgns/' + path.name: hashlib.sha256(path.read_bytes()).hexdigest()}
    if any(any(pair) for pair in (closures[n] for n in closures)):
        provenance['geometry/connected_wall_corner'] = hashlib.sha256(
            b'curl-cd8-segment-faces-v1'
        ).hexdigest()
    return topology, closures, provenance


# native json
def load_mesh_json(manifest, *, coordinate_check='strict', single_regions=None):
    """读取原生拓扑。直接单块配置用自己的物理分段，保留清单的块和连接。"""
    manifest = Path(manifest).resolve(strict=True)
    content = manifest.read_bytes()
    data = json.loads(content.decode('utf-8'))
    if data['format'] not in (FORMAT, CURVED_FORMAT):
        raise TopologyError('Not a supported independent-block input format')
    if single_regions is not None and len(data['blocks']) != 1:
        raise TopologyError('A single-block configuration requires exactly one mesh block')
    curved = data['format'] == CURVED_FORMAT
    blocks = []
    for record in data['blocks']:
        grid = Grid(*record['shape_zyx'][::-1], halo=record['halo'])
        raw = (manifest.parent / record['coordinates']).read_bytes()
        if hashlib.sha256(raw).hexdigest() != record['sha256']:
            raise TopologyError('Coordinate artifact hash changed')
        with np.load(manifest.parent / record['coordinates']) as arrays:
            coordinates = arrays['coordinates']
        blocks.append(
            MeshBlock(
                record['name'], grid, tuple(record['spacing_xyz']), coordinates, curved=curved
            )
        )
    connections = tuple(
        Connection(
            FacePatch(
                c['left']['block'],
                c['left']['face'],
                tuple(c['left']['start']),
                tuple(c['left']['stop']),
            ),
            FacePatch(
                c['right']['block'],
                c['right']['face'],
                tuple(c['right']['start']),
                tuple(c['right']['stop']),
            ),
            tuple(c['tangential_permutation']),
            tuple(c['tangential_signs']),
        )
        for c in data['connections']
    )
    if single_regions is None:
        patches = tuple(
            FacePatch(p['block'], p['face'], tuple(p['start']), tuple(p['stop']), p['label'])
            for p in data['boundaries']
        )
    else:
        patches = tuple(
            FacePatch(blocks[0].name, r.face, r.start, r.stop, label)
            for label, r in single_regions.items()
        )
    # Topology 要求 name -> MeshBlock 的 mapping（__post_init__ 调 .values()）
    topology = Topology(
        {b.name: b for b in blocks}, connections, patches, coordinate_check=coordinate_check
    )
    closures = ((False, False),) * 3
    provenance = {'manifest/' + manifest.name: hashlib.sha256(content).hexdigest()}
    return topology, {b.name: closures for b in blocks}, provenance


# A1 Native 单块。主机装配 CD6 物理度量和周期路由。
def cut(a, axis, offset=0):
    at = [slice(None)] * a.ndim
    at[-1 - axis] = slice(4 + offset, a.shape[-1 - axis] - 4 + offset)
    return a[tuple(at)]


def core_line(field, axis):
    at = [slice(None)] * (field.ndim - 3) + [slice(4, -4)] * 3
    at[-1 - axis] = slice(None)
    return np.moveaxis(field[tuple(at)], -1 - axis, -1)


def cd6(xyz, axis, h):
    a = core_line(xyz, axis)

    def diff(k):
        return a[..., 4 + k : -4 + k] - a[..., 4 - k : -4 - k]

    d = (45 * diff(1) - 9 * diff(2) + diff(3)) / 60 / h
    return np.moveaxis(d, -1, 3 - axis)


def metrics(derivatives):
    i, j, k = derivatives
    area = np.stack([np.cross(u, v, axis=0) for u, v in ((j, k), (k, i), (i, j))])
    jac = i[0] * area[0, 0] + j[0] * area[1, 0] + k[0] * area[2, 0]
    if not np.all(np.isfinite(jac) & (jac > 0)):
        raise ValueError('mesh determinant must be finite and positive')
    return area, jac


def geometry(mesh, xyz, dtype):
    (block,) = mesh['blocks']
    nz, ny, nx = block['shape_zyx']
    (link,) = mesh['connections']
    if (
        link['tangential_permutation'] != [0, 1]
        or link['tangential_signs'] != [1, 1]
        or {link[k]['face'] for k in ('left', 'right')} != {'z-high', 'z-low'}
        or any(
            link[k]['start'] != [0, 0]
            or link[k]['stop'] != [ny, nx]
            or link[k]['block'] != block['name']
            for k in ('left', 'right')
        )
    ):
        raise NotImplementedError('A1 expects one full z self-connection')
    spacing = block['spacing_xyz']
    check_identity(curl_area(xyz, spacing), spacing)
    area, jac = metrics([cd6(xyz, i, h) for i, h in enumerate(spacing)])
    padded = np.pad(area, ((0, 0), (0, 0), (4, 4), (4, 4), (4, 4)), mode='edge')
    periodic = np.arange(-4, nz + 4, dtype=np.int32) % (nz - 1)
    for dest in (slice(0, 4), slice(-4, None)):
        padded[:, :, dest, 4:-4, 4:-4] = area[:, :, periodic[dest]]
    return (
        DeviceGeometry(
            padded.astype(dtype),
            (1 / jac).astype(dtype),
            jac.astype(dtype),
            np.array(spacing, dtype),
        ),
        periodic,
    )


def inlet_plan(mesh, xyz, cfg, periodic, dtype):
    (block,) = mesh['blocks']
    nz, ny, nx = block['shape_zyx']
    mapping = cfg['boundary_mapping']
    spec = cfg['inflow']
    expected = {
        'x-low': 'supersonic_inlet',
        'x-high': 'extrapolation',
        'y-low': 'wall',
        'y-high': 'extrapolation',
    }
    labels = {p['face']: p['label'] for p in mesh['boundaries']}
    if (
        len(mesh['boundaries']) != 4
        or labels['x-low'] != spec['label']
        or {k: mapping[v]['type'] for k, v in labels.items()} != expected
    ):
        raise ValueError('A1 needs one inlet, one wall and two extrapolation faces')
    for p in mesh['boundaries']:
        if (
            p['start'] != [0, 0]
            or p['stop'] != [nz, ny if p['face'][0] == 'x' else nx]
            or p['block'] != block['name']
        ):
            raise ValueError('A1 requires complete physical faces')
    wall = mapping[labels['y-low']]['parameters']['temperature']
    if (
        not np.isfinite(wall)
        or not wall > 0
        or not np.isclose(wall, spec['wall_temperature'], rtol=1e-12, atol=1e-12)
        or not np.isfinite(spec['delta99_inlet'])
        or not spec['delta99_inlet'] > 0
    ):
        raise ValueError('Recycling requires a matching positive wall temperature and thickness')
    x, y, z = xyz[:, 4:-4, 4:-4, 4:-4]
    xi, xr = spec['x_inlet'], spec['x_recycle']
    if not np.isfinite(xyz[0]).all() or not np.isfinite([xi, xr]).all():
        raise ValueError('Non-finite inlet or recycling station')
    dist = np.abs(x[0, 0] - xr)
    i = int(dist.argmin())
    if (
        abs(x[0, 0, 0] - xi) > 1e-9 * max(1, abs(xi))
        or not 4 <= i <= nx - 5
        or dist[i] >= min(abs(np.diff(x[0, 0])).min(), 1e-6 * max(1, abs(xr)))
    ):
        raise ValueError('Inlet or recycling station outside valid grid planes and friction window')
    if any(np.ptp(a) > 1e-9 * max(1, abs(a.mean())) for a in (x[..., 0], x[..., i])):
        raise ValueError('Inlet and recycling planes must be constant x')
    if any(
        not np.allclose(a[..., 0], a[..., i], rtol=0, atol=1e-9) for a in (y, z)
    ) or not np.allclose(
        y,
        y[:1, :, :1],
        rtol=1e-9,
        atol=1e-9 * max(abs(y).max(), 1e-30 if dtype == np.float32 else 1e-300),
    ):
        raise ValueError('Inconsistent recycling plane or non-extruded y grid')
    yline = y[0, :, 0] - y[0, 0, 0]
    if not (np.diff(yline) > 0).all():
        raise ValueError('inflow y core line must be strictly increasing')
    state = mapping[spec['label']]['parameters']['state']
    return BoundaryPlan(dtype(wall), np.array(state, dtype), periodic, np.int32(i)), yline


FACE = np.asarray((-3, 29, -139, 533, 533, -139, 29, -3)) / 840.0


def curl_area(xyz, spacing):
    # 局部坐标差消去大平移。每个轴向的面积只需两个横向导数。
    coeff = np.r_[0.0, FACE] - np.r_[FACE, 0.0]

    def derivative(a):
        center = cut(xyz, a)
        result = np.zeros_like(center)
        for shift in (-4, -3, -2, -1, 1, 2, 3, 4):
            result += coeff[shift + 4] / spacing[a] * (cut(xyz, a, shift) - center)
        return result

    area = []
    for i, j, k in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
        center = cut(cut(xyz, k), j)
        slab = np.zeros_like(center)
        for outer, inner, sign in ((j, k, 1), (k, j, -1)):
            dx = derivative(inner)
            along = cut(xyz, inner)
            for shift in (-4, -3, -2, -1, 1, 2, 3, 4):
                cross = np.cross(cut(along, outer, shift) - center, cut(dx, outer, shift), axis=0)
                slab += sign * 0.5 * coeff[shift + 4] / spacing[outer] * cross
        pad = [(0, 0)] * 4
        pad[3 - j] = pad[3 - k] = (4, 4)
        area.append(np.pad(slab, pad, mode='edge'))
    return np.stack(area)


def check_identity(area, spacing):
    faces = []
    for i in range(3):
        row = core_line(area[i], i)
        n = row.shape[-1] - 7
        anchor = row[..., 3 : 3 + n]
        face = anchor + sum(w * (row[..., j : j + n] - anchor) for j, w in enumerate(FACE))
        faces.append(np.moveaxis(face, -1, 3 - i))
    scale = np.maximum.reduce(
        [
            np.maximum(
                np.abs(f).max(0).take(range(f.shape[3 - i] - 1), axis=2 - i),
                np.abs(f).max(0).take(range(1, f.shape[3 - i]), axis=2 - i),
            )
            for i, f in enumerate(faces)
        ]
    )
    if not np.all(np.isfinite(scale) & (scale > 0)):
        raise ValueError('Invalid conservative face metric scale')
    residual = sum(np.diff(f, axis=3 - i) / scale / spacing[i] for i, f in enumerate(faces))
    if not np.max(abs(residual)) <= 1e-12:
        raise ValueError('Supplied coordinate metric identity exceeds 1e-12')
