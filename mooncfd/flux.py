"""无黏通量、界面重构、传感器和散度。"""

from functools import partial, reduce
from math import prod
from operator import and_, truediv
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from . import backend as runtime_backend
from . import bc as boundary_ops
from . import config as settings_api
from . import grid as mesh_grid
from . import schemes as reconstruction
from . import variables as flow_vars
from . import viscous as viscous_ops


def _tile_any(mask):
    """Mosaic 一组线程共用一个条件，整组跳过无用计算。"""
    return jnp.max(mask.astype(jnp.int32)) != 0


# Steger–Warming 分裂。所有方向共用相同的整场公式。
def sw_node(p, area, gamma, mach, epsilon, segmented, div, *, coeff=None):
    root = flow_vars.sqrt if segmented else jnp.sqrt
    rho, v = p[0], p[1:4]
    c = div(root(p[4]), mach) if coeff is None else root(p[4]) * coeff[0]
    mag = root(flow_vars.dot(area, area))
    dv = tuple(c * (x * div(1, mag) if segmented else div(x, mag)) for x in area)
    slow = tuple(x - y for x, y in zip(v, dv))
    fast = tuple(x + y for x, y in zip(v, dv))
    un = flow_vars.dot(v, area)
    eigen = un, un - c * mag, un + c * mag

    def spectral_radius(x):
        return root(x * x + epsilon**2)

    if p[0].dtype == jnp.float64 and jax.default_backend() == 'gpu' and jnp.ndim(epsilon) == 0:
        # 未平滑的分裂取 |λ|。平方可能下溢或上溢时仍执行原算式。
        safe = jnp.ones_like(un, dtype=jnp.bool_)
        for x in eigen:
            safe &= (x == 0) | ((abs(x) >= 2.0**-511) & (abs(x) < 2.0**512))
        use_abs = (epsilon == 0) & safe

        def mixed_radius():
            return tuple(jnp.where(use_abs, abs(x), spectral_radius(x)) for x in eigen)

        if coeff is None:
            radius = mixed_radius()
        else:
            radius = jax.lax.cond(_tile_any(~use_abs), mixed_radius, lambda: tuple(map(abs, eigen)))
    else:
        radius = tuple(map(spectral_radius, eigen))
    positive = tuple(0.5 * (x + r) for x, r in zip(eigen, radius))
    g = gamma
    thermal = (div(3 - g, 2 * (g - 1)) if coeff is None else coeff[1]) * c * c
    if segmented:
        scale = rho * (div(1, 2 * g) if coeff is None else coeff[2])
    else:
        scale = div(rho, 2 * g)

    def branch(l):
        advection = 2 * (g - 1) * l[0]
        mass = advection + l[1] + l[2]
        momentum = (advection * x + l[1] * y + l[2] * z for x, y, z in zip(v, slow, fast))
        if segmented:
            energy = (
                l[0] * ((g - 1) * flow_vars.dot(v, v))
                + l[1] * (0.5 * flow_vars.dot(slow, slow))
                + l[2] * (0.5 * flow_vars.dot(fast, fast))
            )
        else:
            energy = 0.5 * (
                advection * flow_vars.dot(v, v)
                + l[1] * flow_vars.dot(slow, slow)
                + l[2] * flow_vars.dot(fast, fast)
            )
        energy += thermal * (l[1] + l[2])
        return tuple(scale * x for x in (mass, *momentum, energy))

    return branch(positive), branch(tuple(x - y for x, y in zip(eigen, positive)))


def split(p, area, gas, *, segmented=False):
    rows = sw_node(p, area, gas.gamma, gas.mach, gas.epsilon, segmented, truediv)
    return tuple(jnp.stack(row) for row in rows)


def basis(p, area, gas):
    def avg(a):
        return 0.5 * (a[..., 3:-4] + a[..., 4:-3])

    return characteristic(avg(p[1:4]), avg(jnp.sqrt(p[4]) / gas.mach), avg(area), gas)


def characteristic(v, c, a, gas, segmented=False):
    root = flow_vars.sqrt if segmented else jnp.sqrt
    n = a / root(flow_vars.dot(a, a))
    zero = jnp.zeros_like(c)
    choose = abs(n[2]) <= abs(n[1])
    l = jnp.stack(
        (
            -jnp.where(choose, n[1], n[2]),
            jnp.where(choose, n[0], zero),
            jnp.where(choose, zero, n[0]),
        )
    )
    l = l / root(flow_vars.dot(l, l))
    m = jnp.cross(n, l, axis=0)
    k = (gas.gamma - 1) / (c * c)
    un, ul, um = flow_vars.dot(v, n), flow_vars.dot(v, l), flow_vars.dot(v, m)
    e = 0.5 * flow_vars.dot(v, v)
    h = e + 1 / k
    one = jnp.ones_like(c)
    half_inverse = 1 / (2 * c)
    acoustic = 0.5 * k * e + half_inverse * un
    momentum = -half_inverse * n - 0.5 * k * v
    minus = (
        (acoustic, *momentum, 0.5 * k)
        if segmented
        else (0.5 * (k * e + un / c), *(-0.5 * (n / c + k * v)), 0.5 * k)
    )
    plus = (
        (acoustic - 2 * half_inverse * un, *(2 * half_inverse * n + momentum), 0.5 * k)
        if segmented
        else (0.5 * (k * e - un / c), *(0.5 * (n / c - k * v)), 0.5 * k)
    )
    left = jnp.stack(
        (
            jnp.stack((1 - k * e, *(k * v), -k)),
            jnp.stack((-ul, *l, zero)),
            jnp.stack((-um, *m, zero)),
            jnp.stack(minus),
            jnp.stack(plus),
        )
    )
    columns = jnp.stack(
        (
            jnp.stack((one, *v, e)),
            jnp.stack((zero, *l, ul)),
            jnp.stack((zero, *m, um)),
            jnp.stack((one, *(v - c * n), h - c * un)),
            jnp.stack(
                (one, *(2 * v - (v - c * n)), 2 * h - (h - c * un))
                if segmented
                else (one, *(v + c * n), h + c * un)
            ),
        )
    )
    return left, jnp.swapaxes(columns, 0, 1)


def projection(left, fp, fm, axis):
    n = left.shape[-1] - 1

    def samples(f, positive):
        row = flow_vars.line(f, axis)
        start, step = (3, 1) if positive else (4, -1)
        return jnp.stack(
            [row[..., start + step * k : start + step * k + n + 1] for k in range(-2, 3)]
        )

    pair = jnp.stack((samples(fp, True), samples(fm, False)), axis=1)
    # 固定五分量的特征变换。避免每个界面调度小矩阵 GEMM 及其工作区。
    return jnp.sum(left * pair[:, :, None], axis=3)


def euler(p, area, gas):
    rho, v, t = p[0], p[1:4], p[4]
    pressure = rho * t / gas.denominator
    un = flow_vars.dot(area, v)
    mass = rho * un
    energy = (rho * (gas.cv * t + 0.5 * flow_vars.dot(v, v)) + pressure) * un
    return jnp.stack((mass, *(mass * v + pressure * area), energy))


def divergence(rhs, faces, geo, axis):
    if axis == 2:
        faces = jnp.concatenate((faces[:, :, :-2], faces[:, :, :2]), axis=2)
    for f in faces:
        rhs = rhs - geo.inverse * jnp.diff(f, axis=-1 - axis) / geo.spacing[axis]
    return rhs


def endpoints(rhs, p, faces, geo, gas, inlet, axis):
    if axis == 2:
        return rhs
    area = flow_vars.line(geo.area[axis], axis)[..., 4:-4]
    values = flow_vars.line(p, axis)[..., 4:-4]
    inv = jnp.moveaxis(geo.inverse, -1 - axis, -1)
    pos, neg = jnp.moveaxis(faces, -1 - axis, -1)
    rows = jnp.moveaxis(rhs, -1 - axis, -1)

    def endpoint(i, j, sign, state):
        flux = euler(state, area[..., i], gas)
        delta = 2 * flux - pos[..., j] - neg[..., j] - pos[..., i] - neg[..., i]
        return rows[..., i] + sign * inv[..., i] * delta / geo.spacing[axis]

    # y-low 等温静止壁的速度已投影为零，Euler 通量只剩压力。
    low = endpoint(0, 1, 1, inlet if axis == 0 else values[..., 0])
    high = endpoint(-1, -2, -1, values[..., -1])
    return jnp.moveaxis(
        jnp.concatenate((low[..., None], rows[..., 1:-1], high[..., None]), axis=-1), -1, -1 - axis
    )


def _periodic_masks(shape, axis):
    # 单块回收入口。y 低端使用镜像，z 两端均为周期延拓。
    tangent = tuple(n for i, n in enumerate(shape) if i != 2 - axis)
    return tuple(jnp.full(tangent, flag) for flag in (axis == 0, axis != 2))


def inviscid_rhs(p, geo, gas, inlet):
    rhs = jnp.zeros_like(p[:, 4:-4, 4:-4, 4:-4])
    for i in range(3):
        faces = _split_faces(p, geo.area, gas, None, i, segmented_split=False)
        rhs = divergence(rhs, faces, geo, i)
        rhs = endpoints(rhs, p, faces, geo, gas, inlet, i)
    return rhs


# 分裂通量和黏性散度的分段闭合、张量交换前后的计算。
@jax.jit
def speed(p, area, gas):
    return jnp.max(
        abs(flow_vars.dot(p[1:4], area))
        + flow_vars.sqrt(p[4]) / gas.mach * flow_vars.sqrt(flow_vars.dot(area, area))
    )


@partial(jax.jit, static_argnames=('axis', 'characteristic', 'scheme', 'scaled', 'style'))
def produce(
    p,
    geo,
    gas,
    masks,
    axis,
    characteristic,
    scheme='WENO5',
    scaled=False,
    alpha=None,
    marks=None,
    style=0,
    local=None,
):
    h = (p.shape[-1] - geo.inverse.shape[-1]) // 2
    faces = _split_faces(
        p, geo.area, gas, masks, axis, characteristic, scheme, scaled, alpha, marks, style, h
    )
    if local is None:
        return faces
    rhs, ends, policy = local
    return finish(rhs, p, geo, gas, faces, ends, policy, axis)


@partial(jax.jit, static_argnames=('axis',))
def finish(rhs, p, geo, gas, faces, ends, conservative_open, axis, boundary_area=None):
    if rhs is None:
        rhs = jnp.zeros((5, *geo.inverse.shape), p.dtype)
    dh = geo.spacing[axis]
    reciprocal = 1 / dh if faces.dtype == jnp.float64 else None
    for f in faces:
        delta = geo.inverse * jnp.diff(f, axis=-1 - axis)
        rhs = rhs - (delta * reciprocal if reciprocal is not None else delta / dh)
    snap = faces[0, 0] if len(faces) == 1 or ends is None else faces[0, 0] + faces[1, 0]
    if ends is None or not any(ends):
        return rhs, snap
    h = (p.shape[-1] - rhs.shape[-1]) // 2
    if boundary_area is None:
        area = flow_vars.line(flow_vars.trim(geo.area[axis], h), axis)[..., 4:-4]
    values = flow_vars.line(flow_vars.trim(p, h), axis)[..., 4:-4]
    inverse = jnp.moveaxis(geo.inverse, -1 - axis, -1)
    pos = jnp.moveaxis(faces[0], -1 - axis, -1)
    neg = jnp.moveaxis(faces[1], -1 - axis, -1) if len(faces) == 2 else jnp.zeros_like(pos)
    dim = rhs.ndim - 1 - axis

    def correction(i, j, s, plan):
        kind, mean = plan
        solid = (kind == 0) | (kind == 1)
        v = jnp.where(kind == 2, mean, values[..., i])
        a = area[..., i] if boundary_area is None else boundary_area[i]
        flux = euler(v, a, gas)
        pressure = v[0] * v[4] / gas.denominator
        zero = jnp.zeros_like(pressure)
        flux = jnp.where(solid, jnp.stack((zero, *(pressure * a), zero)), flux)
        delta = 2 * flux - pos[..., j] - neg[..., j] - pos[..., i] - neg[..., i]
        return jnp.where(
            solid | ((kind >= 0) & conservative_open),
            s * inverse[..., i] * delta / dh,
            0.0,
        )

    # 只更新有边界条件的端面，避免把内区和两端重新拼成整场。
    for i, j, sign, plans in ((0, 1, 1, ends[0]), (-1, -2, -1, ends[1])):
        if plans:
            edge = jax.lax.index_in_dim(rhs, i, axis=dim, keepdims=False)
            for plan in plans:
                edge += correction(i, j, sign, plan)
            rhs = jax.lax.dynamic_update_index_in_dim(rhs, edge, i, axis=dim)
    return rhs, snap


# 按 ZYX 排列的面网格及其节点切片。
def shape(p, axis):
    return tuple(n - 8 + (i == 2 - axis) for i, n in enumerate(p.shape[1:]))


def index(a, dims):
    return jnp.arange(dims[a], dtype=jnp.int32).reshape(
        tuple(n if i == a else 1 for i, n in enumerate(dims))
    )


def node(dims, a, offset, direction=None, shift=0):
    """面 f 左右节点对应偏移 -1、0。传感器还会读取两侧的六邻点。"""
    start = [4, 4, 4]
    start[a] += offset
    if direction is not None:
        start[2 - direction] += shift
    return tuple(slice(i, i + n) for i, n in zip(start, dims))


def branches(flux, compact):
    return flux[None] if compact else jnp.stack((flux, jnp.zeros_like(flux)))


# SW/LF 共用的单面运算。空间维始终按 Z、Y、X 排列。
def _basis(read, mach, gamma, segmented, div):
    root = flow_vars.sqrt if segmented else jnp.sqrt

    def avg(f, d):
        return 0.5 * (read(f, d, -1) + read(f, d, 0))

    v = tuple(avg(0, d) for d in (1, 2, 3))
    shared = jax.default_backend() == 'gpu' and mach.dtype == jnp.float64
    if shared:
        c = (root(read(0, 4, -1)) + root(read(0, 4, 0))) * (0.5 / mach)
    else:
        c = 0.5 * (div(root(read(0, 4, -1)), mach) + div(root(read(0, 4, 0)), mach))
    a = tuple(avg(1, d) for d in range(3))
    return _characteristic(v, c, a, gamma, segmented, div, shared_norm=shared)


@jax.jit(static_argnames=('segmented', 'div', 'shared_norm'))
def _characteristic(v, c, a, gamma, segmented, div, shared_norm=False):
    root = flow_vars.sqrt if segmented else jnp.sqrt

    def unit(x, *, preserve_order=False):
        mag = root(flow_vars.dot(x, x))
        if shared_norm and not preserve_order:
            reciprocal = div(1, mag)
            return tuple(t * reciprocal for t in x)
        return tuple(div(t, mag) for t in x)

    # 切向基选择比较归一化后的两个分量。保留原除法以免临界点换基。
    n = unit(a, preserve_order=True)
    zero, one = jnp.zeros_like(c), jnp.ones_like(c)
    choose = abs(n[2]) <= abs(n[1])
    l = unit(
        (
            -jnp.where(choose, n[1], n[2]),
            jnp.where(choose, n[0], zero),
            jnp.where(choose, zero, n[0]),
        )
    )
    m = tuple(n[d - 2] * l[d - 1] - n[d - 1] * l[d - 2] for d in range(3))
    if shared_norm:
        inv_c = div(1, c)
        k = (gamma - 1) * inv_c * inv_c
    else:
        k = div(gamma - 1, c * c)
    un, ul, um = flow_vars.dot(v, n), flow_vars.dot(v, l), flow_vars.dot(v, m)
    e = 0.5 * flow_vars.dot(v, v)
    h = e + (c * c * div(1, gamma - 1) if shared_norm else div(1, k))
    slow = tuple(x - c * y for x, y in zip(v, n))
    if segmented:
        inv = 0.5 * inv_c if shared_norm else div(1, 2 * c)
        ac = 0.5 * k * e + inv * un
        mom = tuple(-inv * x - 0.5 * k * y for x, y in zip(n, v))
        minus = (ac, *mom, 0.5 * k)
        plus = (ac - 2 * inv * un, *(2 * inv * x + y for x, y in zip(n, mom)), 0.5 * k)
        fast = tuple(2 * x - y for x, y in zip(v, slow))
        energy = 2 * h - (h - c * un)
    else:
        minus = (
            0.5 * (k * e + div(un, c)),
            *(-0.5 * (div(x, c) + k * y) for x, y in zip(n, v)),
            0.5 * k,
        )
        plus = (
            0.5 * (k * e - div(un, c)),
            *(0.5 * (div(x, c) - k * y) for x, y in zip(n, v)),
            0.5 * k,
        )
        fast = tuple(x + c * y for x, y in zip(v, n))
        energy = h + c * un
    left = ((1 - k * e, *(k * x for x in v), -k), (-ul, *l, zero), (-um, *m, zero), minus, plus)
    columns = (
        (one, *v, e),
        (zero, *l, ul),
        (zero, *m, um),
        (one, *slow, h - c * un),
        (one, *fast, energy),
    )
    return left, tuple(zip(*columns))


@jax.jit
def _project(row, state):
    result = row[0] * state[0]
    for x, y in zip(row[1:], state[1:]):
        result = result + x * y
    return result


def _weno5_active(stencil, basis):
    """超声速区的一支可能全零。迎风质量通量整组为零时才检查完整模板。"""

    def check_stencil():
        zeros = reduce(and_, (x == 0 for row in stencil for x in row))
        if basis:
            # 非有限特征基仍走原投影路径。
            zeros &= reduce(
                and_, (abs(x) <= jnp.finfo(x.dtype).max for x in jax.tree.leaves(basis))
            )
        return _tile_any(~zeros)

    nonzero = _tile_any(stencil[2][0] != 0)
    return jax.lax.cond(nonzero, lambda: nonzero, check_stencil)


def _local(read, idx, n, lo, hi, mach, gamma, level, options, div, *, tiled=False):
    characteristic, scheme, scaled, style, segmented = options
    gpu_double = jax.default_backend() == 'gpu' and mach.dtype == jnp.float64
    if characteristic:
        left, right = _basis(read, mach, gamma, segmented, div)
    scale = None
    if scaled:

        def length(t):
            a = tuple(read(1, d, t) for d in range(3))
            return flow_vars.sqrt(flow_vars.dot(a, a))

        scale = 0.5 * (length(-1) + length(0))
    radius = _radius(scheme)
    width = radius if level is None else jnp.where(level == 3, 3, 4)
    close = (lo & (idx < width)) | (hi & (idx > n - width))
    low, high = (idx == 0) & lo, (idx == n) & hi
    linear = level == 1 if style == 2 else None
    fast_fifth = tiled and gpu_double and segmented and scheme == 'WENO5' and not scaled
    for sign in range(2):
        starts = (idx - t if sign else idx - 3 + t for t in range(3))
        valid = tuple((((q >= 0) | ~lo) & ((q + 2 < n) | ~hi)) | low | high for q in starts)
        # 两支都把迎风点放在槽 3。格式不需要的槽不读节点。
        samples = tuple(
            (
                tuple(read(2 + sign, d, -t if sign else t - 1) for d in range(5))
                if 1 - radius <= t <= radius
                else None
            )
            for t in range(-3, 5)
        )

        def component(d):
            v = tuple(s[d] if s is not None else None for s in samples)
            if characteristic:
                # 两条剪切波的能量系数恒为零。跳过零项也避免为其占用乘加单元。
                row = left[d][:4] if gpu_double and d in (1, 2) else left[d]
                projected = tuple(_project(row, s) if s is not None else None for s in samples)
                v = (
                    tuple(jnp.where(linear, x, y) for x, y in zip(v, projected))
                    if style == 2
                    else projected
                )
            if fast_fifth:
                # 复用相邻差计算三个光滑度指标。
                return reconstruction.weno5_value(
                    v[1:6], valid, div, madd=lambda x, y, z: x * y + z
                )
            if not segmented and scheme == 'WENO5' and scale is None:
                return reconstruction.weno5_value(v[1:6], valid, div, segmented=False)
            return reconstruction.value(v, scheme, valid, close, scale, level, style, div)

        # 子模板有效性按面判定，五个分量共用同一组掩码。
        if (
            not tiled
            and segmented
            and characteristic
            and mach.dtype == jnp.float32
            and (scheme == 'WENO7_SYMBO' or level is not None)
        ):
            # 五个分量共用投影和重构的循环体。
            def append(i, previous):
                row = jax.lax.switch(i, tuple(lambda row=row: row for row in left))
                v = tuple(_project(row, s) for s in samples)
                if style == 2:
                    raw = jax.lax.switch(
                        i, tuple(lambda d=d: tuple(s[d] for s in samples) for d in range(5))
                    )
                    v = tuple(jnp.where(linear, x, y) for x, y in zip(raw, v))
                reconstructed = reconstruction.value(
                    v, scheme, valid, close, scale, level, style, div
                )
                return (*previous[1:], reconstructed)

            result = jax.lax.fori_loop(
                jnp.int32(0), jnp.int32(5), append, (jnp.zeros_like(samples[3][0]),) * 5
            )
        elif fast_fifth:
            basis = (left, right) if characteristic else ()
            result = jax.lax.cond(
                _weno5_active(samples[1:6], basis),
                lambda: tuple(component(d) for d in range(5)),
                lambda: (samples[3][0],) * 5,
            )
        else:
            result = tuple(component(d) for d in range(5))
        if characteristic:
            if gpu_double:
                # 右特征矩阵的密度行恒为 (1, 0, 0, 1, 1)。
                density = result[0] + result[3] + result[4]
                back = (density, *(_project(row, result) for row in right[1:]))
            else:
                back = tuple(_project(row, result) for row in right)
            result = (
                tuple(jnp.where(linear, x, y) for x, y in zip(result, back)) if style == 2 else back
            )
        for d, r in enumerate(result):
            if scheme == 'WENO3':
                inward = hi & (idx == n - 1) if sign else lo & (idx == 1)
                r = jnp.where(inward, 0.5 * (samples[3][d] + samples[4][d]), r)
            yield (
                sign,
                d,
                jnp.where(low, read(2 + sign, d, 0), jnp.where(high, read(2 + sign, d, -1), r)),
            )


def reconstruct(
    p,
    area,
    fp,
    fm,
    gas,
    axis,
    masks=None,
    characteristic=True,
    scheme='WENO5',
    scaled=False,
    marks=None,
    style=0,
):
    a = 2 - axis
    dims = [s - 8 for s in p.shape[1:]]
    n = dims[a]
    dims[a] += 1
    options = characteristic, scheme, scaled, style, masks is not None
    if masks is None:
        masks = _periodic_masks(dims, axis)
    fields = p, area, fp, fm
    origins = tuple(
        tuple((s - size + (i == a)) // 2 for i, (s, size) in enumerate(zip(field.shape[-3:], dims)))
        for field in fields
    )
    idx = jnp.arange(n + 1, dtype=jnp.int32).reshape(
        tuple(n + 1 if i == a else 1 for i in range(3))
    )
    lo, hi = (jnp.expand_dims(m, a) for m in masks)

    def read(f, d, t):
        origin = origins[f]
        slices = [slice(q, q + size) for q, size in zip(origin, dims)]
        slices[a] = slice(origin[a] + t, origin[a] + t + n + 1)
        return fields[f][(d, *slices)]

    rows = [
        r for _, _, r in _local(read, idx, n, lo, hi, gas.mach, gas.gamma, marks, options, truediv)
    ]
    return jnp.stack(rows).reshape(2, 5, *dims)


def _radius(scheme):
    # 节点支撑包含开口处降阶使用的五点模板。
    return {'WENO3': 2, 'NND2': 3, 'WENO5': 3}.get(scheme, 4)


def lf_node(p, area, cv, denominator, alpha, div):
    rho, v, t = p[0], p[1:4], p[4]
    q = (rho, *(rho * x for x in v), rho * (0.5 * flow_vars.dot(v, v) + cv * t))
    un = flow_vars.dot(area, v)
    pressure = div(rho * t, denominator)
    flux = (
        rho * un,
        *(x * un + y * pressure for x, y in zip(q[1:4], area)),
        (q[4] + pressure) * un,
    )
    return (
        tuple(0.5 * (x + alpha * y) for x, y in zip(flux, q)),
        tuple(0.5 * (x - alpha * y) for x, y in zip(flux, q)),
    )


def split_direction(p, area, gas, axis, scheme, alpha, *, segmented=True):
    origin = tuple(4 - _radius(scheme) if d == 2 - axis else 4 for d in range(3))
    shape = tuple(n - 2 * h for n, h in zip(p.shape[1:], origin))
    key = (slice(None), *(slice(h, h + s) for h, s in zip(origin, shape)))
    if alpha is None:
        return split(p[key], area[key], gas, segmented=segmented)
    rows = lf_node(p[key], area[key], gas.cv, gas.denominator, alpha, truediv)
    return tuple(jnp.stack(row) for row in rows)


def _face_layout(i, dims, a, padded, h=4):
    # 法向下标、切向行号、带外层布局的右节点，以及法向移动一步的跨度。
    z = i // (dims[1] * dims[2])
    y = i // dims[2] % dims[1]
    x = i % dims[2]
    right = ((z + h) * padded[1] + y + h) * padded[2] + x + h
    stride = prod(dims[a + 1 :])
    normal = (z, y, x)[a]
    tangent = (i // (stride * dims[a])) * stride + i % stride
    return normal, tangent, right, prod(padded[a + 1 :])


def _split_faces(
    p,
    area,
    gas,
    masks,
    axis,
    characteristic=True,
    scheme='WENO5',
    scaled=False,
    alpha=None,
    marks=None,
    style=0,
    halo=4,
    *,
    segmented_split=True,
):
    """分裂只沿法向保留模板所需节点，重构时正负支共用特征基。"""
    # 只有回收入口专用的 inviscid_rhs 同时切换节点分裂和面重构的算式。
    segmented = masks is not None
    if not runtime_backend.use_mosaic():
        p = flow_vars.trim(p, halo)
        metric = flow_vars.trim(area[axis], halo)
        fp, fm = split_direction(p, metric, gas, axis, scheme, alpha, segmented=segmented_split)
        return reconstruct(
            p, metric, fp, fm, gas, axis, masks, characteristic, scheme, scaled, marks, style
        )

    from .mosaic import PARAMS, WIDTH, lanes, mg, read, write

    normal = 2 - axis
    core = tuple(n - 2 * halo for n in p.shape[1:])
    n = core[normal]
    radius = _radius(scheme)
    nodes = tuple(m + 2 * radius * (d == normal) for d, m in enumerate(core))
    faces = tuple(m + (d == normal) for d, m in enumerate(core))
    stride = prod(core[normal + 1 :])
    options = characteristic, scheme, scaled, style, segmented
    count = prod(faces)
    shared_sw = segmented_split and p.dtype == jnp.float64 and alpha is None

    @mg.kernel(
        out_type=jax.ShapeDtypeStruct((2, 5, prod(nodes)), p.dtype),
        grid=((prod(nodes) + WIDTH - 1) // WIDTH,),
        grid_names=('tile',),
        compiler_params=PARAMS,
    )
    def split_nodes(state, metric, params, out):
        i = jax.lax.axis_index('tile') * WIDTH + lanes()
        k = jnp.minimum(i, prod(nodes) - 1)
        idx, _, pos, step = _face_layout(k, nodes, normal, p.shape[1:], halo)
        pos -= radius * step
        if halo < radius:
            # 模板超出实际外层时，按最近端点延拓。
            q = idx + halo - radius
            pos += (jnp.clip(q, 0, p.shape[normal + 1] - 1) - q) * step
        values = tuple(read(state.at[d], pos) for d in range(5))
        a = tuple(read(metric.at[axis, d], pos) for d in range(3))
        if alpha is None:
            coeff = (params[3], params[4], params[5]) if shared_sw else None
            rows = sw_node(
                values, a, params[0], params[1], params[2], segmented_split, truediv, coeff=coeff
            )
        else:
            rows = lf_node(values, a, params[0], params[1], params[2], truediv)
        for sign, row in enumerate(rows):
            for d, value in enumerate(row):
                write(out.at[sign, d], i, value, i < prod(nodes))

    @mg.kernel(
        out_type=jax.ShapeDtypeStruct((2, 5, count), p.dtype),
        grid=((count + WIDTH - 1) // WIDTH,),
        grid_names=('tile',),
        compiler_params=PARAMS,
    )
    def reconstruct_faces(state, metric, split, params, flags, levels, out):
        i = jax.lax.axis_index('tile') * WIDTH + lanes()
        f = jnp.minimum(i, count - 1)
        idx, tangent, pos, padded_stride = _face_layout(f, faces, normal, p.shape[1:], halo)
        line = f // (stride * (n + 1))
        start = f + (line * (2 * radius - 1) + radius) * stride
        if segmented:
            lo, hi = (read(flags[d], tangent) != 0 for d in range(2))
        else:
            lo, hi = (jnp.full_like(idx, b, dtype=jnp.bool_) for b in (axis == 0, axis != 2))
        level = None if marks is None else read(levels, f)

        def sample(channel, d, offset):
            if channel < 2:
                ref = state.at[d] if channel == 0 else metric.at[axis, d]
                return read(ref, pos + offset * padded_stride)
            return read(split.at[channel - 2, d], start + offset * stride)

        for sign, d, value in _local(
            sample, idx, n, lo, hi, params[1], params[0], level, options, truediv, tiled=True
        ):
            write(out.at[sign, d], i, value, i < count)

    args = p.reshape(5, -1), area.reshape(3, 3, -1)
    params = jnp.stack((gas.gamma, gas.mach, gas.epsilon))
    if shared_sw:
        # 双精度 SW 的三个气体常数在节点之间共享。
        g = gas.gamma
        constants = jnp.stack(
            (g, gas.mach, gas.epsilon, 1 / gas.mach, (3 - g) / (2 * (g - 1)), 1 / (2 * g))
        )
    else:
        constants = params if alpha is None else jnp.stack((gas.cv, gas.denominator, alpha))
    split = split_nodes(*args, constants)
    flags = tuple(m.reshape(-1).astype(jnp.int8) for m in masks) if segmented else ()
    levels = None if marks is None else marks.reshape(-1)
    return reconstruct_faces(*args, split, params, flags, levels).reshape(2, 5, *faces)


# HybridAuto 压力传感器。跨块只用属主节点归一化，平滑前后各交换一次。
class Sensor(NamedTuple):
    closed: tuple
    physical: object
    owned: object
    low: object
    high: object


def build(s, n, low, high):
    b = s.bc[n]
    shape = b.grid.shape
    own = np.ones(shape, bool)
    wall = np.zeros(shape, bool)
    masks = []
    for k, f in enumerate(boundary_ops.FACES):
        i = k // 2
        index = [slice(None)] * 3
        index[2 - i] = -1 if k % 2 else 0
        if s.direct:
            closed = np.full(wall[tuple(index)].shape, not s.assembly.geometry[n].periodic[i])
            physical = closed
        else:
            closed = s.assembly.boundary.closure_masks[n, f]
            physical = s.assembly.boundary.reconstruction_masks[n, f]
        wall[tuple(index)] |= physical
        masks.append(closed)
    if not s.direct:
        # nodes 包含等价类的根。只有实际发布的目的节点是副本。
        for route in s.mesh.ownership.publications:
            if route.target == n:
                own.flat[route.destination] = False
    return boundary_ops.device(Sensor(tuple(masks), wall, own, low, high), s.dtype)


def neighbors(a, h):
    for i in range(3):
        for d in (-1, 1):
            slices = [slice(h, -h)] * 3
            slices[2 - i] = slice(h + d, -h + d)
            yield a[tuple(slices)]


@partial(jax.jit, static_argnames=('style', 'degree'))
def raw(p, geo, gas, sensor, style, degree):
    h = (p.shape[-1] - geo.inverse.shape[-1]) // 2
    pressure = p[0] * p[4] / gas.denominator
    xyz = (slice(h, -h),) * 3
    if style == 2:
        c = 2 * pressure[xyz]
        sides = iter(neighbors(pressure, h))
        x = sum(abs(-l + c - r) / (l + c + r) for l, r in zip(sides, sides))
        return x, None
    v = flow_vars.trim(pressure[None], h)
    logical = [
        viscous_ops.logical_derivative(v, sensor.closed, degree, 1, geo.spacing, i)[0]
        for i in range(3)
    ]
    area = geo.area[(slice(None), slice(None), *xyz)]
    grad = sum(g * a for g, a in zip(logical, area)) * geo.inverse
    x = flow_vars.sqrt(sum(v * v for v in grad))
    top = pressure.max()
    x = jnp.where(top == pressure.min(), 0.0, x)
    scale = sum(
        (flow_vars.sqrt(sum(v * v for v in a)) * geo.inverse).max() / d
        for d, a in zip(geo.spacing, area)
    )
    return x, (jnp.sum(jnp.where(sensor.owned, x, 0.0)), sensor.owned.sum(), top, scale)


def normalization(rows):
    total, count, pressure, scale = map(jnp.stack, zip(*rows))
    return jnp.maximum(
        total.sum() / count.sum().astype(total.dtype),
        64 * jnp.finfo(total.dtype).eps * pressure.max() * scale.max(),
    )


@partial(jax.jit, static_argnames=('smooth',))
def extend(x, mean, plan, smooth):
    if mean is not None:
        x = x / mean
    if smooth:
        x = jnp.where(x >= plan.sensor.high, 3 * x, x)
    return boundary_ops.pad(x[None], plan.periodic)


@jax.jit
def smooth_field(v, plan):
    wall = plan.sensor.physical
    h = (v.shape[-1] - wall.shape[-1]) // 2
    x = v[0, h:-h, h:-h, h:-h]
    value = jnp.where(wall, x, x / 3 + sum(neighbors(v[0], h)) / 9)
    return boundary_ops.pad(value[None], plan.periodic)


@partial(jax.jit, static_argnames=('style',))
def mark(v, sensor, style):
    h = (v.shape[-1] - sensor.physical.shape[-1]) // 2
    rows = []
    for i in range(3):
        index = [slice(h, -h)] * 3
        index[2 - i] = slice(h - 1, 1 - h)
        a = jnp.moveaxis(v[(0, *index)], -1 - i, -1)
        value = 0.5 * (a[..., :-1] + a[..., 1:]) if style == 1 else a[..., :-1]
        level = 1 + (value > sensor.low).astype(jnp.int32) + (value > sensor.high)
        rows.append(jnp.moveaxis(level, -1, -1 - i))
    return tuple(rows)


def multiblock(s, *, report=None):
    style, degree, smooth = s.spec.hybrid
    values = {
        n: raw(p, s.geo[n], s.gas, s.bc[n].plan.sensor, style, degree) for n, p in s.p.items()
    }
    mean = normalization([v[1] for v in values.values()]) if style == 1 else None
    if mean is not None:
        if report is not None:
            report(jnp.where((mean >= 0) & jnp.isfinite(mean), jnp.int32(0), jnp.int32(-32)), None)
        elif not 0 <= float(mean) < np.inf:
            raise ValueError('Invalid global sensor normalization')
    data = {n: extend(v[0], mean, s.bc[n].plan, smooth) for n, v in values.items()}
    for iteration in range(1 + int(smooth)):
        if iteration:
            data = {n: smooth_field(v, s.bc[n].plan) for n, v in data.items()}
        for route in s.shell:
            data = s.exchange(route, data)
    return {n: mark(v, s.bc[n].plan.sensor, style) for n, v in data.items()}


# REFERENCE_LF 面内八点参考态、局部谱半径和两支波动。
def _finite(x):
    return reduce(and_, (abs(v) < jnp.inf for v in x))


def primitive(q, gas, div):
    v = tuple(div(x, q[0]) for x in q[1:4])
    temp = div(div(q[4], q[0]) - 0.5 * flow_vars.dot(v, v), gas.cv)
    p = (q[0], *v, temp)
    return p, (q[0] > 0) & (temp > 0) & _finite(p)


def _reference(q, jac, gas, midpoint, div):
    mean = tuple(0.5 * (x + y) for x, y in zip(q[3], q[4]))
    if midpoint:
        return mean, *primitive(mean, gas, div)
    w = (-3, 29, -139, 533, 533, -139, 29, -3)
    mass = [(k / 840) * j for k, j in zip(w, jac)]
    jf = sum(mass)
    safe = jnp.where(jf > 0, jf, 1.0)
    avg = tuple(
        base + div(sum(m * (z[d] - base) for z, m in zip(q, mass)), safe)
        for d, base in enumerate(q[3])
    )
    _, physical = primitive(avg, gas, div)
    use = physical & (jf > 0)
    ref = tuple(jnp.where(use, x, y) for x, y in zip(avg, mean))
    return ref, *primitive(ref, gas, div)


def reference(q, jac, gas, midpoint):
    """独立参考态入口，q 的头两维分别为分量与节点。"""
    return jnp.stack(_reference(tuple(zip(*q)), jac, gas, midpoint, truediv)[0])


def fsp_euler(q, p, gas, div):
    return _euler(q, p[1:4], div(p[0] * p[4], gas.denominator))


def _euler(q, velocity, pressure):
    for d, u in enumerate(velocity):
        f = [x * u for x in q]
        f[1 + d] += pressure
        f[4] += pressure * u
        yield f


def branch(scheme, lo, hi, idx, n, positive, level, style, div):
    """每支的模板在五个分量间共享，包括开口的子模板和端面。"""
    if lo is None:
        # 没有物理边界时，所有候选模板完整，无需判别闭合子集。
        return lambda v: reconstruction.value(v, scheme, None, None, None, level, style, div)
    remaining = n - idx
    # 每个三点子模板都要完全落在允许的区间内。
    if isinstance(positive, bool):
        starts = (idx - 3 + k if positive else idx - k for k in range(3))
    else:
        starts = (jnp.where(positive, idx - 3 + k, idx - k) for k in range(3))
    valid = tuple(((q >= 0) | ~lo) & ((q + 2 < n) | ~hi) for q in starts)
    radius = {'WENO3': 2, 'NND2': 3, 'WENO5': 3}.get(scheme, 4)
    if level is not None:
        radius = jnp.where(level == 3, 3, 4)
    close = ((idx < radius) & lo) | ((remaining < radius) & hi)
    lower, upper = (idx == 0) & lo, (remaining == 0) & hi

    def apply(v):
        value = reconstruction.value(v, scheme, valid, close, None, level, style, div)
        if scheme == 'WENO3':
            end = reconstruction.weno5_value(v[1:6], valid, div)
            value = jnp.where(close, end, value)
        if isinstance(positive, bool):
            first, last = (v[4], v[3]) if positive else (v[3], v[4])
        else:
            first = jnp.where(positive, v[4], v[3])
            last = jnp.where(positive, v[3], v[4])
        return jnp.where(upper, last, jnp.where(lower, first, value))

    return apply


def _fsp_node(p, area, jac, gas, div):
    # 相邻面共享节点状态。仍从守恒量回算速度和温度，保留原有舍入和失效判据。
    rho, u, temp = p[0], p[1:4], p[4]
    q = (rho, *(rho * x for x in u), rho * (0.5 * flow_vars.dot(u, u) + gas.cv * temp))
    state, ok = primitive(q, gas, div)
    v = state[1:4]
    pressure = div(rho * state[4], gas.denominator)
    speed = abs(flow_vars.dot(v, area)) + div(flow_vars.sqrt(state[4]), gas.mach) * flow_vars.sqrt(
        flow_vars.dot(area, area)
    )
    return (*q, *v, pressure, div(speed, jac)), ok & (abs(jac) < jnp.inf) & (jac > 0)


def _prepare(p, metrics, gas, axis, div):
    # 只保留法向四层晕点，不在全域物化面×八点的波动或欧拉通量。
    curl, jac, _ = metrics
    origin = tuple(0 if d == 2 - axis else 4 for d in range(3))
    shape = tuple(n - 2 * h for n, h in zip(p.shape[1:], origin))
    key = tuple(slice(h, h + n) for h, n in zip(origin, shape))
    fields, ok = _fsp_node(p[(..., *key)], curl[(..., *key)], jac[key], gas, div)
    return jnp.stack(fields), ok


def _fsp_local(p, metrics, prepared, gas, masks, ends, axis, spec, marks, dims, div):
    curl, j, area = metrics
    a = 2 - axis
    idx = index(a, dims)
    n = dims[a] - 1

    def tangent(m):
        return jnp.expand_dims(m, a)

    lo, hi = (None, None) if masks is None else map(tangent, masks)
    face = tuple(area[d] for d in range(3))
    nodes = tuple(node(dims, a, t) for t in range(-4, 4))
    jac = tuple(j[k] for k in nodes)
    # 法向按带晕层的节点寻址，切向与面数组对齐。各相邻面共享同一份节点量。
    fields, physical = prepared
    aligned = (slice(None),) * 3
    keys = tuple(aligned[:a] + (k[a],) + aligned[a + 1 :] for k in nodes)
    valid = tuple(physical[k] for k in keys)

    def state(d, k):
        return fields[d, *keys[k]]

    def normal(d, k):
        return curl[d, *nodes[k]]

    def pressure(k):
        return div(p[(0, *nodes[k])] * p[(4, *nodes[k])], gas.denominator)

    walls = tuple(tuple(tangent(kind) for kind, _ in rows) for rows in ends)
    return _reference_faces(
        state,
        normal,
        jac,
        valid,
        face,
        gas,
        idx,
        n,
        lo,
        hi,
        walls,
        pressure,
        spec,
        marks,
        div,
        tiled=False,
    )


def _reference_faces(
    state,
    normal,
    jac,
    valid,
    face,
    gas,
    idx,
    n,
    lo,
    hi,
    walls,
    pressure_at,
    spec,
    level,
    div,
    *,
    tiled,
):
    scheme = spec.scheme.split('_FSP')[0]
    midpoint = spec.scheme.endswith('_MIDPOINT')
    style = spec.hybrid[0] if spec.hybrid else 0
    q = tuple(tuple(state(d, k) for d in range(5)) for k in range(8))
    speeds = tuple(state(9, k) for k in range(8))
    ref, rp, good = _reference(q, jac, gas, midpoint, div)
    scale = flow_vars.sqrt(flow_vars.dot(face, face))
    rf = tuple(fsp_euler(ref, rp, gas, div))
    if spec.characteristic:
        left, right = _characteristic(
            rp[1:4], div(flow_vars.sqrt(rp[4]), gas.mach), face, gas.gamma, True, div
        )

    # 分支模板在重排后的索引上选取。WENO3 和 NND2 开口也会取五点。
    short = scheme in ('WENO3', 'WENO5', 'NND2')
    start = 1 if short else 0
    stop = 6 if short else 7 if scheme in ('WENO7', 'UP7') else 8

    alpha = reduce(jnp.maximum, speeds)
    inv = div(1, scale)

    # 八个节点均参与参考态、谱半径和物理检查。低阶模板只需其中部分波动量。
    def waves(k):
        if k < start or k >= 8 - start:
            return None, None

        velocity = tuple(state(d, k) for d in range(5, 8))
        pressure = state(8, k)
        fluxes = tuple(_euler(q[k], velocity, pressure))
        areas = tuple(normal(d, k) for d in range(3))
        speed = alpha * jac[k]

        def component(i):
            diff = sum(areas[d] * (fluxes[d][i] - rf[d][i]) for d in range(3))
            damping = speed * (q[k][i] - ref[i])
            return 0.5 * (diff + damping) * inv, 0.5 * (diff - damping) * inv

        return tuple(zip(*(component(i) for i in range(5))))

    plus, minus = zip(*(waves(k) for k in range(8)))
    unrolled = tiled or (short and (not spec.characteristic or scheme == 'WENO5'))
    paired = not tiled and spec.characteristic and style == 1 and scale.dtype == jnp.float32
    if not paired:
        forward, backward = (
            branch(scheme, lo, hi, idx, n, positive, level, style, div)
            for positive in (True, False)
        )

    def project(row, x, i):
        value = _project(row, x)
        return jnp.where(level == 1, x[i], value) if style == 2 else value

    def samples(i):
        def side(values):
            return tuple(x[i] for x in values[start:stop])

        return side(plus), side(minus[::-1])

    def projected(row):
        return (
            tuple(_project(row, x) for x in plus[start:stop]),
            tuple(_project(row, x) for x in minus[::-1][start:stop]),
        )

    def pad(values):
        return (None,) * start + values + (None,) * (8 - stop)

    def combine(pos, neg):
        if not paired:
            return forward(pad(pos)) + backward(pad(neg))

        # 单精度混合格式的 OMP、七阶及回退图较大。循环复用正负两支，
        # 两个结果仍按原顺序相加，边界模板和端点分别按迎风方向选取。
        def reconstruct(i, previous):
            positive = i == 0
            samples = jax.lax.cond(positive, lambda: pos, lambda: neg)
            op = branch(scheme, lo, hi, idx, n, positive, level, style, div)
            return previous[1], op(pad(samples))

        a, b = jax.lax.fori_loop(
            jnp.int32(0), jnp.int32(2), reconstruct, (jnp.zeros_like(scale),) * 2
        )
        return a + b

    if unrolled:

        def component(i):
            if not spec.characteristic:
                return combine(*samples(i))
            values = projected(left[i])
            if style == 2:
                values = jax.tree.map(lambda x, y: jnp.where(level == 1, x, y), samples(i), values)
            return combine(*values)

        flux = tuple(component(i) for i in range(5))
    else:
        # 长模板及低阶特征值重构的开口闭合只生成一次。
        def component(i, previous):
            if spec.characteristic:
                row = jax.lax.switch(i, tuple(lambda row=row: row for row in left))
                values = projected(row)
            if not spec.characteristic or style == 2:
                raw = jax.lax.switch(i, tuple(partial(samples, d) for d in range(5)))
                values = (
                    jax.tree.map(lambda x, y: jnp.where(level == 1, x, y), raw, values)
                    if spec.characteristic
                    else raw
                )
            return (*previous[1:], combine(*values))

        flux = jax.lax.fori_loop(
            jnp.int32(0), jnp.int32(5), component, (jnp.zeros_like(scale),) * 5
        )
    if spec.characteristic:
        flux = tuple(project(row, flux, i) for i, row in enumerate(right))
    flux = tuple(scale * x + sum(face[d] * rf[d][i] for d in range(3)) for i, x in enumerate(flux))
    # 错误优先级和判断时机保持不变。在施加壁面通量之前检查完整通量。
    code = jnp.where(
        ~good,
        jnp.int32(1),
        jnp.where(
            ~reduce(and_, valid),
            jnp.int32(2),
            jnp.where(
                ~((abs(scale) < jnp.inf) & (scale > 0)),
                jnp.int32(8),
                jnp.where(_finite(flux), jnp.int32(0), jnp.int32(4)),
            ),
        ),
    ).astype(jnp.int32)
    for side, rows in enumerate(walls):
        at = idx == (n if side else 0)
        for kind in rows:
            solid = at & ((kind == 0) | (kind == 1))
            m = flux[1:4]
            if spec.pressure:
                pb = pressure_at(3 if side else 4)
                m = tuple(jnp.where(at & (kind == 1), pb * y, x) for x, y in zip(m, face))
            flux = (jnp.where(solid, 0.0, flux[0]), *m, jnp.where(solid, 0.0, flux[4]))
    return flux, code


def _reference_gpu(p, metrics, gas, masks, ends, axis, spec, marks, dims):
    """按面读取相邻节点，同一线程完成两支重构。大数组只保留节点量和最终面量。"""
    from .mosaic import PARAMS, WIDTH, lanes, mg, read, write

    a = 2 - axis
    padded = p.shape[1:]
    total = prod(dims)
    span = prod(dims[a + 1 :])
    curl, jac, area = metrics
    nodes = tuple(n + 7 * (d == a) for d, n in enumerate(dims))
    count = prod(nodes)
    data = jax.ShapeDtypeStruct((10, count), p.dtype)
    # 节点有效性只需一位，面错误码只占低四位。字节存储，最终规约返回 int32。
    valid = jax.ShapeDtypeStruct((count,), jnp.int8)
    prim, curl, jac = p.reshape(5, -1), curl.reshape(3, -1), jac.reshape(-1)
    constants = jnp.stack(gas[:4])

    @mg.kernel(
        out_type=(data, valid),
        grid=((count + WIDTH - 1) // WIDTH,),
        grid_names=('block',),
        compiler_params=PARAMS,
    )
    def reference_nodes(u, c, j, params, fields, ok):
        lane = jax.lax.axis_index('block') * WIDTH + lanes()
        i = jnp.minimum(lane, count - 1)
        _, _, right, step = _face_layout(i, nodes, a, padded)
        pos = right - 4 * step
        state = tuple(read(u.at[d], pos) for d in range(5))
        vector = tuple(read(c.at[d], pos) for d in range(3))
        local = gas._replace(mach=params[1], cv=params[2], denominator=params[3])
        values, accepted = _fsp_node(state, vector, read(j, pos), local, truediv)
        for d, value in enumerate(values):
            write(fields.at[d], lane, value, lane < count)
        write(ok, lane, accepted.astype(jnp.int8), lane < count)

    fields, validity = reference_nodes(prim, curl, jac, constants)
    rows = tuple(tuple(kind.reshape(-1) for kind, _ in side) for side in ends)
    lower_upper = () if masks is None else tuple(m.reshape(-1).astype(jnp.int32) for m in masks)
    levels = () if marks is None else (marks.reshape(-1),)
    output = jax.ShapeDtypeStruct((5, total), p.dtype)
    status = jax.ShapeDtypeStruct((total,), jnp.int8)

    @mg.kernel(
        out_type=(output, status),
        grid=((total + WIDTH - 1) // WIDTH,),
        grid_names=('block',),
        compiler_params=PARAMS,
    )
    def reference_faces(u, c, j, face, data, ok, params, limits, modes, walls, out, codes):
        lane = jax.lax.axis_index('block') * WIDTH + lanes()
        i = jnp.minimum(lane, total - 1)
        idx, tangent, right, step = _face_layout(i, dims, a, padded)
        left = right - 4 * step
        # 节点表只有法向外点，每条线比面数多七点。
        first = i + (i // (span * dims[a])) * (7 * span)
        local = gas._replace(gamma=params[0], mach=params[1], cv=params[2], denominator=params[3])

        def state(d, k):
            return read(data.at[d], first + k * span)

        def normal(d, k):
            return read(c.at[d], left + k * step)

        def pressure(k):
            pos = left + k * step
            return read(u.at[0], pos) * read(u.at[4], pos) / local.denominator

        vector = tuple(read(face.at[d], i) for d in range(3))
        mass = tuple(read(j, left + k * step) for k in range(8))
        accepted = tuple(read(ok, first + k * span) != 0 for k in range(8))
        lo, hi = (read(x, tangent) != 0 for x in limits) if limits else (None, None)
        level = read(modes[0], i) if modes else None
        kinds = tuple(tuple(read(kind, tangent) for kind in side) for side in walls)
        flux, code = _reference_faces(
            state,
            normal,
            mass,
            accepted,
            vector,
            local,
            idx,
            dims[a] - 1,
            lo,
            hi,
            kinds,
            pressure,
            spec,
            level,
            truediv,
            tiled=True,
        )
        for d, value in enumerate(flux):
            write(out.at[d], lane, value, lane < total)
        write(codes, lane, code.astype(jnp.int8), lane < total)

    flux, code = reference_faces(
        prim,
        curl,
        jac,
        area.reshape(3, -1),
        fields,
        validity,
        constants,
        lower_upper,
        levels,
        rows,
    )
    return flux.reshape(5, *dims), code


@partial(jax.jit, static_argnames=('axis', 'spec', 'compact'))
def reference_flux(p, metrics, gas, masks, ends, axis, spec, marks=None, compact=False):
    dims = shape(p, axis)
    if runtime_backend.use_mosaic():
        flux, code = _reference_gpu(p, metrics, gas, masks, ends, axis, spec, marks, dims)
    else:
        prepared = _prepare(p, metrics, gas, axis, truediv)
        flux, code = _fsp_local(
            p, metrics, prepared, gas, masks, ends, axis, spec, marks, dims, truediv
        )
        flux = jnp.stack(flux)
    error = -jnp.bitwise_or.reduce(code.reshape(-1)).astype(jnp.int32)
    return branches(flux, compact), error


# 逐面 WENO 点值、黎曼通量与相邻面四阶修正。
def weno_point(v, div=truediv):
    a, b, c, d, e = v
    candidates = (
        0.375 * a - 1.25 * b + 1.875 * c,
        -0.125 * b + 0.75 * c + 0.375 * d,
        0.375 * c + 0.75 * d - 0.125 * e,
    )
    x, y = 0.5 * (c - a), a - 2 * b + c
    l = x * x + 3 * x * y + (10 / 3) * y * y
    x, y = 0.5 * (d - b), b - 2 * c + d
    m = x * x + x * y + (4 / 3) * y * y
    x, y = 0.5 * (e - c), c - 2 * d + e
    r = x * x - x * y + (4 / 3) * y * y
    weights = [div(k / 16, (s + 1e-6) ** 2) for k, s in zip((1, 10, 5), (l, m, r))]
    return div(sum(w * p for w, p in zip(weights, candidates)), sum(weights))


def conservative(v, gamma, div):
    rho, u, p = v[0], v[1:4], v[4]
    return (rho, *(rho * x for x in u), div(p, gamma - 1) + 0.5 * rho * flow_vars.dot(u, u))


def sound(v, gamma, div):
    return flow_vars.sqrt(div(gamma * v[4], v[0]))


def select(mask, left, right):
    return tuple(jnp.where(mask, x, y) for x, y in zip(left, right))


def reconstruct_interface(v, area, gamma, use_basis, div):
    left, right = v[2:4]
    if use_basis:
        velocity = tuple(0.5 * (x + y) for x, y in zip(left[1:4], right[1:4]))
        c = 0.5 * (sound(left, gamma, div) + sound(right, gamma, div))
        lm, rm = _characteristic(velocity, c, area, gamma, True, div)
        q = [conservative(x, gamma, div) for x in v]
        anchor = tuple(0.5 * x + 0.5 * y for x, y in zip(q[2], q[3]))
        delta = [tuple(x - y for x, y in zip(z, anchor)) for z in q]

    # 一行只投影六个点。正反向取出的两个五点模板共享中间四点。
    def traces(i):
        row = tuple(_project(lm[i], x) for x in delta) if use_basis else tuple(x[i] for x in v)
        return weno_point(row[:5], div), weno_point(row[5:0:-1], div)

    def recover(value, node):
        if use_basis:
            q = tuple(_project(row, value) + a for row, a in zip(rm, anchor))
            m = q[1:4]
            pressure = (gamma - 1) * (q[4] - div(0.5 * flow_vars.dot(m, m), q[0]))
            value = (q[0], *(div(x, q[0]) for x in m), pressure)
        valid = (value[0] > 0) & (value[4] > 0) & (abs(sum(value)) < jnp.inf)
        return select(valid, value, node), ~valid

    l, r = zip(*(traces(i) for i in range(5)))
    l, lf = recover(l, left)
    r, rf = recover(r, right)
    return l, r, lf | rf


def ausm(l, r, normal, gamma, mach_ref, div):
    def side(v):
        un = flow_vars.dot(normal, v[1:4])
        h = div(gamma * v[4], (gamma - 1) * v[0])
        cs = flow_vars.sqrt(div(2 * (gamma - 1), gamma + 1) * (h + 0.5 * un * un))
        return un, h + 0.5 * flow_vars.dot(v[1:4], v[1:4]), div(cs * cs, jnp.maximum(cs, abs(un)))

    ul, hl, cl = side(l)
    ur, hr, cr = side(r)
    c = jnp.minimum(cl, cr)
    ml, mr = div(ul, c), div(ur, c)
    mb = 0.5 * (ml * ml + mr * mr)
    m0 = flow_vars.sqrt(jnp.minimum(1.0, jnp.maximum(mb, mach_ref * mach_ref)))
    fa = m0 * (2 - m0)
    alpha = 0.1875 * (5 * fa * fa - 4)

    def split(m, sign):
        a = m * m - 1
        b = 1 + sign * m
        mass = sign * (0.25 * b * b + 0.125 * a * a)
        pressure = 0.25 * b * b * (2 - sign * m) + sign * alpha * m * a * a
        return (
            jnp.where(sign * m >= 1, m, jnp.where(sign * m <= -1, 0.0, mass)),
            jnp.where(sign * m >= 1, 1.0, jnp.where(sign * m <= -1, 0.0, pressure)),
        )

    mp, pp = split(ml, 1)
    mm, pm = split(mr, -1)
    mh = (
        mp
        + mm
        - div(
            div(0.25, fa) * jnp.maximum(1 - mb, 0.0) * (r[4] - l[4]),
            0.5 * (l[0] + r[0]) * c * c,
        )
    )
    ph = pp * l[4] + pm * r[4] - 0.75 * pp * pm * (l[0] + r[0]) * fa * c * (ur - ul)
    v = select(mh >= 0, l, r)
    mass = c * mh * v[0]
    return (
        mass,
        *(mass * x + ph * n for x, n in zip(v[1:4], normal)),
        mass * jnp.where(mh >= 0, hl, hr),
    )


def waves(l, r, n, gamma, div, *, transverse=False):
    def side(v):
        q = conservative(v, gamma, div)
        u = flow_vars.dot(n, v[1:4])
        a = sound(v, gamma, div)
        energy = q[4] * u + u * v[4] if transverse else (q[4] + v[4]) * u
        flux = (q[0] * u, *(x * u + y * v[4] for x, y in zip(q[1:4], n)), energy)
        return q, u, a, flux

    ql, ul, al, fl = side(l)
    qr, ur, ar, fr = side(r)
    sl = jnp.minimum(ul - al, ur - ar)
    sr = jnp.maximum(ul + al, ur + ar)
    hll = tuple(
        div(sr * a - sl * b + sl * sr * (y - x), sr - sl) for a, b, x, y in zip(fl, fr, ql, qr)
    )
    return (ql, ul, al, fl, sl), (qr, ur, ar, fr, sr), hll


def sensors(read, axis, n, gas, pressure_sensor, div):
    # 压力传感器使用 p，横向激波判据使用 rho*T。分别依照原式做比值。
    crossed = jnp.zeros_like(n[0], dtype=bool)
    ratio = jnp.ones_like(n[0])
    hdir = [ratio] * 3
    for t in (-1, 0):
        own = read(t)
        rt = own[0] * own[4]
        if pressure_sensor:
            pr = div(rt, gas.denominator)
            vel = flow_vars.dot(n, own[1:4])
            c = flow_vars.sqrt(div(gas.gamma * pr, own[0]))
        for d in range(3):
            for shift in (1, -1):
                near = read(t, d, shift)
                other = near[0] * near[4]
                if pressure_sensor:
                    pn = div(other, gas.denominator)
                    an = flow_vars.sqrt(div(gas.gamma * pn, near[0]))
                    un = flow_vars.dot(n, near[1:4])
                    crossed |= ((vel - c > 0) & (un - an < 0)) | ((vel + c > 0) & (un + an < 0))
                    ratio = jnp.minimum(ratio, jnp.minimum(div(pr, pn), div(pn, pr)))
                else:
                    hdir[d] = jnp.minimum(hdir[d], jnp.minimum(div(rt, other), div(other, rt)))
    if pressure_sensor:
        return crossed, ratio
    ht = jnp.minimum(hdir[(axis + 1) % 3], hdir[(axis + 2) % 3])
    return (ht < 0.8) & (ht < hdir[axis])


def hllc(l, r, n, gamma, mode, crossed, h, div):
    (ql, ul, al, fl, sl), (qr, ur, ar, fr, sr), hll = waves(l, r, n, gamma, div)
    fm, gf = 1.0, 0.0
    if mode != 'HLLC':

        def speed(v):
            return flow_vars.sqrt(flow_vars.dot(v[1:4], v[1:4]))

        m = jnp.minimum(1.0, jnp.maximum(div(speed(l), al), div(speed(r), ar)))
        fm = jnp.where(crossed, 1.0, div(m * flow_vars.sqrt(4 + (1 - m * m) ** 2), 1 + m * m))
        if mode == 'HLLC+':
            if runtime_backend.use_mosaic():
                # Mosaic 不支持浮点动态指数。压力比非负，零次幂按 1 处理。
                gf = 1 - jnp.where(m == 0, 1.0, jnp.exp(m * jnp.log(h)))
            else:
                gf = 1 - h**m
    pl, pr = l[0] * (sl - ul), r[0] * (sr - ur)
    sm = div(r[4] - l[4] + pl * ul - pr * ur, pl - pr)
    pm = 0.5 * (l[4] + r[4] + pl * (sm - ul) + pr * (sm - ur))

    def choose(a, b):
        return jnp.where(sm >= 0, a, b)

    sk, uk, v, e = choose(sl, sr), choose(ul, ur), select(sm >= 0, l, r), choose(ql[4], qr[4])
    den = sk - sm
    c1, c2 = div(sk - uk, den), div(pm - v[4], den)
    rho = c1 * v[0]
    energy = c1 * e - div(v[4] * uk, den) + div(pm, den) * sm
    du = ur - ul
    pm1 = div((fm - 1) * du * pl * pr, pr - pl)
    pm2 = div(gf * pl * pr, pr - pl)

    def momentum(d):
        mom = rho * v[1 + d] + c2 * n[d]
        drift = r[1 + d] - l[1 + d] - n[d] * du
        return sm * mom + n[d] * pm + n[d] * pm1 + drift * pm2 * div(sk, den)

    star = (sm * rho, *(momentum(d) for d in range(3)), sm * (energy + pm) + sm * pm1)
    ms = rho * sm
    x, y, z = (rho * (u - uk * a) for u, a in zip(v[1:4], n))
    ps = (gamma - 1) * (energy - div(0.5 * (ms * ms + x * x + y * y + z * z), rho))
    tol = 500 * jnp.finfo(l[0].dtype).eps
    bad = (
        ~(abs(sm) < jnp.inf)
        | (abs(pr - pl) <= tol * (abs(pl) + abs(pr)))
        | (abs(den) <= tol * (abs(sk) + abs(sm)))
        | (sm < sl)
        | (sm > sr)
        | ~(pm > 0)
        | ~(rho > 0)
        | ~(ps > 0)
    )
    flux = select(sl >= 0, fl, select(sr < 0, fr, select(bad, hll, star)))
    return flux, bad & (sl < 0) & (sr >= 0)


def geometry(g, axis, curved):
    import numpy as np

    grid = g.grid
    h = grid.halo
    sel = [slice(h, -h)] * 3
    sel[2 - axis] = slice(h - 4, grid.shape[2 - axis] + h + 4)
    # 两种几何的表布局相同。直角网格直接取节点面积，曲网格取守恒 curl。
    area = g.conservative.area if curved else g.area_vectors
    corners = g.conservative.corner_closure[axis] if curved else (False, False)
    row = np.moveaxis(area[axis][(slice(None), *sel)], -1 - axis, -1)
    weights = mesh_grid.face_coefficients(grid.shape[2 - axis], corners, mesh_grid.FACE_WEIGHTS)
    return np.ascontiguousarray(row), weights, np.bool_(curved)


def stencil(row):
    n = row.shape[-1] - 7
    return [row[..., i : i + n] for i in range(8)]


@jax.jit
def end_area(geom):
    curl, weights, curved = geom
    base = curl[..., 4]

    def area(i):
        return sum(
            weights[k, i] * (sample[..., i] - base) for k, sample in enumerate(stencil(curl))
        )

    return jax.lax.cond(
        curved,
        lambda: (base + 0.5 * (area(0) + area(1)), base + 0.5 * (area(-1) + area(-2))),
        lambda: (base, curl[..., -5]),
    )


def _row(row, d, a, dims, t):
    # 界面几何表只沿重构方向留 halo，轴向为末维。
    return jnp.moveaxis(row[d, ..., 4 + t : 4 + t + dims[a]], -1, a)


def _face_metric(get, curved):
    # 曲网格处按原顺序从锚点逐项累加，避免近常场的小差异被抵消。
    base, r = get(-1), get(0)
    correction = base - (get(-2) - base) / 16 + (9 / 16) * (r - base) - (get(1) - base) / 16
    return jnp.where(curved, correction, 0.5 * (base + r))


def _flux(p, area, geom, gas, mach_ref, axis, mode, use_basis, shock, dims, div):
    a = 2 - axis

    def read(t, direction=None, shift=0):
        key = node(dims, a, t, direction, shift)
        return tuple(p[(d, *key)] for d in range(5))

    def metric(d):
        if geom is None:
            l = area[(d, *node(dims, a, -1))]
            r = area[(d, *node(dims, a, 0))]
            return 0.5 * (l + r)
        row, _, curved = geom
        get = lambda t: _row(row, d, a, dims, t)
        return _face_metric(get, curved[()])

    face = tuple(metric(d) for d in range(3))
    return _riemann(read, face, gas, mach_ref, axis, mode, use_basis, shock, div)


def _riemann(read, face, gas, mach_ref, axis, mode, use_basis, shock, div):
    length = flow_vars.sqrt(flow_vars.dot(face, face))
    normal = tuple(div(x, length) for x in face)
    v = [(*q[:4], div(q[0] * q[4], gas.denominator)) for q in map(read, range(-3, 3))]
    l, r, fell = reconstruct_interface(v, face, gas.gamma, use_basis, div)
    crossed, h = None, None
    if mode in ('HLLC+', 'HLLC_LS'):
        crossed, h = sensors(read, axis, normal, gas, True, div)
    if mode == 'AUSM+UP':
        flux = ausm(l, r, normal, gas.gamma, mach_ref, div)
    else:
        flux, bad = hllc(l, r, normal, gas.gamma, mode, crossed, h, div)
        fell |= bad

    def transverse_hll():
        trigger = sensors(read, axis, normal, gas, False, div)
        (_, _, _, fl, sl), (_, _, _, fr, sr), hll = waves(
            v[2], v[3], normal, gas.gamma, div, transverse=True
        )
        low = select(sl >= 0, fl, select(sr < 0, fr, hll))
        return select(trigger, low, flux), fell & ~trigger, trigger

    # 关闭横向修正时，空的触发标志也沿用面向量的分布。
    flux, fell, trigger = jax.lax.cond(shock, transverse_hll, lambda: (flux, fell, fell & ~fell))
    return tuple(length * x for x in flux), fell, trigger


def _corrected(raw, geom, p, gas, a, dims, div):
    f = index(a, dims)
    n = dims[a] - 1
    outer = (f == 0) | (f == n)

    def central(d):
        row = jnp.moveaxis(raw[d], a, -1)
        inner = (13 / 12) * row[..., 1:-1] - (1 / 24) * (row[..., :-2] + row[..., 2:])
        return jnp.moveaxis(jnp.concatenate((row[..., :1], inner, row[..., -1:]), -1), -1, a)

    result = tuple(central(d) for d in range(5))
    if geom is None:
        return result
    row, weights, curved = geom

    def correction():
        def weight(k):
            return weights[k].reshape(tuple(size if i == a else 1 for i, size in enumerate(dims)))

        def state(t):
            key = node(dims, a, t)
            return tuple(p[(d, *key)] for d in range(5))

        get = lambda d, t: _row(row, d, a, dims, t)
        return _metric_correction(result, get, weight, state, outer, gas, div)

    return jax.lax.cond(curved[()], correction, lambda: result)


def _metric_correction(result, metric, weight, primitive_at, outer, gas, div):
    def delta(d):
        get = lambda t: metric(d, t)
        base = get(-1)
        x = tuple(get(t) - base for t in range(-4, 4))
        ac = sum(weight(k) * y for k, y in enumerate(x))
        pf = -x[2] / 16 + (9 / 16) * x[4] - x[5] / 16
        near = (
            -x[1] / 16 + (9 / 16) * x[2] - x[4] / 16 + (9 / 16) * x[4] + (9 / 16) * x[5] - x[6] / 16
        )
        return ac - jnp.where(outer, pf, (13 / 12) * pf - (1 / 24) * near)

    def state(t):
        rho, *v, temp = primitive_at(t)
        return (rho, *(rho * u for u in v), rho * (0.5 * flow_vars.dot(v, v) + gas.cv * temp))

    s = tuple(delta(d) for d in range(3))
    q = tuple(0.5 * (x + y) for x, y in zip(state(-1), state(0)))
    v = tuple(div(x, q[0]) for x in q[1:4])
    pressure = (gas.gamma - 1) * (q[4] - 0.5 * q[0] * flow_vars.dot(v, v))
    vs = flow_vars.dot(v, s)
    mass = q[0] * vs
    add = (mass, *(mass * x + pressure * y for x, y in zip(v, s)), (q[4] + pressure) * vs)
    return tuple(x + y for x, y in zip(result, add))


def _riemann_gpu(p, area, geom, gas, mach_ref, axis, mode, use_basis, shock, dims):
    """六点模板按面读取，横向探针和低速修正复用原始节点。"""
    from .mosaic import PARAMS, WIDTH, lanes, mg, read, write

    a, padded = 2 - axis, p.shape[1:]
    total = prod(dims)
    strides = (1, padded[2], padded[1] * padded[2])
    output = jax.ShapeDtypeStruct((5, total), p.dtype)
    blocks = (total + WIDTH - 1) // WIDTH
    status = jax.ShapeDtypeStruct((2, blocks), jnp.int32)

    @mg.kernel(
        out_type=(output, status),
        grid=(blocks,),
        grid_names=('block',),
        compiler_params=PARAMS,
    )
    def riemann_faces(u, metric, params, flags, out, counts):
        lane = jax.lax.axis_index('block') * WIDTH + lanes()
        i = jnp.minimum(lane, total - 1)
        idx, tangent, right, step = _face_layout(i, dims, a, padded)
        local = gas._replace(gamma=params[0], denominator=params[1])

        def state(t, direction=None, shift=0):
            pos = right + t * step
            if direction is not None:
                pos += strides[direction] * shift
            return tuple(read(u.at[d], pos) for d in range(5))

        def normal(d):
            row = metric.at[d]
            if geom is None:
                return 0.5 * (read(row, right - step) + read(row, right))
            pos = tangent * (dims[a] + 7) + idx + 4
            get = lambda t: read(row, pos + t)
            return _face_metric(get, flags[1] != 0)

        face = tuple(normal(d) for d in range(3))
        flux, fell, trigger = _riemann(
            state, face, local, params[2], axis, mode, use_basis, flags[0] != 0, truediv
        )
        for d, value in enumerate(flux):
            write(out.at[d], lane, value, lane < total)
        block = jax.lax.axis_index('block')
        counts[0, block] = jnp.sum((fell & (lane < total)).astype(jnp.int32), dtype=jnp.int32)
        counts[1, block] = jnp.sum((trigger & (lane < total)).astype(jnp.int32), dtype=jnp.int32)

    metric = area if geom is None else geom[0]
    flags = jnp.stack((shock, False if geom is None else geom[2])).astype(jnp.int32)
    raw, counts = riemann_faces(
        p.reshape(5, -1),
        metric.reshape(3, -1),
        jnp.stack((gas.gamma, gas.denominator, mach_ref)),
        flags,
    )

    # 原始面通量只在本轴上相邻读取一次。几何修正直接写最终面，避免生成八点面阵列。
    @mg.kernel(
        out_type=output,
        grid=(blocks,),
        grid_names=('block',),
        compiler_params=PARAMS,
    )
    def correct_faces(values, fields, rows, weights, params, flags, out):
        lane = jax.lax.axis_index('block') * WIDTH + lanes()
        i = jnp.minimum(lane, total - 1)
        idx, tangent, right, step = _face_layout(i, dims, a, padded)
        outer = (idx == 0) | (idx == dims[a] - 1)
        stride = prod(dims[a + 1 :])
        delta = jnp.where(outer, jnp.int32(0), jnp.int32(stride))

        def central(d):
            row = values.at[d]
            center = read(row, i)
            near = read(row, i - delta) + read(row, i + delta)
            return jnp.where(outer, center, (13 / 12) * center - (1 / 24) * near)

        result = tuple(central(d) for d in range(5))
        if geom is not None:

            def correction():
                pos = tangent * (dims[a] + 7) + idx + 4
                get = lambda d, t: read(rows.at[d], pos + t)
                weight = lambda k: read(weights.at[k], idx)
                state = lambda t: tuple(read(fields.at[d], right + t * step) for d in range(5))
                local = gas._replace(gamma=params[0], cv=params[1])
                return _metric_correction(result, get, weight, state, outer, local, truediv)

            result = jax.lax.cond(flags[1] != 0, correction, lambda: result)
        for d, value in enumerate(result):
            write(out.at[d], lane, value, lane < total)

    tables = ((), (), ()) if geom is None else (p.reshape(5, -1), metric.reshape(3, -1), geom[1])
    corrected = correct_faces(
        raw,
        *tables,
        jnp.stack((gas.gamma, gas.cv)),
        flags,
    )
    return raw.reshape(5, *dims), corrected.reshape(5, *dims), counts.sum(axis=1, dtype=jnp.int32)


@partial(jax.jit, static_argnames=('axis', 'mode', 'use_basis', 'return_raw', 'compact'))
def interface_flux(
    p, area, geom, gas, mach_ref, axis, mode, use_basis, shock, return_raw=False, compact=False
):
    dims = shape(p, axis)
    if runtime_backend.use_mosaic():
        raw, corrected, counts = _riemann_gpu(
            p, area, geom, gas, mach_ref, axis, mode, use_basis, shock, dims
        )
    else:
        raw, fell, trigger = _flux(
            p, area, geom, gas, mach_ref, axis, mode, use_basis, shock, dims, truediv
        )
        raw = jnp.stack(raw)
        counts = jnp.stack((fell.sum(dtype=jnp.int32), trigger.sum(dtype=jnp.int32)))
        corrected = jnp.stack(_corrected(raw, geom, p, gas, 2 - axis, dims, truediv))
    if return_raw:
        return raw, corrected, counts
    return branches(corrected, compact), counts


# 面通量计算和计数。
@jax.jit
def accumulate_counts(low, high, num):
    # FP32 进程不启用 x64。以两个 uint32 记录原 uint64 累积计数。
    updated = low + num.astype(jnp.uint32)
    return updated, high + (updated < low).astype(jnp.uint32)


finish_owned = jax.jit(finish, static_argnums=(7,), donate_argnums=(0,))


@partial(jax.jit, static_argnums=(4, 5, 6, 7, 10), donate_argnums=(11,))
def local_axis(
    p, geo, gas, masks, axis, characteristic, scheme, scaled, alpha, marks, style, rhs, ends, policy
):
    # 只移交临时 RHS。端点、几何和边界策略跨阶段共享。
    return produce(
        p,
        geo,
        gas,
        masks,
        axis,
        characteristic,
        scheme,
        scaled,
        alpha,
        marks,
        style,
        (rhs, ends, policy),
    )


class FluxSpec(NamedTuple):
    flux: str
    characteristic: bool
    scheme: str
    scaled: bool
    pressure: bool
    hybrid: tuple = ()


def flux_spec(flux, schemes):
    """静态格式与传感器阈值分开，避免将阈值编入 JIT 的静态参数。"""
    hybrid = thresholds = ()
    if schemes.inviscid.startswith('SCHEME_HYBRIDAUTO'):
        style, low, high, smooth, derivative = settings_api.hybrid_parameters(schemes)
        hybrid = style, int(derivative[2:]), smooth
        thresholds = low, high
    spec = FluxSpec(
        flux,
        schemes.characteristic,
        schemes.inviscid,
        schemes.weno_indicator_scale == 'face_area',
        schemes.fsp_slip_flux == 'pressure',
        hybrid,
    )
    return spec, thresholds


def interface_faces(p, geo, gas, metrics, mach_ref, i, spec, transverse):
    h = (p.shape[-1] - geo.inverse.shape[-1]) // 2
    return interface_flux(
        flow_vars.trim(p, h),
        flow_vars.trim(geo.area[i], h) if metrics[i] is None else None,
        metrics[i],
        gas,
        mach_ref,
        i,
        spec.flux,
        spec.characteristic,
        transverse,
        False,
        True,
    )


@partial(jax.jit, static_argnums=(5, 6))
def counted_faces(p, geo, gas, metrics, mach, axis, spec, transverse, low, high, local):
    flux, num = interface_faces(p, geo, gas, metrics, mach, axis, spec, transverse)
    if local is not None:
        rhs, ends, policy, area = local
        flux = finish(rhs, p, geo, gas, flux, ends, policy, axis, area)
    return flux, *accumulate_counts(low, high, num)


# 分块重构。
def split_block(p, g, gas, masks, i, spec, alpha, marks, tile_points):
    style = spec.hybrid[0] if spec.hybrid else 0
    args = i, spec.characteristic, spec.scheme, spec.scaled, alpha, marks, style
    shape = g.inverse.shape
    if runtime_backend.use_mosaic() or prod(shape) <= tile_points:
        return produce(p, g, gas, masks, *args)
    # 数组路径沿切向分片，单条重构线和两端的单边模板始终完整。末片与前片可重叠。
    normal = 2 - i
    tangent = max((d for d in range(3) if d != normal), key=shape.__getitem__)
    length = shape[tangent]
    width = max(1, tile_points // (prod(shape) // length))
    h = (p.shape[-1] - shape[-1]) // 2
    p, area = flow_vars.trim(p, h), flow_vars.trim(g.area[i], h)
    dims = list(shape)
    dims[normal] += 1

    def line(k, out):
        start = jnp.minimum(k * width, length - width)

        def part(v, d, extra=0):
            return jax.lax.dynamic_slice_in_dim(v, start, width + extra, axis=d)

        field, metric = (part(v, tangent + 1, 8) for v in (p, area))
        ends = tuple(part(v, tangent - int(normal < tangent)) for v in masks)
        level = None if marks is None else part(marks, tangent)
        fp, fm = split_direction(field, metric, gas, i, spec.scheme, alpha)
        rows = reconstruct(
            field,
            metric,
            fp,
            fm,
            gas,
            i,
            ends,
            spec.characteristic,
            spec.scheme,
            spec.scaled,
            level,
            style,
        )
        return jax.lax.dynamic_update_slice_in_dim(out, rows, start, axis=tangent + 2)

    return jax.lax.fori_loop(
        0, (length + width - 1) // width, line, jnp.empty((2, 5, *dims), p.dtype)
    )


def add_counts(self, num):
    self.counts, self.counts_high = accumulate_counts(self.counts, self.counts_high, num)
