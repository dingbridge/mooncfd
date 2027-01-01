"""重构模板、光滑度指标与非线性权重。"""

from functools import reduce
from operator import truediv

import jax.numpy as jnp
from jax import jit, lax


# WENO5 候选模板与权重。
def subset_value(valid, left, right, weighted, weight, div=truediv):
    # 单候选按 q/6 计算，双候选按有效权重和归一。
    single = jnp.where(valid[0], left, right)
    if single.dtype == jnp.float32:
        return jnp.where(valid[1], div(weighted, 6 * weight), single * (1.0 / 6.0))
    return div(jnp.where(valid[1], weighted, single), 6 * jnp.where(valid[1], weight, 1.0))


def weno5_terms(samples, madd=None):
    a, b, c, d, e = samples
    # 参考核禁用 fmad。3c 的舍入会被近常场上的相消放大到非线性权重。
    triple = (c + c) + c
    if madd is not None:
        q = (madd(11, c, madd(-7, b, 2 * a)), madd(5, c, -b) + 2 * d, madd(5, d, 2 * c) - e)

        def smooth(x, y):
            return madd(3, y * y, madd(13, x * x, 12e-6))

        # 三个光滑度指标复用相邻差，先消去共同的常量部分。
        dl, dc, dr, de = b - a, c - b, d - c, e - d
        return q, (
            smooth(dc - dl, madd(3, dc, -dl)),
            smooth(dr - dc, b - d),
            smooth(de - dr, madd(-3, dr, de)),
        )
    q = (2 * a - 7 * b + 11 * c, -b + 5 * c + 2 * d, 2 * c + 5 * d - e)
    sl = 13 * (a - 2 * b + c) ** 2 + 3 * (a - 4 * b + triple) ** 2 + 12e-6
    sm = 13 * (b - 2 * c + d) ** 2 + 3 * (b - d) ** 2 + 12e-6
    sr = 13 * (c - 2 * d + e) ** 2 + 3 * (triple - 4 * d + e) ** 2 + 12e-6
    return q, (sl, sm, sr)


def weno5_value(samples, valid, div=truediv, *, segmented=True, madd=None):
    q, (sl, sm, sr) = weno5_terms(samples, madd)

    if not segmented and sl.dtype == jnp.float32:
        al, am, ar = (
            jnp.where(v, div(w, s * s), 0.0) for v, w, s in zip(valid, (1, 6, 3), (sl, sm, sr))
        )
        total = al + am + ar
        return (div(al, total) * q[0] + div(am, total) * q[1] + div(ar, total) * q[2]) / 6

    # 分子分母同乘有效光滑度指标的平方积，避免内区同时计算端部的三次除法。
    ll, mm, rr = sl * sl, sm * sm, sr * sr
    if valid is not None:
        ll = jnp.where(valid[0], ll, 1.0)
        rr = jnp.where(valid[2], rr, 1.0)
    ar, am, al = 3 * mm * ll, 6 * rr * ll, rr * mm
    if valid is not None:
        al = jnp.where(valid[0], al, 0.0)
        ar = jnp.where(valid[2], ar, 0.0)
    weighted = (
        ar * q[2] + am * q[1] + al * q[0]
        if madd is None
        else madd(al, q[0], madd(am, q[1], ar * q[2]))
    )
    if valid is None:
        return div(weighted, 6 * (ar + am + al))
    return subset_value(valid, q[0], q[2], weighted, ar + am + al, div)


def weno5(samples, valid, segmented=False):
    if segmented:
        return weno5_value(samples, valid), None
    q, (sl, sm, sr) = weno5_terms(samples)
    q = jnp.stack(q)
    alpha = jnp.stack((1 / sl**2, 6 / sm**2, 3 / sr**2))
    alpha = jnp.where(valid, alpha, 0.0)
    weights = alpha / jnp.sum(alpha, axis=0)
    return jnp.sum(weights * q, axis=0) / 6, weights


# 分裂和完整通量共用的单向模板，v[3] 为迎风节点。
def minmod(*args):
    one = jnp.ones_like(args[0])
    signs = [jnp.where(x >= 0, one, -one) for x in args]
    value = 0.5 * (signs[0] + signs[1])
    for s in signs[2:]:
        value *= abs(0.5 * (signs[0] + s))
    return value * reduce(jnp.minimum, map(abs, args))


def omp(v, scheme):
    a, b, c, d, e, f, g, h = v
    m, n = {'OMP6_HR': (0.015, 0.0), 'OMP6_LD': (0.001, 0.0), 'OMP6_CD8': (0.0, -1 / 140)}[scheme]
    # 常量运算按设备精度进行。
    m, n = jnp.asarray(m, d.dtype), jnp.asarray(n, d.dtype)
    t, u = 0.5 * (m + n), 0.5 * (m - n)
    y = (
        60 * t * h
        + (1 - 60 * u - 360 * t) * g
        + (-8 + 360 * u + 900 * t) * f
        + (37 - 900 * u - 1200 * t) * e
        + (37 + 1200 * u + 900 * t) * d
        + (-8 - 900 * u - 360 * t) * c
        + (1 + 360 * u + 60 * t) * b
        - 60 * u * a
    ) / 60
    pred = d + minmod(e - d, d - c)
    k, r, l = c + e - 2 * d, d + f - 2 * e, b + d - 2 * c
    mid = 0.5 * (d + e) - 0.5 * minmod(4 * k - r, 4 * r - k, r, k)
    left = d + 0.5 * (d - c) + 4 * minmod(4 * l - k, 4 * k - l, k, l) / 3
    extra = d + 4 * (d - c)
    low = jnp.maximum(jnp.minimum(jnp.minimum(d, e), mid), jnp.minimum(jnp.minimum(d, extra), left))
    high = jnp.minimum(
        jnp.maximum(jnp.maximum(d, e), mid), jnp.maximum(jnp.maximum(d, extra), left)
    )
    return jnp.where((y - d) * (y - pred) >= 1.0e-10, y + minmod(high - y, low - y), y)


def unit(x):
    # frexp 的指数对应的 2 的幂。指示子含正 epsilon，均为正规数。
    i, shift = (jnp.int32, 23) if x.dtype == jnp.float32 else (jnp.int64, 52)
    exp = (lax.bitcast_convert_type(x, i) >> shift) + 1
    return lax.bitcast_convert_type(exp << shift, x.dtype)


def seven(v, scale, symbo, div):
    a, b, c, d, e, f, g, h = v
    p = [
        -2 * a + 9 * b - 18 * c + 11 * d,
        b - 6 * c + 3 * d + 2 * e,
        -2 * c - 3 * d + 6 * e - f,
        -11 * d + 18 * e - 9 * f + 2 * g,
    ]
    q = [
        -6 * a + 24 * b - 30 * c + 12 * d,
        6 * c - 12 * d + 6 * e,
        6 * d - 12 * e + 6 * f,
        12 * d - 30 * e + 24 * f - 6 * g,
    ]
    r = [-6 * v[k] + 18 * (v[k + 1] - v[k + 2]) + 6 * v[k + 3] for k in range(5 if symbo else 4)]
    candidates = [
        -3 * a + 13 * b - 23 * c + 25 * d,
        b - 5 * c + 13 * d + 3 * e,
        -c + 7 * d + 7 * e - f,
        3 * d + 13 * e - 5 * f + g,
    ]
    if symbo:
        p.append(-26 * e + 57 * f - 42 * g + 11 * h)
        q.append(18 * e - 48 * f + 42 * g - 12 * h)
        candidates.append(25 * e - 23 * f + 13 * g - 3 * h)
    if scale is not None:
        p, q, r = ([div(i, scale) for i in t] for t in (p, q, r))
    if symbo:
        s = [720 * x * x + 780 * y * y + 781 * z * z for x, y, z in zip(p, q, r)]
        s[-1] = reduce(jnp.maximum, s)
        s = [x + 2.592e-6 for x in s]
        ideal = (0.040195483373, 0.249380000671, 0.480268625626, 0.200977547673, 0.029178342658)
    else:
        s = [
            960 * x * x + 1040 * y * y + 1043 * z * z + 80 * x * z + 3.456e-4
            for x, y, z in zip(p, q, r)
        ]
        ideal = (1.0, 12.0, 18.0, 4.0)
    factor = unit(reduce(jnp.maximum, s))
    s = [div(t, factor) for t in s]
    weights = []
    for k, value in enumerate(ideal):
        for j, indicator in enumerate(s):
            if j != k:
                value = value * (indicator if symbo else indicator * indicator)
        weights.append(value)
    total = sum(weights)
    if d.dtype == jnp.float32:
        # 权重下溢的面按相对比例恢复，不为整个网格归约一个判据。
        largest = s[0]
        best = jnp.full_like(largest, ideal[0])
        for i, t in zip(ideal[1:], s[1:]):
            best = jnp.where(t > largest, i, best)
            largest = jnp.maximum(t, largest)
        relative = []
        for i, t in zip(ideal, s):
            ratio = div(largest, t)
            w = (div(i, best)) * ratio
            relative.append(jnp.minimum(w if symbo else w * ratio, 1e30))
        top = reduce(jnp.maximum, relative)
        weights = [jnp.where(total > 0, w, div(r, top)) for w, r in zip(weights, relative)]
        total = sum(weights)
    return div(sum(w * c for w, c in zip(weights, candidates)), 12 * total)


def fifth(v, valid, scale, div=truediv):
    if scale is None:
        return weno5_value(v, valid, div)
    a, b, c, d, e = v
    ql, qm, qr = 2 * a - 7 * b + 11 * c, -b + 5 * c + 2 * d, 2 * c + 5 * d - e

    def smooth(x, y):
        x, y = div(x, scale), div(y, scale)
        return 13 * x * x + 3 * y * y + 12e-6

    sl = smooth(a - 2 * b + c, a - 4 * b + 3 * c)
    sm = smooth(b - 2 * c + d, b - d)
    sr = smooth(c - 2 * d + e, 3 * c - 4 * d + e)
    least = jnp.minimum(jnp.where(valid[0], sl, sm), jnp.minimum(sm, jnp.where(valid[2], sr, sm)))
    x, y, z = div(least, sl), div(least, sm), div(least, sr)
    wl, wm, wr = jnp.where(valid[0], x * x, 0.0), 6 * y * y, jnp.where(valid[2], 3 * z * z, 0.0)
    return subset_value(valid, ql, qr, wr * qr + wm * qm + wl * ql, wr + wm + wl, div)


# 同一模板在正、负通量和五个分量间复用追踪结果。
@jit(static_argnames=('scheme', 'style', 'div'))
def value(v, scheme, valid, boundary, scale, level=None, style=0, div=truediv):
    a, b, c, d, e, f, g, _ = v
    if scheme == 'WENO3':
        dl, dr = d - c, e - d
        x, y = (dl, dr) if scale is None else (div(dl, scale), div(dr, scale))
        bl, br = x * x + 1.0e-6, y * y + 1.0e-6
        small = jnp.minimum(bl, br)
        l, r = div(small, bl), div(small, br)
        l, r = l * l, 2 * r * r
        return div(l * (d + 0.5 * dl) + r * (d + 0.5 * dr), l + r)

    def end():
        return fifth(v[1:6], valid, scale, div)

    if scheme == 'WENO5':
        return end()

    def interior(name):
        if name == 'UP7':
            return (-3 * a + 25 * b - 101 * c + 319 * d + 214 * e - 38 * f + 4 * g) / 420
        if name == 'NND2':
            return d + 0.5 * minmod(e - d, d - c)
        if name.startswith('OMP6_'):
            return omp(v, name)
        if name in ('WENO7', 'WENO7_SYMBO'):
            return seven(v, scale, name == 'WENO7_SYMBO', div)
        raise NotImplementedError(name)

    if level is None:
        result = interior(scheme)
        return result if boundary is None else jnp.where(boundary, end(), result)

    # 各面独立选择混合档位，开口和最末档共用闭合式。
    first = 'OMP6_HR' if style == 1 else 'UP7'
    result = jnp.where(level == 2, interior('WENO7'), interior(first))
    last = (level != 1) & (level != 2)
    if style == 1:
        result = jnp.where(last, interior('NND2'), result)
    else:
        boundary = last if boundary is None else boundary | last
    return result if boundary is None else jnp.where(boundary, end(), result)
