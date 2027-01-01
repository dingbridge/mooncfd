"""守恒量、基本量、物性和共用数值运算。"""

import jax
import jax.numpy as jnp
from jax import lax


# 设备核中显式指定舍入的标量运算。
def fma64(x, y, z):
    """双精度乘加，保留完整乘积后舍入一次。"""
    args = jnp.broadcast_arrays(*(jnp.asarray(v, jnp.float64) for v in (x, y, z)))
    return lax.fma(*args)


def sqrt(x):
    y = jnp.sqrt(x)
    if x.dtype != jnp.float32:
        return y
    # GPU libdevice 的 sqrt.approx.f32 允许一个末位误差。对正规数，把 x 和 y²
    # 用同一个二进制指数表示。整数残差远小于 2^31，只需低 32 位。
    # 与 (s ± 1/2)² 比较可用整数条件 residual > s、residual < 1-s。
    ix = lax.bitcast_convert_type(x, jnp.int32)
    iy = lax.bitcast_convert_type(y, jnp.int32)
    exp = (ix >> 23) - 127
    m = (ix & 0x7FFFFF) | 0x800000
    s = iy - (((exp >> 1) + 126) << 23)
    residual = (m << (23 + (exp & 1))) - s * s
    adjustment = (residual > s).astype(jnp.int32) - (residual < 1 - s).astype(jnp.int32)
    return lax.bitcast_convert_type(
        jnp.where((ix >= 0x800000) & (ix < 0x7F800000), iy + adjustment, iy), jnp.float32
    )


# 三维点积和坐标轴排列。
def dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def line(a, axis):
    """将指定轴移到末维，只保留该方向的 halo。"""
    sel = [slice(None)] * (a.ndim - 3) + [slice(4, -4)] * 3
    sel[-1 - axis] = slice(None)
    return jnp.moveaxis(a[tuple(sel)], -1 - axis, -1)


# 无量纲守恒量、原始量及 Sutherland 物性。
def conservative(p, gas):
    rho, u, v, w, temperature = p
    energy = 0.5 * (u * u + v * v + w * w) + gas.cv * temperature
    return jnp.stack((rho, rho * u, rho * v, rho * w, rho * energy))


def primitive(q, gas):
    rho = q[0]
    u, v, w = q[1:4] / rho
    temperature = (q[4] - 0.5 * rho * (u * u + v * v + w * w)) / (rho * gas.cv)
    return jnp.stack((rho, u, v, w, temperature))


@jax.jit
def properties(p, gas):
    t = p[4]
    return (
        p[0] * t / gas.denominator,
        jnp.sqrt(t) / gas.mach,
        gas.mu0 * sqrt(t * t * t) / (gas.sutherland + t),
    )


# 将不同宽度的外层场映射到统一的模板布局。
def trim(a, h):
    extra = h - 4
    if extra < 0:
        # 低阶合法模板只读取实际 halo。向外补齐未使用的位置，复用四层布局的扁平寻址。
        widths = ((0, 0),) * (a.ndim - 3) + ((-extra, -extra),) * 3
        return jnp.pad(a, widths, mode='edge')
    return a if not extra else a[..., extra:-extra, extra:-extra, extra:-extra]
