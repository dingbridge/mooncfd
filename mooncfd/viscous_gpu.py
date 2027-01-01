"""Mosaic GPU 的黏性节点、张量延拓和逐轴散度。索引有效性由写掩码及读侧限幅共同保证。"""

from math import prod

import jax
import jax.numpy as jnp
from jax import lax

from .mosaic import PARAMS, WIDTH, lanes, mg, read, write


def _blocks(n):
    return (n + WIDTH - 1) // WIDTH


def _index(n):
    raw = lax.axis_index('block') * WIDTH + lanes()
    return jnp.minimum(raw, n - 1), raw < n


def _flat(x):
    return x.reshape(*x.shape[:-3], -1)


def _xyz(i, shape):
    _, ny, nx = shape
    row = i // nx
    return i % nx, row % ny, row // ny


def _padded(x, y, z, shape, h):
    _, ny, nx = shape
    return ((z + h) * (ny + 2 * h) + y + h) * (nx + 2 * h) + x + h


def _derivative(src, q, stride, edge, degree, scale, order):
    """edge 低端为正、高端为负，绝对值为距端点的距离加一，零表示中心模板。"""
    central, inv, cd4, cd6 = scale
    weights = {2: (1,), 4: (8, -1), 6: (45, -9, 1), 8: (672, -168, 32, -3)}[degree]
    plus = [read(src, q + k * stride) for k in range(1, len(weights) + 1)]
    minus = [read(src, q - k * stride) for k in range(1, len(weights) + 1)]
    delta = [a - b for a, b in zip(plus, minus)]
    value = weights[0] * delta[0]
    for w, d in zip(weights[1:], delta[1:]):
        value = value + w * d
    value *= central
    if edge is None:
        return value
    distance = jnp.abs(edge)
    first = read(src, q)
    high = edge < 0
    d1 = jnp.where(high, minus[0], plus[0]) - first
    if degree <= 4:
        # CD2 和 CD4 的单侧差分可超过外层厚度，只有闭合节点向内取值。
        step = jnp.where(edge == 0, 0, jnp.where(high, -stride, stride))
        d2 = read(src, q + 2 * step) - first
        if degree == 2:
            end = 0.5 * (4 * d1 - d2) * inv
        else:
            d3 = read(src, q + 3 * step) - first
            d4 = read(src, q + jnp.where(distance == 1, 4 * step, 0)) - first
            back = jnp.where(high, plus[0], minus[0]) - first
            end = (
                jnp.where(
                    distance == 1,
                    48 * d1 - 36 * d2 + 16 * d3 - 3 * d4,
                    -3 * back + 18 * d1 - 6 * d2 + d3,
                )
                * cd4
            )
        return jnp.where(edge == 0, value, jnp.where(high, -end, end))
    d2 = jnp.where(high, minus[1], plus[1]) - first
    if order is not None:
        second = jnp.where(high, order[1], order[0]) == 2
        d1 = jnp.where(second, 0.5 * (4 * d1 - d2), d1)
    value = jnp.where(distance == 4, (delta[2] - 9 * delta[1] + 45 * delta[0]) * cd6, value)
    value = jnp.where(distance == 3, (minus[1] - 8 * minus[0] + 8 * plus[0] - plus[1]) * cd4, value)
    value = jnp.where(distance == 2, 0.5 * delta[0] * inv, value)
    return jnp.where(distance == 1, jnp.where(high, -d1, d1) * inv, value)


def nodes(p, geo, vg, gas=None, *, periodic=False):
    """一次读入度量，计算四个物理梯度。分子路径直接写紧凑交换布局。"""
    shape = nz, ny, nx = geo.inverse.shape
    h, degree = vg.extrapolation.shape
    n = prod(shape)
    sy, sx = p.shape[-2:]
    band = 4 if degree >= 6 else degree // 2
    gradient = gas is None
    # 单块回收入口的 x/y 两端均一阶，z 周期。多块按每条网格线的掩码闭合。
    count = 12 if gradient else 9 + 13 * (degree == 2)
    size = n if gradient else prod(p.shape[-3:])
    spacing = geo.spacing
    divisor = {2: 2, 4: 12, 6: 60, 8: 840}[degree]
    coeff = jnp.stack(
        ((1.0 / divisor) / spacing, 1.0 / spacing, 1.0 / (12 * spacing), 1.0 / (60 * spacing))
    )
    params = () if gradient else jnp.stack((gas.mu0, gas.sutherland, gas.heat))
    masks = () if periodic else tuple(x.reshape(-1).astype(jnp.int32) for x in vg.closed)
    order = vg.order if isinstance(vg.order, tuple) else (vg.order, vg.order)
    order = () if periodic else jnp.asarray(order, jnp.int32)
    thermal = ()
    if vg.thermal and vg.thermal[0].size:
        ids, matrix = vg.thermal
        thermal = ids, matrix.reshape(-1)

    @mg.kernel(
        grid=(_blocks(n),),
        grid_names=('block',),
        compiler_params=PARAMS,
        out_type=jax.ShapeDtypeStruct((count, size), p.dtype),
    )
    def molecular_tensor(field, area, jac, scales, gas_params, closed, orders, projection, out):
        i, valid = _index(n)
        x, y, z = _xyz(i, shape)
        q = _padded(x, y, z, shape, h)
        lines = z * ny + y, z * nx + x, y * nx + x
        edges = []
        for a, (j, length) in enumerate(zip((x, y, z), shape[::-1])):
            if periodic and a == 2:
                edges.append(None)
                continue
            low, high = j < band, j >= length - band
            if not periodic:
                low &= read(closed[2 * a], lines[a]) != 0
                high &= read(closed[2 * a + 1], lines[a]) != 0
            edges.append(jnp.where(low, j + 1, jnp.where(high, j - length, 0)))
        ends = None if periodic else (orders[0], orders[1])
        scale = [tuple(scales[k, a] for k in range(4)) for a in range(3)]
        metric = [[read(area.at[k, j], i) for k in range(3)] for j in range(3)]
        volume = read(jac, i)
        inv = 1.0 / volume if p.dtype == jnp.float64 else None
        gradients = []
        for c in range(4):
            d = [
                _derivative(field.at[c + 1], q, s, edges[a], degree, scale[a], ends)
                for a, s in enumerate((1, sx, sx * sy))
            ]
            if c == 3 and thermal:
                # 六个面按 z、y、x 去重。内部点安全地读首槽，按 id 跳过投影。
                zslot = jnp.where(z == 0, 0, ny * nx) + lines[2]
                yslot = 2 * ny * nx + jnp.where(y == 0, 0, (nz - 2) * nx) + (z - 1) * nx + x
                xslot = (
                    2 * ny * nx
                    + 2 * (nz - 2) * nx
                    + jnp.where(x == 0, 0, (nz - 2) * (ny - 2))
                    + (z - 1) * (ny - 2)
                    + y
                    - 1
                )
                slot = jnp.where(
                    (z == 0) | (z == nz - 1),
                    zslot,
                    jnp.where(
                        (y == 0) | (y == ny - 1),
                        yslot,
                        jnp.where((x == 0) | (x == nx - 1), xslot, 0),
                    ),
                )
                match = read(projection[0], slot) == i
                d = [
                    jnp.where(
                        match,
                        sum(read(projection[1], 9 * slot + 3 * j + k) * d[k] for k in range(3)),
                        d[j],
                    )
                    for j in range(3)
                ]
            row = []
            for j in range(3):
                dot = sum(d[k] * metric[j][k] for k in range(3))
                value = dot * inv if inv is not None else dot / volume
                row.append(value)
                if gradient:
                    write(out.at[3 * c + j], i, value, valid)
                elif degree == 2:
                    write(out.at[9 + 3 * c + j], q, value, valid)
            gradients.append(row)
        if gradient:
            return
        u, v, w, t = (read(field.at[c], q) for c in range(1, 5))
        mu = gas_params[0] * jnp.sqrt(t * t * t) / (gas_params[1] + t)
        trace = (2.0 / 3.0) * sum(gradients[j][j] for j in range(3))
        xx, yy, zz = [mu * (2.0 * gradients[j][j] - trace) for j in range(3)]
        xy, xz, yz = [mu * (gradients[a][b] + gradients[b][a]) for a, b in ((0, 1), (0, 2), (1, 2))]
        energy = [
            (mu * gas_params[2]) * gradients[3][j] + (u * a + v * b + w * c)
            for j, (a, b, c) in enumerate(((xx, xy, xz), (xy, yy, yz), (xz, yz, zz)))
        ]
        for c, value in enumerate((xx, xy, xz, yy, yz, zz, *energy)):
            write(out.at[c], q, value, valid)
        if degree == 2:
            write(out.at[21], q, mu, valid)

    out = molecular_tensor(
        _flat(p), _flat(vg.area), vg.jacobian.reshape(-1), coeff, params, masks, order, thermal
    )
    return out.reshape((4, 3, *shape) if gradient else (count, *p.shape[-3:]))


def pack(stress, energy, grad, mu, conductivity, h, correct):
    """将模型反馈写入带外层的九通道布局，CD2 附加梯度和传输系数。"""
    shape = mu.shape
    n = prod(shape)
    padded = tuple(k + 2 * h for k in shape)
    count = 9
    extra = ()
    if correct:
        extra = (grad.reshape(12, n), mu.reshape(-1))
        if conductivity is not None:
            extra += (conductivity.reshape(-1),)
        count += 13 + int(conductivity is not None)

    @mg.kernel(
        grid=(_blocks(n),),
        grid_names=('block',),
        compiler_params=PARAMS,
        out_type=jax.ShapeDtypeStruct((count, prod(padded)), stress.dtype),
    )
    def pack_feedback(t, e, fields, out):
        i, valid = _index(n)
        q = _padded(*_xyz(i, shape), shape, h)
        for j in range(9):
            src = t.at[j] if j < 6 else e.at[j - 6]
            write(out.at[j], q, read(src, i), valid)
        if correct:
            for j in range(12):
                write(out.at[j + 9], q, read(fields[0].at[j], i), valid)
            for j, src in enumerate(fields[1:]):
                write(out.at[j + 21], q, read(src, i), valid)

    return pack_feedback(_flat(stress), _flat(energy), extra).reshape(count, *padded)


def extend(core, vg, indices):
    """三个方向只读核心，x 覆盖全部棱角，y 去掉 x 外层，z 仅写切向核心。"""
    h, degree = vg.extrapolation.shape
    channels, sz, sy, sx = core.shape
    shape = nz, ny, nx = sz - 2 * h, sy - 2 * h, sx - 2 * h
    values = jax.new_ref(core.reshape(channels, -1))
    for axis, length in enumerate(shape[::-1]):
        lines = (sz * sy, sz * nx, ny * nx)[axis]
        stride = (1, sx, sx * sy)[axis]
        masks = tuple(
            mask.reshape(-1).astype(jnp.int32) for mask in vg.closed[2 * axis : 2 * axis + 2]
        )

        @mg.kernel(
            grid=(_blocks(lines), 2 * h, channels),
            grid_names=('block', 'face', 'channel'),
            compiler_params=PARAMS,
        )
        def extend_tensor(mapping, closed, coeff):
            i, valid = _index(lines)
            face, c = lax.axis_index('face'), lax.axis_index('channel')
            layer = face % h
            high = face >= h
            pos = jnp.where(high, length + h + layer, h - 1 - layer)
            if axis == 0:
                x, y, z = pos, i % sy, i // sy
                interior = (y >= h) & (y < h + ny) & (z >= h) & (z < h + nz)
                line = (z - h) * ny + (y - h)
            elif axis == 1:
                x, y, z = i % nx + h, pos, i // nx
                interior = (z >= h) & (z < h + nz)
                line = (z - h) * nx + x - h
            else:
                x, y, z = i % nx + h, i // nx + h, pos
                interior = valid
                line = i
            line = jnp.where(interior, line, 0)
            mask = jnp.where(high, read(closed[1], line), read(closed[0], line))
            extrap = interior & (mask != 0) & (c < 9)
            dest = (z * sy + y) * sx + x
            src = _padded(
                *(
                    read(m, j) if a != axis else m[pos]
                    for a, (m, j) in enumerate(zip(mapping, (x, y, z)))
                ),
                shape,
                h
            )
            step = jnp.where(extrap, jnp.where(high, -stride, stride), 0)
            start = jnp.where(extrap, dest + (layer + 1) * step, src)
            first = read(values.at[c], start)
            value = first
            for k in range(degree):
                # 极短的开放网格线没有完整单侧支撑，绝不读取对侧外层。
                point = start + min(k + 1, length - 1) * step
                value = value + coeff[layer, k] * (read(values.at[c], point) - first)
            write(values.at[c], dest, value, valid)

        extend_tensor(indices, masks, vg.extrapolation)
    return jax.freeze(values).reshape(core.shape)


def _project(tensor, curl, shape, h, axis, radius, rows):
    dims = tuple(n + (2 * radius if d == 2 - axis else 0) for d, n in enumerate(shape))
    size = prod(dims)

    @mg.kernel(
        grid=(_blocks(size),),
        grid_names=('block',),
        compiler_params=PARAMS,
        out_type=jax.ShapeDtypeStruct((4, size), tensor.dtype),
    )
    def project_tensor(data, normal, out):
        i, valid = _index(size)
        coords = [j - radius if a == axis else j for a, j in enumerate(_xyz(i, dims))]
        q = _padded(*coords, shape, h)
        area = [read(normal.at[axis, k], q) for k in range(3)]
        values = [read(data.at[k], q) for k in range(9)]
        for c in range(4):
            dot = sum(values[rows[k][c]] * area[k] for k in range(3))
            write(out.at[c], i, dot, valid)

    return project_tensor(_flat(tensor), _flat(curl)).reshape(4, *dims)


def accumulate(rhs, tensor, geo, vg, rows):
    """每次只保留一个方向的投影，再将相邻面之差写回同一 RHS。"""
    shape = geo.inverse.shape
    n = prod(shape)
    h, degree = vg.extrapolation.shape
    radius = degree // 2
    for axis in range(3):
        if axis:
            tensor, rhs = lax.optimization_barrier((tensor, rhs))
        projected = _project(tensor, vg.curl, shape, h, axis, radius, rows)
        _, _, my, mx = projected.shape
        stride = (1, mx, mx * my)[axis]
        result = jax.new_ref(rhs.reshape(-1))

        @mg.kernel(grid=(_blocks(n),), grid_names=('block',), compiler_params=PARAMS)
        def add_axis(data, inv, spacing, weights):
            i, valid = _index(n)
            x, y, z = _xyz(i, shape)
            j = (x, y, z)[axis]
            q = (z * my + y) * mx + x
            volume = read(inv, i)
            pairs = [
                (read(weights.at[k], j), read(weights.at[k], j + 1))
                for k in range(4 - radius, 4 + radius)
            ]
            for c in range(4):
                src = data.at[c]
                prev = read(src, q)
                left = right = 0.0
                for k, (lo, hi) in enumerate(pairs):
                    curr = read(src, q + (k + 1) * stride)
                    left = lo * prev + left
                    right = hi * curr + right
                    prev = curr
                # 尾部无效线程读取未改动的质量通道，避免与最后一个有效线程竞争。
                offset = jnp.where(valid, (c + 1) * n + i, 0)
                old = read(result, offset)
                write(result, offset, old + volume * (right - left) / spacing[axis], valid)

        add_axis(_flat(projected), geo.inverse.reshape(-1), geo.spacing, vg.weights[axis])
        rhs = jax.freeze(result).reshape(rhs.shape)
    return rhs
