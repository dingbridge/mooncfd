"""回收入口平板沿 x 分两块，入口和采样面均在 upstream 内，展向各自接成周期。--big 生成约 1,000 万节点的加密网格。"""

import argparse
import json

import numpy as np

from mesh_utils import HALO, HERE, connect, coordinates, face, write_mesh

# 流向、法向、展向相对小网格的加密倍数。小网格每块流向 32 个间隔、法向 32 个、全展向 16 个。
SCALES = {'small': (1, 1, 1), 'big': (15, 5, 4)}
HEIGHT = 1.0


def initial_profile(y, config, shape):
    """把入口的解析平均剖面铺到全域。使用本例的单位外缘来流，启动扰动由求解器加入。"""
    gas, inlet = config['physics'], config['inflow']
    u = np.tanh(np.arctanh(0.99) * y / inlet['delta99_inlet'])
    cp = 1 / ((gas['gamma'] - 1) * gas['mach']**2)
    recovery = 1 + gas['prandtl']**(1 / 3) * 0.5 / cp
    tw = inlet['wall_temperature']
    temperature = tw + (recovery - tw) * u + (1 - recovery) * u**2
    temperature[-1] = 1
    zero = np.zeros_like(y)
    profile = np.stack((1 / temperature, u, zero, zero, temperature))
    return np.broadcast_to(profile[:, None, :, None], (5, *shape))


def main(kind):
    kx, ky, kz = SCALES[kind]
    nx, ny, nz = 32 * kx + 1, 32 * ky + 1, 16 * kz + 1
    dx, dz = 1 / (16 * kx), 0.125 / (16 * kz)
    shape = (nz, ny, nx)
    config = json.loads((HERE / 'recycling.json').read_text(encoding='utf-8'))
    if (config['inflow']['x_recycle'] / dx) % 1:  # 取样面必须落在网格面上
        raise SystemExit('x_recycle 不是 dx 的整数倍，请调整加密倍数')
    coords, initial = {}, {}
    links = [connect(face('upstream', 'x-high', shape), face('downstream', 'x-low', shape))]
    boundaries = [
        dict(face('upstream', 'x-low', shape), label='recycle_inlet'),
        dict(face('downstream', 'x-high', shape), label='outlet'),
    ]
    for name, i0 in [('upstream', 0), ('downstream', nx - 1)]:
        xyz = coordinates(i0, i0 + nx - 1, 0, nz - 1, dx, HEIGHT, ny, dz)
        coords[name] = xyz
        initial[name] = initial_profile(xyz[1, HALO, HALO:-HALO, HALO], config, shape)
        links.append(connect(face(name, 'z-high', shape), face(name, 'z-low', shape)))
        boundaries.extend([
            dict(face(name, 'y-low', shape), label='cold_wall'),
            dict(face(name, 'y-high', shape), label='top_farfield'),
        ])
    write_mesh('recycling_big' if kind == 'big' else 'recycling', (dx, HEIGHT / (ny - 1), dz),
               coords, links, boundaries, initial)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--big', action='store_true', help='同一几何加密到约 1,000 万节点，写入 mesh/recycling_big')
    main('big' if parser.parse_args().big else 'small')
