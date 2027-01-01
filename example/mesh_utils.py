"""回收入口平板示例用的张量积坐标、面连接和原生网格写出。只依赖 NumPy。"""

import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
HALO = 4
NY = 33
NZ = 17
DZ = 1 / 128


def coordinates(i0, i1, k0, k1, dx, height, ny=NY, dz=DZ):
    """全局节点编号含两端。坐标在 halo 内沿同一解析式延拓，周期端也不折回。"""
    x = np.arange(i0 - HALO, i1 + HALO + 1) * dx
    eta = np.arange(-HALO, ny + HALO) / (ny - 1)
    y = height * np.sinh(5 * eta) / np.sinh(5)
    z = np.arange(k0 - HALO, k1 + HALO + 1) * dz
    return np.stack(np.broadcast_arrays(x[None, None, :], y[None, :, None], z[:, None, None]))


def face(block, side, shape, start=(0, 0), stop=None):
    # 删去法向维，余下两维沿用 (z, y, x) 顺序。范围含起点、不含终点。
    axis = 'zyx'.index(side[0])
    return dict(block=block, face=side, start=start, stop=stop or shape[:axis] + shape[axis + 1:])


def connect(left, right):
    return dict(left=left, right=right, tangential_permutation=[0, 1], tangential_signs=[1, 1])


def write_mesh(folder, spacing, coords, links, boundaries, initial):
    target = HERE / 'mesh' / folder
    target.mkdir(parents=True, exist_ok=True)
    blocks = []
    for name, xyz in coords.items():
        path = target / f'{name}.npz'
        np.savez(path, coordinates=xyz)
        shape = [n - 2 * HALO for n in xyz.shape[1:]]
        blocks.append(dict(name=name, shape_zyx=shape, halo=HALO, spacing_xyz=spacing,
                           coordinates=path.name, sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
        print(f'{name}  (nz, ny, nx) = {tuple(shape)}')
    mesh = dict(format='mooncfd-independent-supplied-curved-nodal-blocks-v1',
                blocks=blocks, connections=links, boundaries=boundaries)
    (target / 'mesh.json').write_text(json.dumps(mesh, indent=2) + '\n', encoding='utf-8')
    np.savez(target / 'initial.npz', **initial)
    print(target)
