"""生成示例网格：Ma 2 气流流过一个带射流的矩形凹腔（四块结构网格，各带 4 层 halo）。

x–y 剖面（展向周期，入口在前缘上游 1 的位置）：

    y = 1    ┌──────────────────────────────────────────────┐  top_farfield
             │        upstream    │  cover   │ downstream │
    y = 0    ╞═════╦──────────────┴────┬─────┴─────┬──────┘  symmetry │ wall
                    │                 │           │
               wall │     cavity      │           │ wall
    y = -1          └─────────────────┴───────────┘  wall │ jet │ wall
              x = -1        x = 0           x = 3      x = 4       x = 6

块名和范围见 layout 里的 BLOCKS，块与块怎么连见 LINKS，每个面上的物理边界见 BOUNDARIES。
凹腔底面（cavity 的 y-low）由三段拼成：wall、jet、wall。

用法（在哪个目录执行都行，文件写在本脚本旁的 mesh/ 里）：python example/make_mesh.py
加 --big 时同一布局加密到间距 0.01、展向加长到 1.4，约 1,100 万节点，写到 mesh_big/ 里。
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

HALO = 4  # 每块外侧的 halo 层数
# 两档网格的间距 h（三个方向相同，各块的逻辑间距必须一致）和全域核心节点数 NX, NY, NZ（x -1…6，y -1…1）
MESH = {'small': (0.1, 71, 21, 9), 'big': (0.01, 701, 201, 141)}


def layout(h, nx, ny, nz):
    """按间距给出入口到前缘的格子数 LEAD、凹腔开口指标 LIP、块范围 BLOCKS、连接 LINKS 和物理边界 BOUNDARIES。"""
    cell = round(1.0 / h)  # 每单位长度的格子数，下面的指标都按它换算
    lead = round(1.0 / h)  # 入口到前缘的格子数；这一段底面是对称段
    lip = cell  # 凹腔开口所在的 y 指标（y = 0）；它上方到 y = 1，下方到凹腔底 y = -1
    a, b = lead + 3 * cell, lead + 4 * cell  # 凹腔两个侧壁的 x 指标（x = 3、x = 4）
    jet0, jet1 = round(3.4 / h) - 3 * cell, round(3.6 / h) - 3 * cell  # 射流两端在 cavity 内的局部 x 指标

    # 块名 → 核心节点的 x、y 起止指标（含两端）；x 指标 0 对应入口 x = -1
    blocks = {
        'upstream': (0, a, lip, ny - 1),
        'cover': (a, b, lip, ny - 1),
        'cavity': (a, b, 0, lip),
        'downstream': (b, lead + 6 * cell, lip, ny - 1),
    }

    # 块之间的连接：(左块, 左面, 右块, 右面)。相邻两面节点一一对应、同向；每块的 z-high 接自己的 z-low，展向周期
    links = [
        ('upstream', 'x-high', 'cover', 'x-low'),
        ('cover', 'x-high', 'downstream', 'x-low'),
        ('cover', 'y-low', 'cavity', 'y-high'),
        *((name, 'z-high', name, 'z-low') for name in blocks),
    ]

    # 物理边界：(块, 面, 标签, 切向起点, 切向终点)。切向两个指标按 z,y（x 面）、z,x（y 面）排，
    # 区间半开；起点、终点为 None 表示整个面
    boundaries = [
        ('upstream', 'x-low', 'inlet_farfield', None, None),
        ('upstream', 'y-low', 'preplate_symmetry', (0, 0), (nz, lead)),  # 前缘之前 x -1…0
        ('upstream', 'y-low', 'wall', (0, lead), (nz, a + 1)),  # 平板 x 0…3
        ('upstream', 'y-high', 'top_farfield', None, None),
        ('cover', 'y-high', 'top_farfield', None, None),
        ('cavity', 'y-low', 'wall', (0, 0), (nz, jet0)),  # 凹腔底 x 3.0…3.4
        ('cavity', 'y-low', 'jet', (0, jet0), (nz, jet1)),  # 射流 x 3.4…3.6
        ('cavity', 'y-low', 'wall', (0, jet1), (nz, b - a + 1)),  # 凹腔底 x 3.6…4.0
        ('cavity', 'x-low', 'wall', None, None),
        ('cavity', 'x-high', 'wall', None, None),
        ('downstream', 'y-low', 'wall', None, None),
        ('downstream', 'y-high', 'top_farfield', None, None),
        ('downstream', 'x-high', 'outlet', None, None),
    ]
    return lead, lip, blocks, links, boundaries


def main(kind):
    h, nx, ny, nz = MESH[kind]
    lead, lip, blocks, links, boundaries = layout(h, nx, ny, nz)
    target = Path(__file__).resolve().parent / ('mesh_big' if kind == 'big' else 'mesh')
    target.mkdir(exist_ok=True)

    # 全域一份带 halo 的坐标（核心指标 i 对应数组下标 i + HALO），各块从里面切出来，
    # 接口两侧的坐标自然逐点相同
    k, j, i = np.indices((nz + 2 * HALO, ny + 2 * HALO, nx + 2 * HALO))
    xyz = np.stack(((i - HALO - lead) * h, (j - HALO - lip) * h, (k - HALO) * h)).astype(float)

    shapes, output = {}, []
    for name, (i0, i1, j0, j1) in blocks.items():
        # 块的核心指标范围 [i0, i1] 连同两侧各 HALO 层
        coords = xyz[:, :, j0 : j1 + 2 * HALO + 1, i0 : i1 + 2 * HALO + 1]
        assert coords.shape == (3, nz + 2 * HALO, j1 - j0 + 1 + 2 * HALO, i1 - i0 + 1 + 2 * HALO)
        shapes[name] = tuple(n - 2 * HALO for n in coords.shape[1:])  # 核心节点数 (nz, ny, nx)，不含 halo
        file = target / f'{name}.npz'
        np.savez(file, coordinates=coords)
        output.append(
            dict(
                name=name,
                shape_zyx=list(shapes[name]),
                halo=HALO,
                spacing_xyz=[h, h, h],
                coordinates=file.name,
                sha256=hashlib.sha256(file.read_bytes()).hexdigest(),
            )
        )

    def face(name, face, start=None, stop=None):
        axis = 'zyx'.index(face[0])
        shape = shapes[name]
        return dict(
            block=name,
            face=face,
            start=list(start or (0, 0)),
            stop=list(stop or shape[:axis] + shape[axis + 1 :]),
        )

    mesh = dict(
        format='mooncfd-independent-supplied-curved-nodal-blocks-v1',
        blocks=output,
        connections=[
            dict(
                left=face(a, fa),
                right=face(b, fb),
                tangential_permutation=[0, 1],
                tangential_signs=[1, 1],
            )
            for a, fa, b, fb in links
        ],
        boundaries=[dict(face(name, f, s0, s1), label=label) for name, f, label, s0, s1 in boundaries],
    )
    (target / 'mesh.json').write_text(json.dumps(mesh, indent=2) + '\n', encoding='utf-8', newline='\n')
    for b in output:
        print(f"{b['name']:>10}  (nz, ny, nx) = {tuple(b['shape_zyx'])}")
    print(f'间距 {h}，z 向 {(nz - 1) * h:g}，按块计 {sum(int(np.prod(s)) for s in shapes.values()):,} 个核心节点（接口节点每块各算一次）')
    print(f'written to {target / "mesh.json"}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--big', action='store_true', help='同一布局加密到约 1,100 万节点，写到 mesh_big/')
    main('big' if parser.parse_args().big else 'small')
