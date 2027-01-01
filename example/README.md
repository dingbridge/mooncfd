# 示例

随包两个示例，命令都在发布包根目录用 Bash 执行，每次运行的 `--output` 都要是一个尚不存在的路径。只用 CPU 时先设置 `JAX_PLATFORMS=cpu`。命令行选项、边界类型、回收配置的各键和续算规则见[运行说明](../README.md)，这里不重复。

## 四块凹腔

Ma 2 均匀来流流过一个带射流的矩形凹腔。入口放在平板前缘上游 1 的位置，前缘之前的底面是对称面，边界层从前缘开始发展。同一份四块网格演示三块共边、面上边界分段、单设备运行、续算和多设备分配。

网格间距为 0.1，展向从 0 到 0.8，周期。

| 块名 | x 范围 | y 范围 |
|---|---|---|
| `upstream` | −1 到 3 | 0 到 1 |
| `cover` | 3 到 4 | 0 到 1 |
| `cavity` | 3 到 4 | −1 到 0 |
| `downstream` | 4 到 6 | 0 到 1 |

`cover` 的左右两面分别连接 `upstream` 和 `downstream`，下方与 `cavity` 相连。沿凹腔开口，只有 x = 3 和 x = 4 的两条展向边各有三块相接。四块的 `z-high` 各接自己的 `z-low`。

[cavity.json](cavity.json) 是瞬态 `SSPRK3`，`dt = 5e-4`，无黏项用 `WENO5`、`SW` 和特征重构，黏性项用 `CD8`。它的 `boundary_mapping` 有六个标签：

| 标签 | 类型 | 在哪 |
|---|---|---|
| `inlet_farfield` | 特征远场，来流状态 ρ, u, v, w, T = 1, 1, 0, 0, 1 | `upstream` 的 x 低端 |
| `preplate_symmetry` | 对称 | `upstream` 的底面前缘之前，−1 ≤ x < 0 |
| `wall` | 绝热壁 | 平板段、凹腔底的两段和凹腔两个侧壁 |
| `jet` | 超声速入口，给定状态 `[0.7, 0, 0.8, 0, 1]`，沿 +y 方向 | 凹腔底 3.4 ≤ x < 3.6 |
| `top_farfield` | 特征远场，来流状态同入口 | `upstream`、`cover`、`downstream` 的顶面 |
| `outlet` | 外推出口 | `downstream` 的 x 高端 |

### 生成网格并运行

`make_mesh.py` 在 `example/mesh/` 生成 `mesh.json` 和四个以块名命名的坐标 NPZ，每块各面带 4 层 halo。`dt = 5e-4`，来流从入口走到出口（x 从 −1 到 6）用时 t = 7。下面的三条求解命令按需运行：第二条依赖第一条写出的 checkpoint，第三条需要两张可见 GPU。

```bash
python -B example/make_mesh.py

# 1) 单设备算到 t = 3，每 2000 步存 flow 和 checkpoint
python -B -X utf8 -m mooncfd.run --config example/cavity.json --mesh example/mesh \
  --uniform 1 1 0 0 1 --precision fp64 --end-time 3 --checkpoint-every 2000 --save-every 2000 --output run_single

# 2) 从 t = 3 的 checkpoint 续算到 t = 7
python -B -X utf8 -m mooncfd.run --config example/cavity.json --mesh example/mesh \
  --flow run_single/checkpoint_000006000 --end-time 7 --precision fp64 --save-every 2000 --output run_resume

# 3) 一个进程用两张 GPU 算到 t = 7
python -B -X utf8 -m mooncfd.launcher --devices 2 \
  --config example/cavity.json --mesh example/mesh --uniform 1 1 0 0 1 \
  --precision fp64 --end-time 7 --save-every 2000 --output run_two_gpus
```

有四张可见 GPU 时，把第三条的 `--devices 2` 改为 `--devices 4`，每张 GPU 分到一块。

### 跑完看什么

到达终时停止时，`summary.json` 顶层的 `stop_reason` 为 `end_time`，`steps_this_run` 是本次推进的步数，`status.step` 是累计步号。瞬态的最后一步截到终时；按 `dt = 5e-4` 走满 14000 步时累计时间比 t = 7 小一点，所以会再走一个截断步，终场落在第 14001 步。

| 输出目录 | 累计步号 | 最后一个 flow | 最后一个 checkpoint |
|---|---|---|---|
| `run_single` | 6000 | `flow_000006000.npz` | `checkpoint_000006000/` |
| `run_resume` | 14001 | `flow_000014001.npz` | 未启用 |
| `run_two_gpus` | 14001 | `flow_000014001.npz` | 未启用 |

## 回收入口平板

Ma 6 冷壁平板，从已经有边界层的中段开始算，x 的零点在回收入口。算例沿 x 切成两块，单设备和双设备用同一份输入。

```text
       recycle_inlet     采样面        块间接口                      outlet
              ↓            ↓             ↓                            ↓
 x (mm)       0           150           200                          400
              ├────────────┆─────────────┼────────────────────────────┤
              │         upstream         │         downstream         │
              └──────────────────────────┴────────────────────────────┘
                            全底面 cold_wall，Tw/T∞ = 3
```

入口和取样面都在 `upstream`，回收距离 150 mm，每 5 步更新一次；顶边在 100 mm 高处给来流。来流 Ma 6，`T∞ = 100 K`，壁温 300 K，`Re = 5 × 10⁵`（参考长度 100 mm）。展向 12.5 mm，每块的 `z-high` 接自己的 `z-low`，配置里设 `"cgns": {"coordinate_check": "periodic"}`。回收设置见 [recycling.json](recycling.json)。

### 生成网格并运行

`make_recycling_mesh.py` 在 `example/mesh/recycling/` 生成 `mesh.json`、两块的坐标 NPZ 和 `initial.npz`。初场是铺到全域的入口解析剖面，按块名存 `[ρ,u,v,w,T]`。来流走完 400 mm 的计算域用时 t = 4。

```bash
python -B example/make_recycling_mesh.py
python -B -X utf8 -m mooncfd.run --config example/recycling.json --mesh example/mesh/recycling \
  --initial example/mesh/recycling/initial.npz --precision fp64 --end-time 4 \
  --checkpoint-every 8000 --save-every 4000 --output run_recycling
```

入口每 5 步更新一次，每个 checkpoint 目录里的 `inflow.json` 保存累计更新次数、最近更新步号和最近至多 500 次更新的明细。运行后在根目录执行下面的命令，输出最后一次更新的步号和更新次数：

```bash
python - <<'PY'
import json
from pathlib import Path

info = json.loads(Path('run_recycling/checkpoint_000016000/inflow.json').read_text(encoding='utf-8'))
print(info['scalars']['last_update_step'], info['scalars']['updates'])
PY
```

### 双设备

算例只有两块，最多用两个设备。

```bash
python -B -X utf8 -m mooncfd.launcher --devices 2 --sample-block upstream \
  --config example/recycling.json --mesh example/mesh/recycling --initial example/mesh/recycling/initial.npz \
  --precision fp64 --end-time 4 --checkpoint-every 8000 --save-every 4000 --output run_recycling_two
```

## 加密到千万节点

两个生成器加 `--big`，在同一布局上把网格加密到约 1,000 万节点，用单精度按同样的终时运行。

```bash
# 四块凹腔：间距 0.01，展向长度 1.4
python -B example/make_mesh.py --big
python -B -X utf8 -m mooncfd.run --config example/cavity.json --mesh example/mesh_big \
  --uniform 1 1 0 0 1 --precision fp32 --end-time 7 --save-every 2000 --output run_cavity_big

# 回收入口平板
python -B example/make_recycling_mesh.py --big
python -B -X utf8 -m mooncfd.run --config example/recycling.json --mesh example/mesh/recycling_big \
  --initial example/mesh/recycling_big/initial.npz --precision fp32 --end-time 4 \
  --checkpoint-every 8000 --save-every 4000 --output run_recycling_big
```

这两个网格上的单卡速度见[速度参考](../README.md#速度参考)。
