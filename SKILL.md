---
name: mooncfd
description: 运行、配置、续算、排错或修改 JAX 求解器 mooncfd 时使用。涵盖网格与边界配置、湍流入口、多设备分配、代码位置和已知限制。
---

# mooncfd

mooncfd 用节点型有限差分求解可压缩 Navier–Stokes 方程。它采用独立多块配置，单块网格也按多块的方式给出，可以读取 CGNS/HDF5，也能在一个进程中使用多张 GPU。瞬态方法有 `SSPRK3` 和 `BDF2_DPLUR`；稳态的 DP-LUR 和 LU-SGS 名称指向同一实现。单精度和双精度均可使用，多设备运行时每个设备至少分到一块。

这份文件只放常用信息，完整说明见 [README.md](README.md)，可直接运行的例子见 [example/README.md](example/README.md)。

## 先把示例跑起来

在发布包根目录安装依赖，需要 Python 3.12 及以上：

```bash
python -m pip install -r requirements.txt
```

NVIDIA 显卡要把其中的 JAX 换成 GPU 版：`python -m pip install "jax[cuda12]==0.12.2"`，其余依赖照旧。读取 CGNS/HDF5 还需要 `h5py`。JAX 固定在 0.12.2：求解器的 GPU 核用 Pallas Mosaic GPU 写成，并用到少量 JAX 内部接口，没有在其他版本上验证过。本地可见 GPU 的计算能力均不低于 8.6 时走这些核；其余 GPU 和 CPU 走 JAX 数组实现，速度明显更低。

下面的命令依次生成四块凹腔的网格、单设备运行、从 checkpoint 续算和双卡运行。每次都要换一个新的 `--output` 路径。

```bash
python -B example/make_mesh.py

# 单设备算到 t = 3
python -B -X utf8 -m mooncfd.run --config example/cavity.json --mesh example/mesh \
  --uniform 1 1 0 0 1 --precision fp64 --end-time 3 --checkpoint-every 2000 --save-every 2000 --output run_single

# 从 t = 3 的 checkpoint 续算到 t = 7
python -B -X utf8 -m mooncfd.run --config example/cavity.json --mesh example/mesh \
  --flow run_single/checkpoint_000006000 --end-time 7 --precision fp64 --save-every 2000 --output run_resume

# 一个进程使用两张 GPU 算到 t = 7
python -B -X utf8 -m mooncfd.launcher --devices 2 \
  --config example/cavity.json --mesh example/mesh --uniform 1 1 0 0 1 \
  --precision fp64 --end-time 7 --save-every 2000 --output run_two_gpus
```

回收入口示例用 `python -B example/make_recycling_mesh.py` 生成两块网格和解析初场，单设备算到 t = 4：

```bash
python -B -X utf8 -m mooncfd.run --config example/recycling.json --mesh example/mesh/recycling \
  --initial example/mesh/recycling/initial.npz --precision fp64 --end-time 4 \
  --checkpoint-every 8000 --save-every 4000 --output run_recycling
```

只用 CPU 时，先设置 `JAX_PLATFORMS=cpu`。双设备 CPU 示例还要设置 `JAX_NUM_CPU_DEVICES=2`，并在命令中添加 `--backend cpu`。

使用时记住这些要点：

- `mooncfd.run` 使用一个设备；`mooncfd.launcher` 把独立多块分配给本进程的多个设备。
- 配置是 UTF-8 JSON，`format` 决定装配方式。`--uniform`、`--initial`、`--flow` 三类初始场必须恰选一个。续算也要给 `--config`、`--mesh` 和新的 `--output`。
- flow 的 `q_i_j` 使用从 0 开始的组序号 `i` 和块序号 `j`，按 `__metadata__` 中的 `members` 映射到 `[组名, 块名]`。多设备按逻辑 rank 依次列出各自的块。配置、网格和模型匹配的独立多块算例可以用 flow 跨入口续算；checkpoint 要用原入口和原精度，多设备还要保持设备数和块分配。
- `backend.configure` 通过 `setdefault` 设置 `XLA_PYTHON_CLIENT_ALLOCATOR=cuda_async`、`XLA_PYTHON_CLIENT_PREALLOCATE=false` 和 `XLA_CLIENT_MEM_FRACTION=0.95`，已有环境变量不会被覆盖；只设置了旧名 `XLA_PYTHON_CLIENT_MEM_FRACTION` 时沿用该值。Linux 上还会给 `XLA_FLAGS` 追加 `--xla_gpu_enable_command_buffer=+WHILE,+CONDITIONAL`。
- 编译缓存优先使用 JAX 已配置的路径，其次是 `numerics.compile_cache_dir`。两者都未设置时，使用系统缓存根目录下的 `mooncfd/compile-cache`。把 `numerics.compile_cache` 设为 `false` 可以关闭缓存。

## 配置网格和边界

先在网格中给边界面贴标签，再用 `boundary_mapping` 给每个标签指定 `type` 和可选的 `parameters`。下表中的 `state` 和 `backflow_state` 都按 `[ρ, u, v, w, T]` 排列。

| `type` | `parameters` | 用途 |
|---|---|---|
| `wall` | 可选 `temperature` | 无滑移壁。正值为等温壁，省略或非正值为绝热壁。 |
| `slip` / `symmetry` | 无 | 滑移壁，去除法向速度，保留切向速度。 |
| `supersonic_inlet` | `state` | 用给定的五个原始量指定入口外态。 |
| `extrapolation` / `supersonic_outlet` | 无 | 从内部状态外推。 |
| `pressure_outlet` | `pressure`，可选 `backflow_state` | 按背压算出的外向法向速度小于或等于 0 时使用 `backflow_state`，缺失时报错。 |
| `characteristic_farfield` | `state` | 根据参考态的外向法向速度与声速，采用给定状态、特征关系或内部状态。 |
| `turbulent_inlet` | 合成入口需 `state`，可配脉动参数 | 命令行的合成入口走独立多块，要求 x 法向的张量积入口面。 |
| `custom` | `provider`，可选 `args` | 已注册的提供者返回形状为 `(5, n)` 的原始量。内置 `constant` 需要 `args.state`。 |

绝热壁可以直接写 `{"type": "wall"}`；指定正的 `parameters.temperature` 就会改用等温壁。DNS 和 LES 建议用等温壁，WMLES 和回收入口也要求等温壁。要模拟绝热壁时，先估算绝热壁温，再作为等温壁温传入，公式见 [README.md](README.md#边界条件)。

原生 `mesh.json` 和 CGNS/HDF5 的输入要求见[多块网格说明](README.md#多块网格怎么给)。单块网格也按多块格式给，注意点见 [README.md](README.md#单块网格)：周期方向两端节点重叠、连接写自连接，一块最多用一张卡。随包有两个网格生成器：[example/make_mesh.py](example/make_mesh.py) 生成四块凹腔，入口在平板前缘上游，前缘之前的底面是对称段；[example/make_recycling_mesh.py](example/make_recycling_mesh.py) 生成回收入口平板，沿 x 切两块。两个示例的每块都把 `z-high` 接自己的 `z-low`，配置里设 `cgns.coordinate_check = "periodic"` 允许固定平移。两个生成器加 `--big` 都生成约 1,000 万节点的加密网格。

## 湍流入口怎么选

- **回收入口**：只用于独立多块。`inflow` 必填 `type`（`"recycling"`）、`label`、`x_inlet`、`x_recycle`、`delta99_inlet`、`wall_temperature`、`update_every` 和 `ema_tau`，`startup` 可选。入口标签对应唯一完整的 `x-low` 面，边界类型用 `supersonic_inlet` 或 `turbulent_inlet`。两个命令行入口都不允许把 `kw`、`sst`、`sst-legacy` 与回收控制器一起使用。[回收入口示例](example/recycling.json) 在入口块内取样，入口块整个 `y-low` 是一个等温 `wall`，壁温须与 `inflow.wall_temperature` 一致。双设备用 `--sample-block upstream`。在任一 checkpoint 目录的 `inflow.json` 里查入口更新记录。
- **合成入口**：使用 `turbulent_inlet`。参与合成的标签必须使用相同参数；回收控制器使用的标签会被合成控制器跳过。
- **定常壁面射流**：可用 `supersonic_inlet` 或 `characteristic_farfield`。随包示例在 `cavity` 的 `y-low` 面用两段 `wall` 夹一段 `supersonic_inlet`，并开启 `schemes.characteristic: true`；独立多块缺省为 `false`。
- **层流入口加壁面射流强制转捩**：不需要 `inflow`。入口放在前缘上游并给均匀来流，前缘前用 `symmetry`；转捩站位的壁面沿展向切成 壁|射流|壁。非定常射流要用 `custom`，在 `mooncfd.bc` 里注册按时刻给外态的提供者，并从脚本启动。完整写法见 [README.md](README.md#层流入口加壁面射流强制转捩)。

## 改代码时去哪找

生产代码都在包的顶层，每个文件对应一项功能。

| 位置 | 内容 |
|---|---|
| `run.py`、`launcher.py`、`host_relay.py` | 单设备命令行和两个入口共用的运行循环；多设备命令行；跨卡交换包经主机内存中转的可选入口（参数同 launcher） |
| `backend.py`、`mosaic.py` | 精度、设备与显存设置，核与数组实现的选择；Pallas Mosaic GPU 的逐点读写 |
| `config.py`、`grid.py`、`variables.py` | 配置、物性、格式 `SCHEMES` 与模型参数 `turbulence_setup`；网格、度量和块连接；状态变量与物性换算 |
| `bc_plan.py`、`bc.py`、`exchange.py` | 边界分区、交线约束与角点装配；物理边界求值、自定义边界 `register_provider` 与外层场刷新；块间共享节点、面和外层交换 |
| `flux.py`、`schemes.py`、`viscous.py`、`viscous_gpu.py` | 无黏格式与通量（SW / LF / HLLC 族 / AUSM⁺-up）、FSP、混合传感器与散度；重构模板与权重；黏性梯度、张量、散度与壁面采样；黏性项的 GPU 分块计算 |
| `solver.py`、`advance.py`、`steady.py` | 单设备求解器与诊断；右端项和显式时间推进；稳态与隐式推进 |
| `inflow.py`、`turbulence.py`、`wmles.py` | 回收入口与合成入口；k–ω、SGS、输运、闭合与主流场反馈；WMLES 壁面采样、平衡壁模与通量替换 |
| `io_flow.py` | flow 与 checkpoint 读写 |
| `distributed.py` 及 `distributed_*.py` | 多设备：`distributed.py` 装配与推进，`distributed_grid.py` 分区与网格装配，`distributed_exchange.py` 交换路由与传包，`distributed_bc.py` 边界与状态刷新，`distributed_flux.py` 通量与右端项，`distributed_turbulence.py` 模型与壁模，`distributed_inflow.py` 入口控制，`distributed_steady.py` 稳态、隐式与全局规约，`distributed_io.py` 分片读写 |

## 这些限制别漏掉

- JAX 固定在 0.12.2。计算能力低于 8.6 的 GPU（例如 A100）和 CPU 走 JAX 数组实现，能算，但速度明显低于 8.6 及以上的 GPU。
- `--perturb` 只对 `--uniform` 生效。回收入口启用 `inflow.startup` 时，读入第 0 步的 flow 也会施加启动扰动，恢复 checkpoint 不重复施加。`flux` 为 `HLLC`、`HLLC+`、`HLLC_LS` 或 `AUSM+UP` 时，`schemes.inviscid` 要设为 `WENO5`。
- SST 需要域内至少一处 `wall`。WMLES 需要至少一处等温壁，所有 `wall` 都必须等温，网格还要有合适的交换节点。
- 稳态 RANS 先用 `--turbulence kw` 起步，算一段时间后从 flow 续算换成 `--turbulence sst`，不要用 checkpoint 目录换模型；两步的入口 k、ω 保持一致。写法见 README 的“稳态 RANS：先用 k-ω，再换 SST”一节。
- 网格尺寸要结合所选格式检查，格式所需的 halo 和最小核心节点数在 `config.py` 的 `SCHEMES` 里。示例的 `WENO5` 和 `CD8` 都要求每方向至少 9 个核心节点、4 层 halo。
- 单精度下，稳态隐式方法和 `BDF2_DPLUR` 会把低于 `1e-6` 的 `rtol`、`atol` 抬到 `1e-6`，把低于 `1e-4` 的 `fd_epsilon` 抬到 `1e-4`。每个参数名在进程内首次调整时发出 `RuntimeWarning`。
