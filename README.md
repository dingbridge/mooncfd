# mooncfd

mooncfd 是一款 JAX 版可压缩流求解器，空间离散采用节点型有限差分，求解可压缩 Navier–Stokes 方程。它采用独立多块配置，单块网格也按多块的方式给出，既能读取 CGNS/HDF5 网格，也能在一个进程中使用多张 GPU。

仓库还放了一份 [SKILL.md](SKILL.md)，方便 AI 编程助手快速查找运行方式、边界条件、湍流入口、代码位置和已知限制。

## 安装

在发布包根目录安装依赖，需要 Python 3.12 及以上：

```bash
python -m pip install -r requirements.txt
```

`requirements.txt` 固定了 `jax==0.12.2` 和 `jaxlib==0.12.2`，装的是 CPU 版。NVIDIA 显卡把 JAX 换成 GPU 版，其余依赖照旧：

```bash
python -m pip install "jax[cuda12]==0.12.2"
```

读取 CGNS/HDF5 网格还要安装 `h5py`。

**不要换 JAX 的版本。** 求解器的 GPU 核用 Pallas Mosaic GPU 写成，并用到少量 JAX 内部接口，只在 0.12.2 上验证过。本地可见 GPU 的计算能力均不低于 8.6（Ampere 及更新的架构，如 A40、RTX 3090、RTX 4090、H100）时走这些核；其余 GPU（例如计算能力 8.0 的 A100）和 CPU 走 JAX 数组实现，能算，但速度明显更低。

## 配置和网格怎么选

两个入口都用独立多块配置，JSON 的 `format` 为 `mooncfd-independent-multiblock-run-v1`。无论新算还是续算，两个入口都需要 `--config`、`--mesh` 和一个新的 `--output`。

场和坐标数组的空间轴顺序是 `(z, y, x)`，原始量按 `[ρ, u, v, w, T]` 排列，均按算例参考量无量纲化。

网格可以传含 `mesh.json` 的目录、网格 JSON 文件，或结构化 CGNS/HDF5 文件。原生供给坐标格式为 `mooncfd-independent-supplied-curved-nodal-blocks-v1`，各块逻辑间距相同，保留坐标文件与对应 SHA-256。CGNS 用三维单 Base、结构化 Zone、一对一连接和 Vertex 边界，`boundary_mapping` 键对应 FamilyName。支持单块或多块拓扑，可以从均匀场、按块原始量开始，也可以续算；可以配模型和入口控制器，均匀场和按块初场可配模型组文件。

配置时留意这几条：

- 配置要有顶层 `dt`、`schemes`、`boundary_mapping` 和 `physics`，其中 `physics` 要包含 `gamma`、`mach`、`reynolds`、`prandtl`、`reference_temperature`。
- `schemes.inviscid` 和 `schemes.viscous` 缺省分别是 `WENO7_SYMBO`、`CD8`。顶层 `viscous` 控制分子黏性，缺省为 `true`。`schemes.characteristic` 控制特征重构，缺省为 `false`。
- `flux` 为 `HLLC`、`HLLC+`、`HLLC_LS` 或 `AUSM+UP` 时，把 `schemes.inviscid` 设为 `WENO5`，`epsilon` 保持为 0（缺省值）。
- 请按 [config.py](mooncfd/config.py) 中的 `SCHEMES` 逐块核对网格尺寸：示例的 `WENO5` 和 `CD8` 都要求每个方向至少 9 个核心节点、4 层 halo。

## 边界条件

独立多块按名字给边界：网格给每个边界面块贴标签，配置里的 `boundary_mapping` 把标签映射成边界条件。映射的键必须与网格的物理边界标签完全一致，每个标签只写 `type` 和可选的 `parameters`。标签和它所在的面、范围都在网格里：原生 `mesh.json` 的每个边界面块带 `label`、`face`、`start`、`stop`，CGNS 里是 `FamilyName` 和 `PointRange`，见[多块网格怎么给](#多块网格怎么给)。随包的回收入口示例（[example/recycling.json](example/recycling.json)）映射了四个标签：

```json
"boundary_mapping": {
  "recycle_inlet": {"type": "supersonic_inlet", "parameters": {"state": [1, 1, 0, 0, 1]}},
  "cold_wall": {"type": "wall", "parameters": {"temperature": 3.0}},
  "top_farfield": {"type": "characteristic_farfield", "parameters": {"state": [1, 1, 0, 0, 1]}},
  "outlet": {"type": "extrapolation"}
}
```

`recycle_inlet` 所在的面由回收控制器逐点写入剖面，`state` 给出边界层外缘的来流。四块凹腔示例的六个标签（含射流入口和前缘前的对称段）见[示例说明](example/README.md#四块凹腔)。

| `type` | `parameters` | 含义 |
|---|---|---|
| `wall` | 可选 `temperature` | 无滑移壁。正数指定无量纲等温壁温，省略或非正数表示绝热。 |
| `slip` | 无 | 滑移壁，去除法向速度，保留切向速度。 |
| `symmetry` | 无 | 与 `slip` 相同。 |
| `supersonic_inlet` | `state`（必填） | 入口外态由五个无量纲原始量 `[ρ, u, v, w, T]` 指定。 |
| `extrapolation` | 无 | 从内部状态外推。 |
| `supersonic_outlet` | 无 | 与 `extrapolation` 相同。 |
| `pressure_outlet` | `pressure`（必填），`backflow_state`（可选） | 按背压和特征关系计算出口状态。算出的外向法向速度小于或等于 0 时改用 `backflow_state`，缺失则报错。 |
| `characteristic_farfield` | `state`（必填） | 设参考态的外向法向速度为 uₙ，参考声速为 c。uₙ ≤ −c 时取参考态，uₙ ≥ c 时取内部状态，其余情况按特征关系计算。 |
| `turbulent_inlet` | 合成入口需 `state`，脉动参数可选 | 命令行的合成入口只在独立多块上绑定。入口面须为 x 法向的张量积网格，所有参与合成的标签参数须一致。 |
| `custom` | `provider`，可选 `args` | 提供者按坐标和时刻返回形状为 `(5, n)` 的原始量，n 为区域节点数。内置 `constant` 从 `args.state` 取值。 |

状态量同样按算例参考量无量纲化。

绝热无滑移壁在 `boundary_mapping` 里直接写 `{"type": "wall"}`。等温壁写成 `{"type": "wall", "parameters": {"temperature": 3.0}}`，这里的 3.0 是回收入口示例里的无量纲壁温，即壁温与来流参考温度之比。

DNS 和 LES 建议使用等温壁，WMLES 和回收入口也要求等温壁。如果想模拟绝热壁，可以先估算绝热壁温，再把它作为等温壁温传入：T_aw = T∞(1 + r(γ−1)/2·M∞²)，恢复系数 r 在层流中取 √Pr，湍流中取 Pr^(1/3)。直接取总温 T₀ = T∞(1 + (γ−1)/2·M∞²) 会得到偏高的近似值。

## 湍流入口

### 回收入口

可直接运行的[回收入口示例](example/recycling.json)在入口下游 150 mm 取样，每 5 步更新一次。网格和运行命令见[示例说明](example/README.md#回收入口平板)。

两个命令行入口都只在独立多块配置下使用回收控制器。在顶层增加 `inflow` 对象，并把 `type` 设为 `"recycling"`。控制器会从指定网格面取样，重新缩放后更新入口。`boundary_mapping` 中对应标签可以用 `supersonic_inlet` 或 `turbulent_inlet`，但该标签不再参与合成脉动。

| 键 | 含义 |
|---|---|
| `label` | 必填。该标签只能出现一次，须覆盖一个块的整个 `x-low` 面，且面上 x 坐标恒定。 |
| `x_inlet`、`x_recycle` | 必填。分别对应入口和取样面的 x 坐标。两个面的 y、z 节点须匹配。取样面在采样块内的零基索引要满足 `4 ≤ i ≤ nx−5`。 |
| `delta99_inlet`、`theta_inlet` | 前者为必填的正边界层厚度，用于初始速度的 tanh 剖面。后者是正的目标动量厚度，省略时从解析剖面计算。 |
| `wall_temperature` | 必填，取正值。入口块须恰有一个 `wall` 区域，覆盖整个 `y-low` 面，壁温与此值一致。 |
| `freestream` | 来流 `[ρ, u, v, w, T]`，省略时取入口边界 `state` 的值。入口边界的 `state` 不能省。 |
| `update_every` | 必填，使用正整数。每当累计接受步号为该值的倍数时更新。 |
| `ema_tau` | 必填，统计平均的时间常数，取正值。 |
| `dt_nominal` | 控制器的名义时间步长，须为正值，缺省取顶层 `dt`。 |
| `span` | 可选，缺省为 `"periodic"`，回收统计按展向周期处理。周期面仍要在网格里用连接配对。 |
| `startup` | 可选。新算时给初场速度叠加扰动。启用时提供三个速度分量的 `amplitudes` 和 `length_scales.x`、`length_scales.z` 两个长度尺度。`seed` 缺省为 `20261113`。续算规则见下文。 |

回收入口不能与 `kw`、`sst`、`sst-legacy` 一起使用。`mooncfd.run` 在入口块内采样；`mooncfd.launcher` 的 `--sample-block` 缺省为入口块，也可以指定其他采样块。跨块采样还要通过采样块等温壁、切向网格和展向布局等检查。其余控制器参数见 [inflow.py](mooncfd/inflow.py)。

### 壁面分段示例

[凹腔网格生成器](example/make_mesh.py)把 `cavity` 的 `y-low` 面沿 x 划分为 `wall`、`jet`、`wall`。`jet` 是网格标签，配置把它映射为 `supersonic_inlet`，外态为 `[0.7, 0, 0.8, 0, 1]`。同一生成器把 `upstream` 的 `y-low` 面以平板前缘为界，分为前缘之前的 `preplate_symmetry` 和之后的 `wall`。这个算例没有 `inflow` 段。

### 层流入口加壁面射流强制转捩

这种算例不需要 `inflow` 段，直接用边界条件搭出来：

- 把入口放在平板前缘上游，用 `characteristic_farfield`（随包凹腔示例的做法）或 `supersonic_inlet` 给均匀来流；前缘之前的壁面用 `symmetry`，让层流边界层从前缘自然发展。
- 在需要转捩的站位，把壁面沿展向切成 壁|射流|壁|射流|壁… 若干段，再按射流是否随时间变化选择边界。
- **定常射流**用 `supersonic_inlet`（随包示例的做法）或 `characteristic_farfield`。后者的参考态写 `[ρ, 0, v, 0, T]`，v 是射流速度。在平直的 `y-low` 面沿 +y 向域内吹气时，v ≥ c 取参考态，五个量全给定；0 ≤ v < c 按特征关系计算。按供气总温 T₀、总压 p₀ 给状态时，用等熵关系换算：T = T₀/(1 + (γ−1)/2·M²)，p = p₀/(1 + (γ−1)/2·M²)^(γ/(γ−1))，M = v/c。
- **非定常射流**（例如周期性吹气）的外态随时间变化，而 `supersonic_inlet` 和 `characteristic_farfield` 的 `state` 都是固定值，因此要用 `custom` 边界，在 Python 中注册一个按时刻给外态的提供者。命令行入口不会加载用户代码，需要从自己的脚本启动：注册后调用 `mooncfd.run.main()`（多设备调用 `mooncfd.launcher.main()`），命令行选项照旧写在脚本后面。提供者每次准备边界时按当前绝对时刻求值，同一时刻必须返回同一个外态。`custom` 面目前不能与湍流模型一起使用。
- 对激波入射边界层、壁面射流这类强干扰算例，建议开启 `schemes.characteristic: true`；独立多块缺省为 `false`。

```python
# run.py —— python run.py --config cavity.json --mesh mesh --uniform 1 1 0 0 1 ...
import numpy as np
from mooncfd import bc
from mooncfd.run import main


@bc.register_provider('pulsed_jet')
def _pulsed(args, physics):
    base = np.asarray(args['state'], dtype=float)
    amp, freq = float(args['amplitude']), float(args['frequency'])

    def state(x, y, z, t):  # t 是绝对时刻；返回 (5, n) 的 [ρ, u, v, w, T]
        s = base.copy()
        s[2] = base[2] + amp * np.sin(2 * np.pi * freq * t)
        return np.broadcast_to(s[:, None], (5, x.shape[0]))

    return state


raise SystemExit(main())
```

再把配置里的射流标签映射到这个提供者：

```json
"jet": {"type": "custom", "parameters": {"provider": "pulsed_jet", "args": {"state": [0.7, 0.0, 0.8, 0.0, 1.0], "amplitude": 0.6, "frequency": 1000.0}}}
```

## 多块网格怎么给

### 原生 mesh.json

两个示例生成器（[example/make_mesh.py](example/make_mesh.py)、[example/make_recycling_mesh.py](example/make_recycling_mesh.py)）生成的网格由 `mesh.json` 和每块一个坐标 NPZ 组成。注意，运行配置和网格清单各有自己的 `format` 字段。

- 网格清单的 `format` 使用 `mooncfd-independent-supplied-curved-nodal-blocks-v1`，示例中的直块也用这一格式。两个求解入口都会拒绝标为 `mooncfd-independent-affine-nodal-blocks-v1` 的原生多块网格。
- `blocks` 中每块写 `name`、`shape_zyx`（核心节点数 `[nz, ny, nx]`）、`halo`、`spacing_xyz`（x、y、z 逻辑间距）、`coordinates`（相对清单的 NPZ 路径）和 `sha256`（该文件的 SHA-256 十六进制摘要）。各块的 halo 层数 h 和逻辑间距必须一致。多设备要求 h ≥ 4，示例使用 h = 4。坐标文件中的 `coordinates` 数组按 x、y、z 分量排列，形状为 `(3, nz+2h, ny+2h, nx+2h)`。
- 接口坐标默认按容差逐点匹配。如果接口两侧相差固定平移向量，在运行配置中把 `cgns.coordinate_check` 设为 `"periodic"`。原生网格也使用这个选项。两个示例每块的 `z-high` 都接自己的 `z-low`，这条周期连接要在 `connections` 里显式写出，两端不再贴物理边界标签。
- `connections` 的每一项写 `left`、`right`、`tangential_permutation` 和 `tangential_signs`。两侧均写 `block`、`face`、`start`、`stop`。求解时逻辑轴必须对齐，不支持交换坐标轴，两侧对应的切向节点数也要相等。示例中轴序相同且同向，后两个字段分别为 `[0, 1]` 和 `[1, 1]`。
- `boundaries` 的每一项写 `block`、`face`、`start`、`stop` 和 `label`。`label` 对应配置中 `boundary_mapping` 的键。
- 面上的 `start`、`stop` 给出两个切向的半开区间，从 0 编号，包含起点、不含终点。x 面按 z、y 排列，y 面按 z、x 排列，z 面按 y、x 排列。整面从 `[0, 0]` 到两个切向的节点数。
- 连接与物理边界要共同覆盖块外壳。装配时会为 halo 节点寻找相邻块或物理边界上的数据来源。

### CGNS/HDF5

CGNS 文件使用单个 Base，`CellDimension` 和 `PhysicalDimension` 均为 3。每个结构化 Zone 都要有 `GridCoordinates_t`、`ZoneGridConnectivity_t` 和 `ZoneBC_t` 节点。

- 坐标数组为 `CoordinateX`、`CoordinateY`、`CoordinateZ`。程序只读取 `GridConnectivity1to1_t` 连接，需要提供 `PointRange` 和 `PointRangeDonor`。`Transform` 省略时取 `[1, 2, 3]`，程序会检查方向和端点。求解时同样要求块的逻辑轴对齐。
- 每个物理边界用 `PointRange` 指定面区域，显式给出 `GridLocation` 为 `Vertex`，`FamilyName` 对应 `boundary_mapping` 的键。求解器按映射指定边界条件。网格中的 `BCWall` 类别用于识别壁面拐角，`FamilySpecified` 需要相应 Family 下的 `FamilyBC_t`。
- `cgns.halo` 缺省为 4，`cgns.coordinate_policy` 缺省为 `"auto"`。如果任一 Zone 提供非零坐标 Rind，自动策略会选 `rind`，所有 Zone 各侧的 Rind 层数都要覆盖请求的 halo。
- 没有非零 Rind 时，自动策略按全部 Zone 统一选择：全部为仿射网格时用 `affine` 线性延拓，否则用 `polynomial3` 三次外推，每方向至少需要 8 个拟合节点。接口延拓使用相邻块数据。
- `cgns.coordinate_check` 缺省为 `"strict"`。固定平移的周期接口使用 `"periodic"`。

## 单块网格

只有一个块的网格也按独立多块的格式给：`mesh.json` 的 `blocks` 里只有一块，配置的写法和多块相同。单设备用 `mooncfd.run`，也可以用 `mooncfd.launcher --devices 1`。湍流模型、回收入口、界面通量和自定义边界都可以用。

- **周期方向**：两端的节点面是同一组物理点，坐标相差一个常数（周期长度）。周期方向有 n 个间隔的网格要给 n + 1 层节点，连接写成本块的 `z-high` 接 `z-low`（其他方向同理），这两个面不再贴物理边界标签，配置里设 `"cgns": {"coordinate_check": "periodic"}`。周期方向只给 n 层、两端不重叠的坐标在这里不能用，要补上重叠的那一层。
- **非周期方向**：每个面都要被物理边界标签盖满，`connections` 可以为空。
- **配置和缺省值**：`schemes`、`boundary_mapping`、`physics` 必须写；`schemes.characteristic` 缺省为 `false`；稳态 CFL 缺省 0.5。激波入射边界层、壁面射流这类强干扰算例，把 `schemes.characteristic` 设为 `true`。
- **设备数**：每张卡至少分到一个块，所以单块最多用一张卡。要用多卡先分块：沿展向切开时，相邻块逐一连接，首尾两块再连起来保持周期；回收入口要留在一个块的完整 `x-low` 面上。`--perturb` 的随机种子按块名取，改变分块会改变初场扰动。

## 串行 CLI 选项

`mooncfd.run` 的运行控制选项优先于 JSON 中对应的下划线键。例如，`--max-steps` 会覆盖 `max_steps`。下表的缺省值指命令行和对应配置项都没有指定时的取值。

| 参数 | 用法、默认值及边界行为 |
|---|---|
| `--config FILE` | 运行配置。缺少配置会在建求解器时抛出 `ValueError`。 |
| `--mesh PATH` | 指定上表对应的网格。未提供时无法装配，续算也不会从档案自动重建。 |
| `--output DIR` | 必填。运行时创建目录及其父目录，目标已存在时 argparse 以 2 退出。 |
| `--uniform RHO U V W T` | 五个无量纲原始量，按块填充。 |
| `--perturb A` | 缺省 0。仅均匀场使用，非零时对五个分量加入 A 倍标准正态扰动。每块随机种子为块名 UTF-8 字节按小端整数取模 2³²。 |
| `--initial FILE` | 按网格的块名读取初场。NPZ 的键集合须与块名集合相同。每块数组依次为 ρ、u、v、w、T，形状 `(5,nz,ny,nx)`，不含 halo。 |
| `--flow PATH` | 文件读便携 flow，目录读 checkpoint。用存档时间和步号。 |
| `--resume PATH` | `--flow` 的别名，文件和目录均可。两个拼写共用一个解析项，给一次即可。 |
| `--group-initial NAME=NPZ` | 新算时随 `--uniform` 或 `--initial` 读取模型组守恒量。可重复，同名取最后一次，最终组名集合必须恰好匹配已选模型的组。续算时忽略。 |
| `--end-time T` | 瞬态绝对终时。配置也未指定时为 `1e100`。设为初始时刻可零步转存。 |
| `--checkpoint-every N` | 每 N 个累计步存 checkpoint，且补终档。省略且配置未给，或显式为 0 时，都不写 checkpoint。 |
| `--max-steps N` | 本次最多推进 N 步，从恢复点重新计数。缺省或 0 不限。 |
| `--wall-hours H` | 运行循环的墙钟小时数，可为小数。从创建输出目录后开始计时，在步间检查。缺省或 0 不限。 |
| `--diagnostic-every N` | 每 N 个累计步输出进度，缺省 100。0 只关闭周期诊断，仍记录初始和停止事件。 |
| `--save-every N` | 每 N 个累计步存 flow。缺省或 0 关闭周期保存，正常停止仍写终场。 |
| `--keep-saves N` | 仅保留最近 N 份 flow。缺省或 0 全保留。checkpoint 不参与轮换。 |
| `--turbulence NAME` | 缺省 `none`。独立多块可另选 `kw`、`sst`、`sst-legacy`、`sgs-fixed`、`sgs-dynamic`、`sgs-dynamic-mixed`、`wmles`。启用模型需开启分子黏性。 |
| `--k-init K` | 模型每质量单位的 k 初值。未给时，若配置指定则取 `groups[0].parameters.inlet_k`。 |
| `--omega-init W` | k–ω 类模型的 ω 初值。未给时，若配置指定则取 `groups[0].parameters.inlet_omega`。 |
| `--mode MODE` | `transient`（缺省）或 `steady`。时间方法由配置的 `time_method` 决定。 |
| `--cfl C` | 稳态初始 CFL。未给命令行和顶层 `cfl` 时取 `method_parameters.cfl`，方法缺省 0.5。 |
| `--steady-max-steps N` | 稳态方法内部累计迭代上限，缺省 10000。恢复方法历史时包括此前迭代。 |
| `--steady-rtol R` | 稳态相对残差容差，缺省 `1e-4`。 |
| `--steady-atol A` | 稳态绝对残差容差，双精度缺省 `1e-10`。 |
| `--device I` | JAX 可见设备列表中从 0 起的序号，缺省 0。负数抛 `ValueError`，越界抛 `IndexError`。 |
| `--precision fp64` 或 `--precision fp32` | 显式选项优先。命令行新进程未指定时按 `JAX_ENABLE_X64` 选择，设为 0 选单精度，环境变量未设时默认双精度。 |

### 初始场、模型和报错

`--uniform`、`--initial`、`--flow`（别名 `--resume`）三类初始场必须恰选一个。没有初始场、同时给了多个来源、缺少必填输出，以及参数类型或选项枚举错误，都会由 argparse 以 2 退出。装配、文件读取和求解异常会向外抛出，命令行进程以非零码退出。`--perturb` 随逐块初值或续算传入时不起作用。

湍流模型由 `--turbulence` 选择，`groups[0].parameters` 提供模型参数；只在 JSON 里写 `groups` 并不会启用模型。新算时有两种初始化方式：

- **标量初始化**：`kw`、`sst`、`sst-legacy` 需要 k 和 ω，`sgs-fixed`、`sgs-dynamic`、`sgs-dynamic-mixed`、`wmles` 需要 k。求解器会把标量乘以当地密度。标量先取 `--k-init`、`--omega-init`，未给时取 `groups[0].parameters` 中对应的 `inlet_k`、`inlet_omega`。缺少所需标量会报错。
- **逐块守恒量初始化**：在 `--group-initial` 后给 `组名=NPZ路径`。`kw`、`sst`、`sst-legacy` 使用组名 `kw`，每块 `(2, nz, ny, nx)`，依次为 ρk、ρω。SGS 和 WMLES 使用 `sgs`，每块 `(1, nz, ny, nx)`，值为 ρk_sgs。数组用块名作键，不含 halo。新算时组名必须与所选模型一致，并提供所有块的组场。

对 `kw`、`sst`、`sst-legacy`，模型入口的 `inlet_k`、`inlet_omega` 以配置中显式给出的值为准，未给时可由命令行标量带入。对 SGS 和 WMLES，`--k-init` 或配置中的 `inlet_k` 可供标量初始化使用，但这条配置路径不会把它写入模型的入口参数。

SST 需要域内有 `wall`。WMLES 至少需要一个等温壁，所有 `wall` 的温度都必须为正，法向网格还要能提供交换节点。允许的配置参数见 [config.py](mooncfd/config.py) 中的 `turbulence_setup`。WMLES 壁模参数加 `wmles_` 前缀，`wmles_raise_on_failure` 不在允许列表中。

### 推进和停止

- 瞬态默认使用 `SSPRK3`，也可以在 JSON 中选择 `BDF2_DPLUR`。瞬态会把最后一步截到终时。BDF2 相邻步长比必须小于 `1+√2`。
- 稳态既要选择 `steady` 模式，也要把 `time_method` 设为 `DP_LUR`、`LU_SGS`、`LU-SGS`、`STEADY_DPLUR`、`STEADY_LUSGS` 之一。这些名称对应同一个稳态方法。稳态推进不支持 `SSPRK3`、`STEADY_RK3`、SGS 或 WMLES。
- 稳态的 `method_parameters` 可以写 `cfl`、`max_steps`、`rtol`、`atol`。顶层对应的 `cfl`、`steady_max_steps`、`steady_rtol`、`steady_atol` 及其命令行选项可以覆盖它们。瞬态 BDF2 伪时间 CFL 使用 `method_parameters.pseudo_cfl`。
- FP32 隐式方法会把 `rtol`、`atol` 至少设为 `1e-6`，把 `fd_epsilon` 至少设为 `1e-4`。低于下限的数值会被抬高，同一参数名在进程内首次调整时发出 `RuntimeWarning`。
- 串行运行在步间依次检查稳态结束、瞬态终时、输出目录下的 `STOP` 文件、本次步数、墙钟上限。需要提前停机时，在运行目录中新建空文件 `STOP`。正常退出的具体原因看 `summary.json` 顶层的 `stop_reason`：`iteration_limit` 表示用尽迭代数，只有 `converged` 才表示收敛。
- 纯 Python 接口有自己的默认值。`Configuration` 的 `dt` 和 `end_time` 分别是 `1e-4` 和 `1`。直接调用 `run.run_to_directory` 时，`diagnostic_every/save_every/keep_saves` 缺省为 `100/1000/2`，CLI 则按上表解析。

### 稳态：固定 CFL 还是自适应 CFL

稳态方法默认使用固定 CFL，全程等于起始值 `cfl`。在 `method_parameters` 里设 `cfl_adapt: true` 可以改为自适应：每满 `cfl_window` 步判断一次，窗口末步的残差低于基准（上一窗口的末值，首个窗口取首个接受步的残差），而且窗口内没有回溯，就把 CFL 乘以 `cfl_up`（不超过 `cfl_max`）；否则乘以 `cfl_down`，最低降到起始 `cfl` 的 0.1 倍。

| 键 | 缺省 | 含义 |
|---|---|---|
| `cfl` | 0.5 | 起始 CFL；固定模式下全程不变 |
| `cfl_adapt` | `false` | 是否开自适应 |
| `cfl_up`、`cfl_down` | 1.25、0.5 | 每次判断升、降的乘数 |
| `cfl_max` | 50 | CFL 上限 |
| `cfl_window` | 20 | 每多少步判断一次 |
| `cfl_residual_floor` | 不设 | 仅因残差未降而下调时，当前值已低于它就维持，否则不降到它以下；窗口内发生过回溯时不使用 |

实际使用时可以这样选：

- **要复现、做参数对照，选固定 CFL。** 它慢一些，但每一步只取决于初值和参数，残差走势平稳，结果也便于逐项比较。自适应已经停滞时，也可以换回固定 CFL。
- **残差稳定下降时，自适应 CFL 通常更快。** 但它只按窗口末的残差和有没有回溯来升降：残差进入起伏阶段后，CFL 可能被反复砍半，收敛随之停滞。这个判断也对舍入级差异敏感；同一算例换一种实现或归约顺序，升降决定和逐步结果就可能不同。
- 如果残差长时间停在平台上，可以换固定 CFL 收尾。`cfl_residual_floor` 就是为这种情况留的，缺省不设。

### 稳态 RANS：先用 k-ω，再换 SST

SST 从均匀初值冷启动时收敛很差，CFL 也提不高。稳态 RANS 建议分两步：先用标准 k-ω（`--turbulence kw`）从均匀初值算一段时间，再用它的 flow 续算并换成 `--turbulence sst`。第二步能用的 CFL 取决于第一步算到了什么程度：换得越早，能用的 CFL 越低。

两个模型共用同一组变量 ρk、ρω，续算时 k 和 ω 直接沿用。两步可以共用同一份稳态配置，其中的模型参数只写两个模型都接受的（`alpha`、`sigma` 这类 k-ω 专用参数会被 SST 拒绝）。入口的 k、ω（`--k-init`、`--omega-init`，或配置里的 `inlet_k`、`inlet_omega`）保持一致；第二步命令行和配置都没给时，入口的 k、ω 按 0 带入。换模型用 flow 文件续算，不用 checkpoint 目录。

```bash
# 第一步：标准 k-ω 冷启动，每 200 个迭代存一次 flow
python -B -X utf8 -m mooncfd.run --config case_steady.json --mesh mesh --uniform 1 1 0 0 1 \
  --turbulence kw --k-init 1e-4 --omega-init 1 --mode steady --save-every 200 --output run_kw
# 第二步：从 k-ω 第 200 个迭代的 flow 续算，换成 SST
python -B -X utf8 -m mooncfd.run --config case_steady.json --mesh mesh \
  --flow run_kw/flow_000000200.npz --turbulence sst --k-init 1e-4 --omega-init 1 \
  --mode steady --output run_sst
```

## 多设备运行（多卡）

`mooncfd.launcher` 能在一个进程中使用 N 个设备，每个设备至少分到一个块。生成示例网格后，在有两张可见 GPU 的环境中运行：

```bash
python -B -X utf8 -m mooncfd.launcher --devices 2 \
  --config example/cavity.json --mesh example/mesh --uniform 1 1 0 0 1 \
  --precision fp64 --end-time 7 --save-every 2000 --output run_two_gpus
```

- `--config`、`--mesh`、`--output` 和 `--devices N` 必填。配置必须是独立多块，N 为正整数且不超过块数，初始场仍然三选一。`--device` 只用于 `mooncfd.run`。
- `--backend` 缺省为 `gpu`，也接受 `cpu`。在 CPU 上做双设备小检查时，启动前设置 `JAX_PLATFORMS=cpu`、`JAX_NUM_CPU_DEVICES=2`，并在命令中添加 `--backend cpu`。
- `--device-indices` 按逻辑 rank 顺序给出 N 个互不相同的非负可见设备下标，缺省取前 N 个。设备必须在所选后端可见。
- `--assignment` 可选 `weighted`（缺省）或 `round_robin`。也可以用 `--block-mapping FILE` 提供从全部块名到逻辑 rank 的 JSON 对象。两项互斥，rank 从 0 到 N−1，每个 rank 都要分到块。
- `--sample-block` 指定回收入口的采样块，缺省为入口块。回收入口示例的两块各分一张卡时，命令见[示例说明](example/README.md#回收入口平板)。

### 多卡初始化报错时

在部分多卡机器上，多块网格会在初始化时报 `interior node is not physical`，尚未推进一步。原因在卡间的直接复制：这类机器上检测到点对点复制一个方向正常、反方向出错。遇到这个报错，按下面的顺序处理：

1. **让跨卡数据经主机内存中转。** 把命令中的 `mooncfd.launcher` 换成 `mooncfd.host_relay`，其余参数不变。块间交换的跨卡数据会先取回主机内存，再放到目标卡；结束时在标准错误中打印中转的包数。在出这个错的机器上，这样做之后运行正常。每批跨卡交换包都显式经主机中转并等待复制完成，交换速度可能下降。这个入口只处理块间交换的跨卡复制，不影响其他跨卡通信。

   ```bash
   python -B -X utf8 -m mooncfd.host_relay --devices 2 \
     --config example/cavity.json --mesh example/mesh --uniform 1 1 0 0 1 --precision fp64 --end-time 7 --output run_two_gpus_relay
   ```

2. **换普通显存池。** 只需多设一个环境变量，可以一并试一下；大网格上要留意显存碎片。

   ```bash
   XLA_PYTHON_CLIENT_ALLOCATOR=bfc python -B -X utf8 -m mooncfd.launcher --devices 2 \
     --config example/cavity.json --mesh example/mesh --uniform 1 1 0 0 1 --precision fp64 --end-time 7 --output run_two_gpus_bfc
   ```

3. 改用 `--devices 1` 单卡运行。

## 选择续算档案

[示例说明](example/README.md#四块凹腔)里凹腔算到 t = 3 的命令每 2000 步存一次 checkpoint。从它算到 t = 3 时的 checkpoint 续算到 t = 7：

```bash
python -B -X utf8 -m mooncfd.run --config example/cavity.json --mesh example/mesh \
  --flow run_single/checkpoint_000006000 --end-time 7 --precision fp64 --save-every 2000 --output run_resume
```

把 `--flow` 换成 `run_single/flow_000006000.npz` 就从同一步的 flow 续算。两种档案能恢复的内容见下表。从 `latest_flow.json` 或 `latest_checkpoint.json` 的 `path` 读取相对原输出目录的路径，再把实际文件或目录传给 `--flow` 或 `--resume`。两个入口都会按本次配置和网格重新装配。网格、块名、模型和边界配置要保持匹配，并指定新的输出目录。继续瞬态推进时，绝对终时要晚于存档时间；独立多块读取瞬态 flow 时，会拒绝时间超过终时的场。

- **flow** 可用于兼容的独立多块算例在两个入口之间续算，也可以改变设备分配。`q_i_j` 中的 `i` 是组序号，`j` 是块序号，均从 0 开始。`mooncfd.run` 按求解器的块顺序列出，`mooncfd.launcher`（含 `--devices 1`）按逻辑 rank 依次列出各自的块。通过 `__metadata__` 中的 `members` 查找每个键对应的 `[组名, 块名]`。
- **checkpoint** 用原入口和原精度恢复，并保留整个目录。`mooncfd.run` 写的目录内有 `manifest.json` 和 `arrays.npz`。`mooncfd.launcher` 写的目录内有顶层 `manifest.json` 和以逻辑 rank 编号的子目录（`rank0/`、`rank1/` 等），每个子目录各有 `manifest.json`、`arrays.npz`。恢复时要保持原设备数、块顺序和块到逻辑 rank 的映射。

| 恢复内容 | `flow_*.npz` 便携场 | `checkpoint_*/` 完整目录 |
|---|---|---|
| 主变量、模型组、时间、步号 | 载入守恒量、时间和步号，按当前边界和共享节点重新准备。支持按目标精度载入。 | 同精度恢复主场、模型组、时间和步号。 |
| 方法状态 | 重新建立稳态历史。BDF2 从 BDF1 启动。 | 同方法恢复稳态迭代信息、残差尺度和 CFL 窗口，或恢复 BDF2 历史和前一步实际步长。无 BDF2 历史时按启动标记处理。 |
| 回收入口 | 重新建立统计，只有零步场且配置了 startup 时施加启动扰动。 | 需要对应的回收配置和完整 `inflow.json`、`inflow.npz`。恢复场、计数和随机状态，不重复施加启动扰动。 |
| 改变时间方法 | 按目标配置重新建立方法历史。 | 瞬态可在 `SSPRK3` 与 `BDF2_DPLUR` 之间切换，舍弃原方法历史。用 `mooncfd.run` 恢复时会为此发出警告。 |

### 输出目录与失败恢复

`status.json` 保存最近一次诊断，`events.jsonl` 逐行记录事件。`latest_flow.json` 和启用 checkpoint 后的 `latest_checkpoint.json` 指向最近写出的档案。文件名中的累计步号按 `:09d` 格式化，即十进制至少 9 位、左侧补零。周期保存与终档同一步时，每类档案只写一次。正常退出会生成 `summary.json`，其中 `steps_this_run` 是本次接受的步数，`status.step` 是累计步号。

如果运行循环捕获异常，程序会尝试把 `last_completed_status`、`error_type` 和 `error` 写入 `failure.json`，然后重新抛出异常。装配或初始化失败时，运行目录可能尚未创建。排查时先看错误输出和最近一份完整存档，再重新启动进程并选择新的输出路径。注意，最近完成的步可能还没到存档周期。

## 示例

随包两个示例，命令都在发布包根目录执行，每次运行的 `--output` 都要是一个尚不存在的路径。只用 CPU 时，先设置 `JAX_PLATFORMS=cpu`。

| 示例 | 演示什么 | 生成网格 | 配置 |
|---|---|---|---|
| 四块凹腔 | 三块共边、前缘前对称段、壁面分段与射流、单设备、续算、双设备 | `python -B example/make_mesh.py` | [example/cavity.json](example/cavity.json) |
| 回收入口平板 | Ma 6 冷壁平板，把下游取样的剖面送回入口 | `python -B example/make_recycling_mesh.py` | [example/recycling.json](example/recycling.json) |

两个示例各用一个设备算到来流走完整个计算域：

```bash
python -B example/make_mesh.py
python -B -X utf8 -m mooncfd.run --config example/cavity.json --mesh example/mesh \
  --uniform 1 1 0 0 1 --precision fp64 --end-time 7 --save-every 2000 --output run_single

python -B example/make_recycling_mesh.py
python -B -X utf8 -m mooncfd.run --config example/recycling.json --mesh example/mesh/recycling \
  --initial example/mesh/recycling/initial.npz --precision fp64 --end-time 4 \
  --checkpoint-every 8000 --save-every 4000 --output run_recycling
```

续算、双设备、加密到千万节点和各示例的边界布置见[示例说明](example/README.md)。

## 速度参考

在一张 RTX 5070 Ti（16 GB）、jax 0.12.2 上，用 `mooncfd.run` 单卡、`SSPRK3` 推进两个示例加密到千万节点的网格（生成方法见[示例说明](example/README.md#加密到千万节点)），格式都是 `WENO5` + `CD8`、特征重构、`SW` 通量，走 Pallas Mosaic GPU 的核。每步耗时取预热后连续 100 步的平均值，不含编译、诊断和存档；显存是 JAX 分配器统计的在用峰值。

| 算例 | 精度 | 每步耗时 | 在用显存峰值 |
|---|---|---|---|
| 四块凹腔的加密网格 | 单精度 | 约 96 ms | 约 3.8 GiB |
| 四块凹腔的加密网格 | 双精度 | 约 480 ms | 约 7.3 GiB |
| 回收入口平板的加密网格，每 5 步更新入口 | 单精度 | 约 78 ms | 约 3.4 GiB |
| 回收入口平板的加密网格，每 5 步更新入口 | 双精度 | 约 420 ms | 约 6.5 GiB |

回收入口那两行的每步耗时里包含入口更新。计算能力低于 8.6 的 GPU 和 CPU 走 JAX 数组实现，速度明显低于上表。这只是一台机器上的参考值，实际速度会随显卡、网格和格式变化。

## 许可证

© 2026 cfd-moon，采用 [MIT 许可证](LICENSE)。
