"""物理参数、格式选择、配置读取与网格装配。"""

import json
import math
import warnings
from dataclasses import InitVar, dataclass, field
from hashlib import sha256
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np

from . import grid as mesh_grid
from .grid import Grid as Grid


# 动态数据均为 PyTree 叶子。KernelSpec 只描述 A1 结构。
class KernelSpec(NamedTuple):
    inviscid: str = 'WENO5'
    flux: str = 'SW'
    characteristic: bool = True
    viscous: str = 'CD8'
    method: str = 'SSPRK3'


class GasConstants(NamedTuple):
    gamma: Any
    mach: Any
    cv: Any
    denominator: Any
    mu0: Any
    sutherland: Any
    heat: Any
    epsilon: Any


class FlowState(NamedTuple):
    q: Any
    groups: tuple = ()


# 运行配置：网格尺寸、物理常数、格式选择。
@dataclass
class Physics:
    gamma: float = 1.4
    mach: float = 1.0
    reynolds: float = 1.0e4
    prandtl: float = 0.72
    reference_temperature: float = 300.0

    def __post_init__(self):
        for name in ("gamma", "mach", "reynolds", "prandtl", "reference_temperature"):
            setattr(self, name, float(getattr(self, name)))
        if not self.gamma > 1.0:
            raise ValueError("gamma must be > 1")
        # round58b:Mach 必须为正——条带内核的谱半径 sentinel 以负值编码
        # 非法节点,负 Mach 会让合法负谱项撞 sentinel 静默改诊断(可复现);
        # 物理上来流 Mach 亦恒正,fail fast
        if not self.mach > 0.0:
            raise ValueError("mach must be > 0")

    @property
    def cv(self):
        return 1.0 / (self.gamma * (self.gamma - 1.0) * self.mach * self.mach)

    @property
    def cp(self):
        return 1.0 / ((self.gamma - 1.0) * self.mach * self.mach)

    @property
    def pressure_denominator(self):
        return self.gamma * self.mach * self.mach

    @property
    def sutherland_temperature(self):
        return 110.4 / self.reference_temperature

    @property
    def viscosity_coefficient(self):
        return (1.0 + self.sutherland_temperature) / self.reynolds

    @property
    def heat_coefficient(self):
        """Fourier 热流 -mu*(cp/Pr)*grad(T) 的扩散系数。"""
        return self.cp / self.prandtl


# 格式能力表
# name: (kind, required_halo, minimum_size, characteristic, legacy_id)
# legacy_id 是原 C 工程的格式编号（写进 checkpoint 身份串，勿改）。
# characteristic：迎风格式都支持特征重构（分裂路径的特征核按格式生成，完整通量族同理）；
# 两点参考态变体 _FSP_MIDPOINT 除外。

SCHEMES = {
    "WENO3": ("inviscid", 2, 3, True, 311),
    "UP7": ("inviscid", 4, 9, True, 301),
    "WENO5": (
        "inviscid",
        4,
        9,
        True,
        302,
    ),  # 端部闭合带要 4 层(与 schemes.RECONSTRUCTIONS 的半径一致)
    "WENO7": ("inviscid", 4, 9, True, 303),
    "WENO7_SYMBO": ("inviscid", 4, 9, True, 304),
    "NND2": ("inviscid", 2, 9, True, 306),
    "OMP6_HR": ("inviscid", 4, 9, True, 307),
    "OMP6_LD": ("inviscid", 4, 9, True, 308),
    "OMP6_CD8": ("inviscid", 4, 9, True, 309),
    "SCHEME_HYBRIDAUTO": ("inviscid", 4, 9, True, 310),
    "CD2": ("viscous", 1, 3, False, 201),
    "CD4": ("viscous", 2, 5, False, 202),
    "CD6": ("viscous", 3, 9, False, 203),
    "CD8": ("viscous", 4, 9, False, 204),
}


# FSP（来流参考态完整通量）族：WENO7_FSP 是 320，其余 <BASE>_FSP 的身份号写死
# （写进 checkpoint 身份串，不随格式增删顺延；338 已空出，不再分配）。
_FSP_BASES = (
    ("WENO5", 330),
    ("UP7", 332),
    ("NND2", 333),
    ("OMP6_HR", 334),
    ("OMP6_LD", 335),
    ("OMP6_CD8", 336),
    ("WENO7_SYMBO", 337),
    ("SCHEME_HYBRIDAUTO", 339),
)


SCHEMES["WENO7_FSP"] = ("inviscid", 4, 9, True, 320)


for _base, _id in _FSP_BASES:
    SCHEMES[_base + "_FSP"] = ("inviscid", 4, 9, SCHEMES[_base][3], _id)


# round68 两点参考态变体：Q*=(Q_L+Q_R)/2（为保阶而定——WENO5 两点
# L1 4.98/5.29 阶与八点同级，Sod/静壁/自由流/望远镜守恒全过）。与八点
# 同名并存为可选格式，身份号从 340 顺延。
_FSP_MIDPOINT_BASES = ("WENO5", "NND2")


for _i, _base in enumerate(_FSP_MIDPOINT_BASES):
    # 两点参考态内核没有特征投影,标志保持 False(选了 characteristic=True 在构造格式选择时就报错)
    SCHEMES[_base + "_FSP_MIDPOINT"] = ("inviscid", 4, 9, False, 340 + _i)


# WENO3 的完整通量版：低阶对照格式，八点参考态；身份号 350（避开 330–341）。
SCHEMES["WENO3_FSP"] = ("inviscid", 4, 9, True, 350)


def scheme_info(name, kind):
    try:
        info = SCHEMES[name]
    except KeyError:
        raise ValueError(f"Unknown or not registered {kind} scheme: {name}") from None
    if info[0] != kind:
        raise ValueError(f"{name} is not a {kind} scheme")
    return info


def is_fsp(name):
    """FSP 格式走 REFERENCE_LF 完整通量路径（flux.py 用）。"""
    return (
        name == "WENO7_FSP"
        or (name.endswith("_FSP") and name[:-4] in SCHEMES)
        or (name.endswith("_FSP_MIDPOINT") and name[:-13] in SCHEMES)
    )


@dataclass
class SchemeSelection:
    inviscid: str = "WENO7_SYMBO"
    viscous: str = "CD8"
    characteristic: bool = True
    parameters: tuple = ()  # (name, value) 二元组，供 hybrid 等格式使用
    viscous_end_order: int = (
        1  # 黏性导数在物理端节点上的单侧导数阶数：1 = 一阶（原闭合 f(1)-f(0)），2 = 二阶。
    )
    # 只作用于主方程的黏性导数和同一组端部标志下的几何度量；湍流标量（k、k-ω）的扩散仍用一阶端节点
    # 分裂通量 WENO 光滑度指示子的尺度："none"（原行为）或 "face_area"（指示子按 F/S_f 算，S_f = (|A_L|+|A_R|)/2）。
    # 适用范围：作用于分裂通量（SW / LF）的 WENO 光滑度指示子，包括实际使用 WENO 的闭合带；OMP6 本体及
    # Hybrid style 1 的 level 1 沿用绝对限幅阈值 1e-10——统一缩放通量时，OMP6 的限幅触发可能改变。
    # REFERENCE_LF、*_FSP 与界面通量路径不受影响（开关开、关逐位相同）。
    weno_indicator_scale: str = "none"
    # （每个面用两侧节点面积模的平均 S_f 做尺度：指示子按 F/S_f 算再加原有的 ε，候选多项式仍用原通量）。
    # 只作用于 SW / LF 分裂路径上带非线性权重的重构（分量、特征值重构、物理端闭合带、Hybrid 选中的 WENO 分支、SYMBO）；
    # REFERENCE_LF / *_FSP（送进重构前已按面面积归一）和界面通量路径不受影响。
    # FSP 完整通量路径（REFERENCE_LF、*_FSP、*_FSP_MIDPOINT）在 slip / symmetry 面上外面的闭合方式：
    # "legacy"（原行为）= 质量与总能量通量置零、动量保留重构值；"pressure" = 动量改成 p_b·A_out
    # （p_b 是本 RK 阶段壁节点的压力，A_out 是外面的带方向面积向量），质量与总能量仍置零。
    # legacy 在有切向基流的滑移节点上保留了切向动量输运、却没有配对的质量和能量通量，近壁会出现非物理的增长模。
    # 只作用于 slip / symmetry 面；无滑移壁和其它通量路径（分裂、界面通量）不受影响。
    fsp_slip_flux: str = "legacy"

    def __post_init__(self):
        inviscid = scheme_info(self.inviscid, "inviscid")
        scheme_info(self.viscous, "viscous")
        if self.characteristic and not inviscid[3]:
            raise ValueError(f"{self.inviscid} supports component reconstruction only")
        self.viscous_end_order = int(self.viscous_end_order)
        if self.viscous_end_order not in (1, 2):
            raise ValueError("viscous_end_order must be 1 or 2")
        if self.weno_indicator_scale not in ("none", "face_area"):
            raise ValueError("weno_indicator_scale must be 'none' or 'face_area'")
        if self.fsp_slip_flux not in ("legacy", "pressure"):
            raise ValueError("fsp_slip_flux must be 'legacy' or 'pressure'")
        entries = tuple(tuple(row) for row in self.parameters)
        if any(len(row) != 2 for row in entries):
            raise ValueError("Scheme parameters require name/value pairs")
        if len({row[0] for row in entries}) != len(entries):
            raise ValueError("Duplicate scheme parameter")
        self.parameters = tuple(sorted(entries))

    @classmethod
    def from_config(cls, schemes):
        """多块算例配置的 schemes 段 → 选择对象（串行、分布式的多块入口共用，保证缺省一致）。

        characteristic 缺省 False（多块入口一贯如此；数据类自身的缺省 True 只给单块、程序化构造用）；
        其余键原样传入，包括 parameters（hybrid 的 style 等）和 viscous_end_order。"""
        return cls(**{**schemes, "characteristic": schemes.get("characteristic", False)})

    def validate_grid(self, grid, *, viscous=True):
        """启动期检查：halo 与网格尺寸满足所选格式（一次性，非逐调用）。"""
        names = (self.inviscid, self.viscous) if viscous else (self.inviscid,)
        if grid.halo < max(SCHEMES[n][1] for n in names):
            raise ValueError("halo is too small for the selected schemes")
        if min(grid.shape) < max(SCHEMES[n][2] for n in names):
            raise ValueError("Each grid direction is too small for the selected schemes")


# 组合配置
@dataclass
class Configuration:
    grid: Grid
    physics: Physics = field(default_factory=Physics)
    schemes: SchemeSelection = field(default_factory=SchemeSelection)
    dt: float = 1.0e-4
    end_time: float = 1.0
    state_check_every: int = 100


INTERFACE_FLUXES = ("HLLC+", "HLLC", "HLLC_LS", "AUSM+UP")


FLUXES = ("SW", "LF")


def resolve_flux(name, selection, *, epsilon=0.0):
    """通量名解析：FSP 格式强制 REFERENCE_LF（完整通量）；未指定时 FSP->REFERENCE_LF，否则 SW；
    基础格式 + REFERENCE_LF 也合法（求解器按通量名走完整通量路径，等价于 <BASE>_FSP）。

    界面通量路径（config.INTERFACE_FLUXES：HLLC+、HLLC、HLLC_LS、AUSM+UP）自带五阶 WENO 点值插值，
    不走分裂重构，所以要求 schemes.inviscid 就是 WENO5；characteristic=true 时这段插值在特征场里做。
    """
    complete = is_fsp(selection.inviscid)
    effective = ('REFERENCE_LF' if complete else 'SW') if name is None else name
    if effective in INTERFACE_FLUXES:
        if complete:
            raise ValueError(
                'Interface fluxes use their own WENO5 point-value interpolation, not an FSP scheme'
            )
        if selection.inviscid != 'WENO5':
            raise ValueError(
                'Interface fluxes %s: set schemes.inviscid to WENO5, not %s'
                % (effective, selection.inviscid)
            )
        if epsilon != 0.0:
            raise ValueError('Interface fluxes do not use SW epsilon')
        return effective
    if complete:
        if effective != 'REFERENCE_LF':
            raise ValueError(
                'Complete reference-state spatial provider requires explicit '
                'REFERENCE_LF, not SW/LF splitting'
            )
        if epsilon != 0.0:
            raise ValueError('REFERENCE_LF does not use SW epsilon')
        return effective
    if effective not in FLUXES and effective != 'REFERENCE_LF':
        raise ValueError('Unknown or incompatible flux splitting: ' + str(effective))
    if effective == 'LF' and epsilon != 0.0:
        raise ValueError('LF does not use SW epsilon')
    return effective


def hybrid_parameters(selection):
    """解析 HybridAuto 参数（来自 schemes.parameters 的 name/value 对）。"""
    values = dict(selection.parameters)
    allowed = {'style', 'threshold_low', 'threshold_high', 'smooth', 'sensor_derivative'}
    if set(values) - allowed:
        raise ValueError('Unknown HybridAuto parameter')
    style = values.get('style', 2)
    if type(style) is not int or style not in (1, 2):
        raise ValueError('HybridAuto style must be 1 or 2')
    low = values.get('threshold_low', 1.0 if style == 1 else 0.01)
    high = values.get('threshold_high', 3.0 if style == 1 else 0.1)
    if low >= high:
        raise ValueError('HybridAuto requires low < high')
    smooth = values.get('smooth', False)
    if smooth and style != 1:
        raise ValueError('Smoothing is only defined for gradient style')
    derivative_name = values.get('sensor_derivative', 'CD6')
    scheme_info(derivative_name, 'viscous')
    return style, float(low), float(high), bool(smooth), derivative_name


# A1 仅装配单块 Native、z 周期、等温壁与回收入口。
def load(path):
    cfg = json.loads(Path(path).read_text(encoding='utf-8'))
    schemes = cfg['schemes']
    if (
        cfg.get('state_check_every') != 1
        or cfg.get('turbulence', 'none') != 'none'
        or cfg['inflow'].get('startup')
        or cfg['inflow'].get('outer_upwash_velocity') is not None
        or schemes.get('viscous_end_order', 1) != 1
        or schemes.get('weno_indicator_scale', 'none') != 'none'
    ):
        raise NotImplementedError(
            'A1 uses the unperturbed recycling controller, no model and checks every step'
        )
    if cfg['dt'] <= 0 or cfg['epsilon'] < 0:
        raise ValueError('Positive time step and nonnegative splitting epsilon required')
    spec = KernelSpec(
        schemes['inviscid'],
        cfg['flux'],
        schemes['characteristic'],
        schemes['viscous'],
        cfg['time_method'],
    )
    if (
        cfg['format'] != 'mooncfd-independent-multiblock-run-v1'
        or spec != KernelSpec()
        or not cfg['viscous']
        or cfg['mode'] != 'transient'
        or cfg['inflow']['type'] != 'recycling'
    ):
        raise NotImplementedError(
            'A1 requires independent multiblock WENO5 SW CD8 SSPRK3 and recycling'
        )
    return cfg


def physics(cfg, dtype):
    p = cfg['physics']
    gamma, mach = p['gamma'], p['mach']
    if not gamma > 1 or not mach > 0:
        raise ValueError('gamma must be > 1 and mach > 0')
    sb = 110.4 / p['reference_temperature']
    cv = 1 / (gamma * (gamma - 1) * mach * mach)
    cp = 1 / ((gamma - 1) * mach * mach)
    return GasConstants(
        *map(
            dtype,
            (
                gamma,
                mach,
                cv,
                gamma * mach * mach,
                (1 + sb) / p['reynolds'],
                sb,
                cp / p['prandtl'],
                cfg['epsilon'],
            ),
        )
    )


def read_mesh(path):
    import numpy as np

    path = Path(path)
    if path.is_dir():
        path = path / 'mesh.json'
    mesh = json.loads(path.read_text(encoding='utf-8'))
    (block,) = mesh['blocks']
    if mesh['format'] != 'mooncfd-independent-supplied-curved-nodal-blocks-v1' or block['halo'] != 4:
        raise NotImplementedError('A1 requires supplied coordinates with four halo layers')
    coords = path.parent / block['coordinates']
    if sha256(coords.read_bytes()).hexdigest() != block['sha256']:
        raise ValueError('Coordinate artifact hash changed')
    with np.load(coords) as data:
        xyz = data['coordinates']
    return mesh, xyz


def read_initial(path, block, dtype):
    import numpy as np

    with np.load(path) as data:
        if data.files != [block['name']]:
            raise ValueError('Initial fields must match blocks')
        return np.asarray(data[block['name']], dtype=dtype)


# 时间方法主机参数。按生成树的参数名每进程提示一次。


IMPLICIT_TOLERANCE_FLOOR = 1e-6


FD_EPSILON_FLOOR = 1e-4


_noted = set()


def _raise(name, requested, floor):
    value = max(float(requested), floor)
    if value != float(requested) and name not in _noted:
        _noted.add(name)
        warnings.warn(
            'FP32: {}={:g} 低于 FP32 经验下限,已抬到 {:g}'.format(name, float(requested), value),
            RuntimeWarning,
            stacklevel=3,
        )
    return value


def _tolerance(value, name='implicit tolerance'):
    return _raise(name, value, IMPLICIT_TOLERANCE_FLOOR)


def _fd_epsilon(value):
    return _raise('fd_epsilon', value, FD_EPSILON_FLOOR)


METHOD = 'STEADY_RK3'


LUSGS_METHOD = 'STEADY_LUSGS'


ALIASES = {
    'SSPRK3': METHOD,
    METHOD: METHOD,
    'LU_SGS': LUSGS_METHOD,
    'LU-SGS': LUSGS_METHOD,
    LUSGS_METHOD: LUSGS_METHOD,
    'DP_LUR': LUSGS_METHOD,
    'STEADY_DPLUR': LUSGS_METHOD,
}


DEFAULTS = dict(
    cfl=0.5,
    max_steps=10000,
    rtol=1.0e-4,
    atol=1.0e-10,
    group_tolerances={},
    cfl_adapt=False,
    cfl_up=1.25,
    cfl_down=0.5,
    cfl_max=50.0,
    cfl_window=20,
)


def _group_tolerances(value):
    """分组收敛标准：组残差比（rtol/atol）与/或组状态一步变化率（update）。"""
    result = {}
    for name, entry in (value or {}).items():
        if not isinstance(name, str) or not name:
            raise ValueError('group_tolerances requires nonempty group names')
        if not isinstance(entry, dict):
            raise TypeError('group_tolerances["' + name + '"] must be an object')
        if set(entry) - {'rtol', 'atol', 'update'}:
            raise ValueError('Unknown group tolerance for ' + name)
        if not entry:
            raise ValueError('Group tolerance for ' + name + ' declares no criterion')
        result[name] = {key: float(number) for key, number in entry.items()}
    return result


def select_parameters(
    method,
    parameters,
    *,
    mode='transient',
    cfl=None,
    steady_max_steps=None,
    steady_rtol=None,
    steady_atol=None,
    dtype=np.float64,
):
    """稳态方法与参数解析（默认值与别名和 v1 相同）。"""
    supplied = dict(cfl=cfl, max_steps=steady_max_steps, rtol=steady_rtol, atol=steady_atol)
    if mode == 'transient':
        if (method in ALIASES and method != 'SSPRK3') or any(
            v is not None for v in supplied.values()
        ):
            raise ValueError('Local CFL controls require mode="steady"')
        return method, dict(parameters or {})
    if method not in ALIASES:
        raise ValueError(
            'Steady mode requires SSPRK3 or DP_LUR (legacy LU_SGS), not ' + str(method)
        )
    values = dict(DEFAULTS)
    selected = ALIASES[method]
    if selected == LUSGS_METHOD:
        values.update(
            relaxation=1.0,
            max_backtracks=12,
            inner_sweeps=3,
            inner_relaxation=0.8,
            fd_epsilon=1.0e-6,
            cfl_residual_floor=None,
        )
    if set(parameters or {}) - set(values):
        raise ValueError('Unknown steady method parameters')
    values.update(parameters or {})
    values.update({k: v for k, v in supplied.items() if v is not None})
    values['group_tolerances'] = _group_tolerances(values['group_tolerances'])
    if dtype == np.float32 and selected == LUSGS_METHOD:
        # fp32:隐式(DP-LUR)收敛容差与 Jacobian 探针步长抬到 FP32 经验下限
        # (全局与分组);显式稳态方法没有 fd_epsilon,容差行为保持不变
        values['rtol'] = _tolerance(values['rtol'], 'steady rtol')
        values['atol'] = _tolerance(values['atol'], 'steady atol')
        values['fd_epsilon'] = _fd_epsilon(values['fd_epsilon'])
        for _group, _entry in values['group_tolerances'].items():
            for _key in ('rtol', 'atol'):
                if _key in _entry:
                    _entry[_key] = _tolerance(_entry[_key], 'group ' + _group + ' ' + _key)
    if values['cfl_adapt']:
        if values['cfl_up'] <= 1.0 or not 0.0 < values['cfl_down'] < 1.0:
            raise ValueError('Invalid adaptive CFL factors')
        if values['cfl_max'] < values['cfl']:
            raise ValueError('cfl_max must not be below the starting CFL')
    return selected, values


def canonical_method(name):
    return LUSGS_METHOD if ALIASES.get(name) == LUSGS_METHOD else name


def bdf2_parameters(parameters, dtype=np.float64):
    defaults = dict(
        pseudo_cfl=2.0,
        max_pseudo_steps=150,
        inner_sweeps=1,
        relaxation=1.0,
        rtol=1e-8,
        atol=1e-10,
        fd_epsilon=1e-6,
        max_backtracks=12,
        state_floor=1e-12,
        require_convergence=True,
        probe_reuse=True,
    )
    if set(parameters or {}) - set(defaults):
        raise ValueError(
            'Unknown BDF2_DPLUR parameters: ' + str(set(parameters or {}) - set(defaults))
        )
    defaults.update(parameters or {})
    # fp32:隐式收敛容差与 Jacobian 探针步长抬到 FP32 经验下限
    if dtype == np.float32:
        defaults.update(
            rtol=_tolerance(defaults['rtol'], 'BDF2 rtol'),
            atol=_tolerance(defaults['atol'], 'BDF2 atol'),
            fd_epsilon=_fd_epsilon(defaults['fd_epsilon']),
        )
    return defaults


def bdf2_coefficients(dt, previous_dt):
    if previous_dt == 0.0:
        return 1.0 / dt, 1.0 / dt, 0.0
    r = dt / previous_dt
    if r >= 1.0 + math.sqrt(2.0):
        raise ValueError(
            'BDF2 adjacent step ratio must be below 1+sqrt(2); restart history explicitly'
        )
    return (1 + 2 * r) / ((1 + r) * dt), (1 + r) / dt, -r * r / ((1 + r) * dt)


# 组声明、入口参数和程序化构造参数有各自的接受集。


KW = dict(
    alpha=0.52,
    beta0=0.0708,
    beta_star=0.09,
    sigma=0.5,
    sigma_star=0.6,
    prt=0.9,
    wall_omega=60.0,
    k_floor=1e-12,
    omega_floor=1e-12,
    inlet_k=0.0,
    inlet_omega=0.0,
)


SST = dict(
    sigma_k1=0.85,
    sigma_w1=0.5,
    beta1=0.075,
    sigma_k2=1.0,
    sigma_w2=0.856,
    beta2=0.0828,
    beta_star=0.09,
    a1=0.31,
    prt=0.9,
    wall_omega=60.0,
    sigma_star=0.85,
    k_floor=1e-12,
    omega_floor=1e-12,
    inlet_k=0.0,
    inlet_omega=0.0,
    beta0=0.075,
    closure_variant='sst1994',
)


for i in (1, 2):
    SST[f'gamma{i}'] = SST[f'beta{i}'] / 0.09 - SST[f'sigma_w{i}'] * 0.41 * 0.41 / math.sqrt(0.09)


LES = dict(
    enabled=True,
    coefficient_mode='dynamic',
    Ck=0.094,
    Ce=1.048,
    Prt=0.9,
    sigma_k=1.0,
    delta_scale=1.0,
    inlet_k=0.0,
    dynamic_k_floor=1e-12,
    dynamic_small=1e-30,
    dynamic_Ck_max=1.0,
    dynamic_Ce_max=2.0,
    dynamic_moments_mixed=False,
)


WALL = dict(
    kappa=0.4,
    a_plus=17.0,
    prt=0.9,
    exchange_cells=3,
    exchange_height=None,
    nodes=128,
    grid_power=2.0,
    max_iterations=50,
    tolerance=1e-10,
    constant_viscosity=None,
    raise_on_failure=True,
)


CHOICES = (
    'none',
    'sgs-fixed',
    'sgs-dynamic',
    'sgs-dynamic-mixed',
    'kw',
    'sst',
    'sst-legacy',
    'wmles',
)


VERSIONS = {
    'KOMEGA_WILCOX2006': '5',
    'KOMEGA_SST': '1',
    'LES_KSGS': 'experimental-2-dynamic',
    'WMLES_KSGS': '1',
}


def groups_entry(choice, *, freestream=None):
    if choice not in CHOICES:
        raise ValueError('Unknown turbulence selection: ' + str(choice))
    if choice == 'none':
        return None
    if choice in ('kw', 'sst', 'sst-legacy'):
        params = {'closure_variant': 'legacy'} if choice == 'sst-legacy' else {}
        for k in ('k', 'omega'):
            if freestream and freestream.get(k) is not None:
                params['inlet_' + k] = float(freestream[k])
        return dict(
            name='kw',
            variables=['rho_k', 'rho_omega'],
            parameters=params,
            model='KOMEGA_WILCOX2006' if choice == 'kw' else 'KOMEGA_SST',
        )
    params = dict(coefficient_mode='fixed' if choice in ('sgs-fixed', 'wmles') else 'dynamic')
    if choice == 'sgs-dynamic-mixed':
        params['dynamic_moments_mixed'] = True
    return dict(
        name='sgs',
        variables=['rho_k_sgs'],
        parameters=params,
        model='WMLES_KSGS' if choice == 'wmles' else 'LES_KSGS',
    )


def primitive_name(variable):
    for name in ('omega', 'k'):
        conserved = 'rho_' + name
        if variable in (name, conserved) or variable.startswith(conserved + '_'):
            return name
    raise ValueError('No uniform initial value declared for group variable ' + variable)


def uniform_values(spec, freestream):
    values = []
    for variable in spec['variables']:
        key = primitive_name(variable)
        if freestream.get(key) is None:
            raise ValueError(f'turbulence selection requires --{key}-init')
        values.append(float(freestream[key]))
    return tuple(values)


def turbulence_setup(choice, k_init, omega_init, config, *, report=False):
    if choice == 'none':
        return None, None
    raw = (config.get('groups') or [{}])[0].get('parameters', {})
    initial = {}
    for key, val in [('k', k_init), ('omega', omega_init)]:
        if val is not None or 'inlet_' + key in raw:
            initial[key] = val if val is not None else raw['inlet_' + key]
    spec = groups_entry(choice, freestream=initial)
    params = spec['parameters']
    known = set(params)
    if spec['name'] == 'kw':
        known.update(KW if choice == 'kw' else SST)
    if choice == 'wmles':
        known.update('wmles_' + key for key in WALL if key != 'raise_on_failure')
    unknown = set(raw) - known - {'inlet_k', 'inlet_omega'}
    if unknown:
        raise ValueError(f'config groups parameters not recognized by {choice}: {sorted(unknown)}')
    if report and params:
        print(f'turbulence parameters: {params}', flush=True)
    params.update({k: v for k, v in raw.items() if k in known})
    return dict(choice=choice, parameters=params), initial or None


def split_wall_parameters(parameters):
    other = dict(parameters or {})
    wall = {}
    for key, default in WALL.items():
        value = other.pop('wmles_' + key, default)
        wall[key] = type(default)(value) if default is not None else value
    for key in other:
        if key.startswith('wmles_'):
            raise ValueError('Unknown WMLES wall parameter: ' + key)
    if wall['exchange_height'] is not None:
        height = wall['exchange_height'] = float(wall['exchange_height'])
        if not math.isfinite(height) or height <= 0:
            raise ValueError('wmles_exchange_height must be finite and > 0')
    if wall['exchange_cells'] < 1:
        raise ValueError('wmles_exchange_cells must be >= 1')
    return wall, other


def model_parameters(spec):
    model, supplied = spec['model'], spec['parameters']
    wall = None
    if model == 'WMLES_KSGS':
        wall, supplied = split_wall_parameters(supplied)
    defaults = KW if model == 'KOMEGA_WILCOX2006' else SST if model == 'KOMEGA_SST' else LES
    if set(supplied) - set(defaults):
        raise ValueError(
            'Unknown '
            + ('KOMEGA' if defaults is KW else 'KOMEGA_SST' if defaults is SST else 'LES_KSGS')
            + ' parameter'
        )
    values = dict(defaults, **supplied)
    if defaults is SST and values['closure_variant'] not in ('sst1994', 'legacy'):
        raise ValueError("closure_variant must be 'sst1994' or 'legacy'")
    if defaults is LES:
        if values['coefficient_mode'] not in ('fixed', 'dynamic'):
            raise ValueError('coefficient_mode must be dynamic or fixed')
        if values['coefficient_mode'] == 'dynamic' and set(supplied) & {'Ck', 'Ce'}:
            raise ValueError(
                'Ck/Ce are calculated dynamically; select coefficient_mode=fixed to prescribe constants'
            )
        if not isinstance(values['dynamic_moments_mixed'], bool):
            raise ValueError('dynamic_moments_mixed must be a boolean')
    return values, wall


# 直接单块和独立多块各自解析缺省值，再装配主机拓扑和物理度量。


MULTIBLOCK_FORMAT = 'mooncfd-independent-multiblock-run-v1'


STEADY_KEYS = ('cfl', 'steady_max_steps', 'steady_rtol', 'steady_atol')


def _load_config(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def configuration_kind(path):
    data = path if isinstance(path, dict) else _load_config(path)
    if not isinstance(data, dict):
        raise ValueError('Run configuration must be an object')
    formats = {None: 'single', MULTIBLOCK_FORMAT: 'multiblock'}
    value = data.get('format')
    if value not in formats:
        raise ValueError('Unsupported run configuration format: ' + str(value))
    return formats[value]


OUTPUT_KEYS = (
    'diagnostic_every',
    'save_every',
    'keep_saves',
    'checkpoint_every',
    'max_steps',
    'wall_hours',
)


def block_seed(name):
    return int.from_bytes(name.encode('utf-8'), 'little') % (2**32)


def load_topology(mesh_path, config):
    """网格装载:原生网格给目录或 mesh.json 文件都行,其余按映射 CGNS 装载。
    boundary_mapping 里不认识的顶层键在这里报错(平铺的壁温键会被静默忽略,等于绝热壁)。"""

    for label, spec in (config.get('boundary_mapping') or {}).items():
        stray = set(spec) - {'type', 'parameters'}
        if stray:
            raise ValueError(
                f'boundary_mapping[{label!r}] has unknown top-level keys '
                f'{sorted(stray)} (wall temperature belongs in '
                '"parameters": {"temperature": ...}; flat keys are '
                'silently ignored by v3 and would mean an adiabatic wall)'
            )
    mesh_path = Path(mesh_path)
    cgns = config.get('cgns') or {}
    if mesh_path.is_dir():
        mesh_path = mesh_path / 'mesh.json'
    check = cgns.get('coordinate_check', 'strict')
    if mesh_path.suffix.lower() == '.json':
        return mesh_grid.load_mesh_json(mesh_path, coordinate_check=check)
    return mesh_grid.load_cgns(
        mesh_path,
        halo=cgns.get('halo', 4),
        coordinate_policy=cgns.get('coordinate_policy', 'auto'),
        boundary_labels={k: k for k in config['boundary_mapping']},
        coordinate_check=check,
    )


def solver_options(config, args=None):
    """多块求解器 / DistributedMB 的构造参数:config 为主,命令行可覆盖 mode、cfl、steady_*。
    time_method 缺省 SSPRK3,mode 缺省 transient;cfl 不写 = None(稳态方法用它自己的缺省)。"""
    # 命令行给了就用命令行(args 上没有的键当作没给),否则用 config
    override = (lambda key: getattr(args, key, None)) if args is not None else (lambda key: None)
    steady = {
        key: override(key) if override(key) is not None else config.get(key) for key in STEADY_KEYS
    }
    return dict(
        viscous=int(bool(config.get('viscous', True))),
        flux=config.get('flux'),
        epsilon=config.get('epsilon', 0.0),
        deferred_faces=config.get('deferred_faces'),
        donor_checks=config.get('donor_checks', False),
        publish_merge=config.get('publish_merge', True),
        time_method=config.get('time_method', 'SSPRK3'),
        mode=override('mode') or config.get('mode', 'transient'),
        flux_mach_ref=config.get('ausm_mach_ref'),  # AUSM⁺-up 的参考马赫数;别的通量不用
        shock_transverse_hll=bool(
            config.get('shock_transverse_hll', False)
        ),  # 强激波旁横向面的两节点 HLL(界面通量路径;缺省关)
        method_parameters=dict(config.get('method_parameters') or {}),
        cfl=steady['cfl'],
        steady_max_steps=steady['steady_max_steps'],
        steady_rtol=steady['steady_rtol'],
        steady_atol=steady['steady_atol'],
        state_check_every=config.get('state_check_every', 100),
    )


def end_time_of(config, args=None):
    """终止时间:命令行 --end-time > config > 不限。"""
    override = getattr(args, 'end_time', None) if args is not None else None
    return override if override is not None else config.get('end_time', 1e100)


def output_controls(args, config):
    """输出与停止控制:命令行 > config > 缺省。diagnostic_every 缺省 100;其余不写 = 不做
    (不周期存档、流场全部保留、步数与时长不限);0 与缺省同义。"""
    result = {}
    for name in OUTPUT_KEYS:
        value = config.get(name)
        if value is None:
            value = 100 if name == 'diagnostic_every' else None
        override = getattr(args, name, None)
        result[name] = override if override is not None else value
    return result


# 多块构建
@dataclass
class Assembly:
    kind: str
    configuration: Configuration
    options: dict
    geometry: dict
    boundary: object
    topology: object = None
    boundary_mapping: dict = None
    single_manifest: InitVar[bool] = False

    def __post_init__(self, single_manifest):
        # 直接构造和文件装配共用同一个格式解析入口。
        direct = self.kind == 'single' or single_manifest
        resolve_options(self.configuration, self.options, direct)
        if direct:
            self.configuration.schemes.validate_grid(
                self.configuration.grid, viscous=self.options['viscous']
            )

    def uniform(self, values, amplitude=0.0):
        result = {}
        for name, geo in self.geometry.items():
            base = np.asarray(values, dtype=geo.data.dtype)
            if base.shape != (5,):
                raise ValueError('Uniform state must contain rho/u/v/w/T')
            p = np.broadcast_to(base[:, None, None, None], geo.grid.conservative_shape).copy()
            if amplitude:
                p += amplitude * np.random.default_rng(block_seed(name)).standard_normal(p.shape)
            result[name] = p
        return result


def configuration(data, kind, args=None, *, assemble=False):
    direct = kind == 'single'
    if direct and data.get('inflow'):
        raise ValueError('config "inflow" requires the multiblock path (v1)')
    grid = Grid(**data['grid']) if direct else Grid(2, 2, 2)
    if direct:
        gas = Physics(**data.get('physics', {}))
        selection = SchemeSelection(**data.get('schemes', {}))
    else:
        gas = Physics(**{key: data['physics'][key] for key in Physics.__dataclass_fields__})
        selection = SchemeSelection.from_config(data['schemes'])
    opt = solver_options(data, args)
    if direct and opt['cfl'] is None:
        opt['cfl'] = data.get('cfl', 1.0)
    if direct:
        opt['mode'] = 'steady' if opt['mode'] == 'steady' else 'transient'
    cfg = Configuration(
        grid, gas, selection, data['dt'], end_time_of(data, args), opt['state_check_every']
    )
    if not assemble:
        resolve_options(cfg, opt, direct)
    return cfg, opt


def resolve_options(cfg, opt, direct):
    opt['flux'] = resolve_flux(opt['flux'], cfg.schemes, epsilon=opt['epsilon'])
    if direct and opt['flux'] in INTERFACE_FLUXES:
        raise ValueError('Interface fluxes require multiblock')


def single_coordinates(path):
    """单独提取坐标数组。清单的求解器装配由 _single_manifest 处理。"""
    path = Path(path)
    if path.is_dir():
        path = path / 'mesh.json'
    if path.name == 'mesh.json':
        path = path.parent / _load_config(path)['blocks'][0]['coordinates']
    with np.load(path) as arrays:
        return arrays['coordinates']


def _single_manifest(path, decl, regions, cfg, opt, dtype):
    """清单中的共享端点、度量和各阶段交换都使用独立块的装配。"""
    from . import bc_plan

    # 直接配置的区域名可以重复，每个矩形独立携带物理参数。
    patches = {f'{i}:{r.name}': r for i, r in enumerate(regions)}
    topology, corners, _ = mesh_grid.load_mesh_json(
        path, coordinate_check='periodic', single_regions=patches
    )
    (block,) = topology.blocks.values()
    if block.grid != cfg.grid:
        raise ValueError('grid must match the mesh block shape and halo')
    axes = {c.left.face[0] for c in topology.connections}
    periodic = tuple(a in axes for a in 'xyz')
    if 'periodic' in decl and tuple(decl['periodic']) != periodic:
        raise ValueError('boundaries.periodic must match the mesh self-connections')
    bc_plan.Boundaries(periodic, regions).validate_coverage(cfg.grid)
    mapping = {k: {'type': r.type, 'parameters': r.parameters} for k, r in patches.items()}
    return multiblock(topology, corners, mapping, cfg, opt, dtype, single_manifest=True)


def assemble(config_path, mesh_path, dtype, args=None, *, data=None):
    from . import bc_plan

    if data is None:
        data = _load_config(config_path)
    kind = configuration_kind(data)
    cfg, opt = configuration(data, kind, args, assemble=True)
    if kind == 'multiblock':
        topology, corners, _ = load_topology(mesh_path, data)
        return multiblock(topology, corners, data['boundary_mapping'], cfg, opt, dtype)
    grid = cfg.grid
    decl = data.get('boundaries', {})
    regions = tuple(
        bc_plan.BoundaryRegion(**dict(r, start=tuple(r['start']), stop=tuple(r['stop'])))
        for r in decl.get('regions', [])
    )
    path = Path(mesh_path)
    if path.is_dir():
        path = path / 'mesh.json'
    if path.suffix.lower() == '.json':
        return _single_manifest(path, decl, regions, cfg, opt, dtype)

    # 裸坐标沿用原单块的逻辑间距和不重复端点的周期约定。
    if getattr(args, 'initial', None) is not None:
        raise ValueError('--initial requires a mesh with named blocks')
    xyz = single_coordinates(path)
    periodic = tuple(decl.get('periodic', (True,) * 3))
    boundary = bc_plan.Boundaries(periodic, regions)
    boundary.validate_coverage(grid)
    geo = mesh_grid.from_supplied_coordinates(xyz, grid, periodic=periodic, dtype=dtype)
    return Assembly(kind, cfg, opt, {'block': geo}, boundary)


def multiblock(topology, corners, mapping, cfg, opt, dtype, *, single_manifest=False):
    from . import bc_plan

    if isinstance(mapping, bc_plan.SegmentedBoundary):
        boundary, mapping = mapping, None
    else:
        boundary = bc_plan.SegmentedBoundary(topology, mapping)
    if not all(b.curved for b in topology.blocks.values()):
        raise NotImplementedError('v3 multiblock affine blocks wired after curved path')
    if len({tuple(b.spacing) for b in topology.blocks.values()}) != 1:
        raise NotImplementedError('Multiblock requires one common logical spacing')
    geometry = {}
    for name, b in topology.blocks.items():
        geometry[name] = mesh_grid.from_supplied_coordinates(
            b.coordinates, b.grid, spacing=b.spacing, corner_closure=corners[name], dtype=dtype
        )
    # 各路由均从核心读，目标为 halo。度量只交换一次。
    for route in topology.halo_plan.routes:
        dest = geometry[route.target].data.reshape(11, -1)
        values = geometry[route.owner].data.reshape(11, -1)[:, route.source]
        # 正雅可比下，面积向量随逻辑轴方向变号，J、1/J 和物理分量不变。
        src, dst = boundary.signs[route.owner], boundary.signs[route.target]
        for axis in range(3):
            if src[2 - axis] != dst[2 - axis]:
                values[3 * axis : 3 * axis + 3] *= -1
        dest[:, route.destination] = values
    return Assembly('multiblock', cfg, opt, geometry, boundary, topology, mapping, single_manifest)


# 只用网格目录分配逻辑 rank，保留原块顺序供分片存档使用。
def _unique_mapping(pairs):
    mapping = {}
    for name, rank in pairs:
        if name in mapping:
            raise ValueError(f'Duplicate block in mapping: {name!r}')
        mapping[name] = rank
    return mapping


def read_mapping(path):
    """读取 --block-mapping。JSON null 不能触发自动分配。"""
    with Path(path).open(encoding='utf-8-sig') as stream:
        mapping = json.load(stream, object_pairs_hook=_unique_mapping)
    if not isinstance(mapping, dict):
        raise TypeError('Block mapping must be a JSON object')
    return mapping
