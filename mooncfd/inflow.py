"""回收入口、合成湍流和入口场更新。"""

from functools import partial
from operator import attrgetter

import jax
import jax.numpy as jnp
import numpy as np

from . import bc as boundary_ops
from . import variables as flow_vars


# 回收入口的主机剖面和接受步控制器。
def profile(cfg, plan, y):
    y = y.astype(plan.state.dtype, copy=False)
    spec = cfg['inflow']
    p = cfg['physics']
    rho, u, v, w, t = map(float, spec.get('freestream', plan.state))
    cp = 1 / ((p['gamma'] - 1) * p['mach'] ** 2)
    tr = t + p['prandtl'] ** (1 / 3) * 0.5 * u * u / cp
    tw = spec['wall_temperature']
    f = np.tanh(np.arctanh(0.99) * y / spec['delta99_inlet'])
    temp = tw + (tr - tw) * f + (t - tr) * f * f
    temp[-1] = t
    profile = np.stack((rho * t / temp, u * f, v * f, w * f, temp))
    if not np.isfinite(profile).all() or np.min(profile[[0, 4]]) <= 0:
        raise ValueError('Non-physical analytic inlet profile')
    return profile


def analytic(cfg, plan, y):
    mean = profile(cfg, plan, y)
    return np.broadcast_to(mean[:, None, :], (5, plan.periodic.size - 8, y.size)).astype(
        plan.state.dtype
    )


def rescale_wall_normal(
    W_r_inner, W_r_outer, density_ratio_inner, density_ratio_outer, gamma_ut, gamma_rw, weight_outer
):
    """平均法向速度再缩放（Xu & Martin 式 22-23）：每层先用该层自身的
    密度缩放因子乘该层的源剖面，再混合——不做"因子混合×源混合"（无交叉项）。
    W_r_inner/outer: 各层映射位置上的回收面 W̄ 取值；density_ratio_*: sqrt(ρ̄r/ρ̄i)。"""
    inner = gamma_ut * gamma_rw * density_ratio_inner * W_r_inner
    outer = gamma_ut * gamma_rw * density_ratio_outer * W_r_outer
    return (1.0 - weight_outer) * inner + weight_outer * outer


# R5 阈值常量（比较与报错文本同源）：投影=单调化改写量占目标幅值的上界
INLET_FRICTION_EXPONENT = 0.125


UVD_PROJECTION_TOLERANCE = 0.10


UVD_INVERSE_TOLERANCE = 1e-3


def wall_switch(fraction):
    t = np.clip((0.08 - fraction) / (0.08 - 0.02), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def initial_theta(mean, y):
    rho, u = mean[:2]
    re, ue = float(rho[-3:].mean()), float(u[-3:].mean())
    crossing = np.flatnonzero(u >= 0.99 * ue)
    end = int(crossing[0]) + 1 if crossing.size and crossing[0] else y.size
    return float(np.trapezoid((rho * u * (ue - u) / (re * ue * ue))[:end], y[:end]))


class Recycling:
    """仅消费接受态的回收截面与近壁行。主机积分和验证沿用开发树的数学顺序。"""

    def __init__(self, cfg, plan, y):
        from types import SimpleNamespace

        spec = cfg['inflow']
        self.region_name = spec['label']
        self.update_every = int(spec['update_every'])
        self.dt_nominal = spec.get('dt_nominal', cfg['dt'])
        self.ema_tau = spec['ema_tau']
        if self.update_every < 1 or not (self.dt_nominal > 0 and self.ema_tau > 0):
            raise ValueError('Invalid recycling cadence or time scale')
        self.field = analytic(cfg, plan, y)
        self.dtype = plan.state.dtype
        self.y = y.astype(self.dtype)
        self.i_recycle = int(plan.recycle)
        self.nz, self.ny = self.field.shape[1:]
        self.span_nodes = self.nz - 1
        self.correlation_shift = int(
            round(self.span_nodes * spec.get('correlation_shift_frac', 0.5))
        )
        self.wall_temperature = spec['wall_temperature']
        self.delta99_target = spec['delta99_inlet']
        self.theta_target = float(
            spec.get('theta_inlet', initial_theta(profile(cfg, plan, y), self.y))
        )
        free = np.asarray(spec.get('freestream', plan.state), dtype=self.dtype)
        if not self.theta_target > 0 or not np.isfinite(free).all() or min(free[[0, 1, 4]]) <= 0:
            raise ValueError('Non-physical recycling targets or freestream')
        pc = cfg['physics']
        sb = 110.4 / pc['reference_temperature']
        self.physics = SimpleNamespace(
            pressure_denominator=pc['gamma'] * pc['mach'] * pc['mach'],
            viscosity_coefficient=(1 + sb) / pc['reynolds'],
            sutherland_temperature=sb,
        )
        self._U_freestream, self._T_freestream = float(free[1]), float(free[4])
        self._p_freestream = float(free[0]) * float(free[4]) / self.physics.pressure_denominator
        self.blend_c23 = spec.get('blend_c23', 4.0)
        self.scale_clamp = spec.get('scale_clamp', (0.25, 4.0))
        self.guard_velocity = spec.get('guard_velocity', 0.35)
        self.guard_temperature_frac = spec.get('guard_temperature_frac', 0.5)
        self.temperature_floor_frac = spec.get('temperature_floor_frac', 0.15)
        self.freestream_start_frac = spec.get('freestream_start_frac', 1.1)
        self.freestream_width_frac = spec.get('freestream_width_frac', 0.10)
        self.inlet_k_value = spec.get('inlet_k_floor', 1e-9)
        self.outer_upwash_velocity = spec.get('outer_upwash_velocity')
        self.bounded_span = False
        self.seed = spec.get('seed', 20261113)
        self.rng = np.random.default_rng(self.seed)
        # FP32 参考的主机 EMA 用 np.zeros 缺省精度，恢复时按场精度转换。
        self.mean_rec = np.zeros((6, y.size))
        self.mean_rec[:5] = self.field[:, 0]
        self.mean_rec[5] = self.field[0, 0] * self.field[4, 0]
        self.history = []
        self.updates, self.last_update_step = 0, -1
        self.delta99_in_measured = self.delta99_rec = self.delta99_target
        self.theta_in_measured = self.theta_rec = self.theta_target
        self.ema_initialized = False
        self.last_scales = {}
        self.counters = dict(
            scale_clamped=0,
            velocity_clipped=0,
            temperature_clipped=0,
            temperature_floored=0,
            interp_clamped=0,
            k_floored=0,
        )

    def _friction_velocity(self, wall):
        rho, u, w = wall[:, : self.span_nodes]
        tau = (
            self._wall_viscosity(self.wall_temperature)
            * np.sqrt(u * u + w * w)
            / float(self.y[1] - self.y[0])
        )
        ut = np.sqrt(tau / rho)

        windows = (slice(None, 5), slice(self.i_recycle - 4, self.i_recycle + 5))
        return tuple(
            float(self._window_means(a, cols).mean()) for a in (ut, rho) for cols in windows
        )

    def _window_means(self, values, columns):
        return values[: self.span_nodes, columns].mean(axis=0)

    @staticmethod
    def inlet_friction_ratio(theta_rec_over_target):
        """入口/回收两站摩擦速度之比（Lund et al. 1998 式 17；见 update 的缩放比一节）。"""
        return theta_rec_over_target**INLET_FRICTION_EXPONENT

    def _span_roll(self, fluc):
        rolled = np.roll(fluc[:, : self.span_nodes], self.correlation_shift, axis=1)
        if self.span_nodes == self.nz:
            return rolled
        return np.concatenate((rolled, rolled[:, :1]), axis=1)

    def _cast(self, a):
        return np.asarray(a, dtype=self.dtype)

    def _bind(self):
        # 恢复后交给下一次整步调用的动态入口参数。
        self.field = np.ascontiguousarray(self.field)

    def _wall_viscosity(self, temperature):
        physics = self.physics
        return (
            physics.viscosity_coefficient
            * temperature**1.5
            / (physics.sutherland_temperature + temperature)
        )

    def _ema_weight(self):
        return min(1.0, self.update_every * self.dt_nominal / self.ema_tau)

    def _interpolation(self, positions):
        """在回收网格 self.y 上定位 positions（再缩放后的回收高度），
        返回 (lo, hi, weight)：_gather(profile, ...) == np.interp(positions, y, profile)。"""
        y = self.y
        lo = np.clip(np.searchsorted(y, positions, side='right') - 1, 0, self.ny - 2)
        hi = lo + 1
        span = y[hi] - y[lo]
        weight = (positions - y[lo]) / span
        return lo, hi, np.clip(weight, 0.0, 1.0)

    def _clamp_count(self, positions):
        """端点夹持计数：positions 超出回收网格范围的个数（interp_clamped 计数用）。"""
        return int(np.count_nonzero((positions < self.y[0]) | (positions > self.y[-1])))

    @staticmethod
    def _gather(profile, lo, hi, weight):
        return profile[lo] * (1.0 - weight) + profile[hi] * weight

    def _gather_plane(self, plane, lo, hi, weight):
        w = self._cast(weight)[None, :]
        return plane[:, :, lo] * (1.0 - w) + plane[:, :, hi] * w

    def _boundary_integral(self, u, rho):
        """Reynolds 平均剖面 -> (delta99, 可压缩动量厚度)。θ 只积到 δ99（层内）。"""
        y = self.y
        u_edge = float(np.mean(u[-3:]))
        rho_edge = float(np.mean(rho[-3:]))
        target = 0.99 * u_edge
        crossing = np.where(u >= target)[0]
        if crossing.size == 0 or crossing[0] == 0:
            delta99 = float(y[-1])
            end = y.size
        else:
            j = int(crossing[0])
            span = u[j] - u[j - 1]
            frac = (target - u[j - 1]) / span if span > 0 else 0.0
            delta99 = float(y[j - 1] + frac * (y[j] - y[j - 1]))
            end = j + 1
        if u_edge > 0:
            integrand = rho * u / (rho_edge * u_edge) * (1.0 - u / u_edge)
            theta = float(np.trapezoid(integrand[:end], y[:end]))
        else:
            theta = 0.0
        return delta99, theta

    def update(self, step, plane, wall):
        """A1 分层验证传入每一步的采样。"""
        if step % self.update_every == 0:
            return self._rescale(step, plane, wall)

    def _statistics(self, plane):
        independent = plane[:, : self.span_nodes]
        span_mean = independent.mean(axis=1)  # (5, ny)
        product_mean = (independent[0] * independent[4]).mean(axis=0)  # 逐点 rho*T
        if self.bounded_span:
            span_mean[3] = 0.0
        fluc = plane - self._cast(span_mean)[:, None, :]
        if self.span_nodes != self.nz:
            fluc[:, -1] = fluc[:, 0]
        return span_mean, product_mean, fluc

    def _rescale(self, step, plane, wall):
        step = int(step)
        if step <= self.last_update_step:
            raise RuntimeError(
                f'stale or duplicate inflow update: step {step} <= last committed '
                f'{self.last_update_step} (accepted-step contract: strictly increasing)'
            )

        rng_state = self.rng.bit_generator.state  # 快照：失败回滚（当前策略不消耗）
        span_mean, product_mean, fluc = self._statistics(plane)
        u_tau_in, u_tau_rec, rho_w_in, rho_w_rec = self._friction_velocity(wall)

        weight = self._ema_weight()
        if not self.ema_initialized:
            mean_rec = np.zeros((6, self.ny))
            mean_rec[:5] = span_mean
            mean_rec[5] = product_mean
        else:
            mean_rec = (1.0 - weight) * self.mean_rec + weight * np.concatenate(
                [span_mean, product_mean[None]], axis=0
            )
        U_r, T_r, rho_r = mean_rec[1], mean_rec[4], mean_rec[0]
        delta99_rec, theta_rec = self._boundary_integral(U_r, rho_r)
        pressure_profile = mean_rec[5] / self.physics.pressure_denominator  # 逐点乘积平均（A3）
        for name, value in (
            ('delta99_rec', delta99_rec),
            ('theta_rec', theta_rec),
            ('u_tau_rec', u_tau_rec),
            ('rho_w_rec', rho_w_rec),
        ):
            if not (np.isfinite(value) and value > 0):
                self.rng.bit_generator.state = rng_state
                raise RuntimeError(
                    f'RecyclingInflow rejects non-finite or non-positive {name}={value} '
                    '(recycling-plane integral/wall quantity; fail closed — '
                    'update and restore share one legality contract)'
                )

        clamped_count = 0

        def clamped_ratio(numerator, denominator):
            nonlocal clamped_count
            raw = numerator / denominator
            low, high = self.scale_clamp
            if raw < low or raw > high:
                clamped_count += 1
                return min(max(raw, low), high)
            return raw

        theta_i = self.theta_in_measured if self.ema_initialized else self.theta_target
        gamma_ut = self.inlet_friction_ratio(clamped_ratio(theta_rec, theta_i))
        gamma_nw = 1.0
        gamma_rw = 1.0
        gamma_d = clamped_ratio(self.delta99_target, delta99_rec)
        previous = self.last_scales.get('gamma_d')
        if previous is not None and self.ema_initialized:
            gamma_d = clamped_ratio(previous * self.delta99_target / self.delta99_in_measured, 1.0)
        y_inner = (gamma_ut / gamma_nw) * self.y
        y_outer = self.y / gamma_d
        lo_i, hi_i, w_i = self._interpolation(y_inner)
        lo_o, hi_o, w_o = self._interpolation(y_outer)
        clamp_i, clamp_o = self._clamp_count(y_inner), self._clamp_count(y_outer)

        y_log, y_wake = 0.2 * self.delta99_target, 0.5 * self.delta99_target
        y_mid = 0.5 * (y_log + y_wake)
        span_w = (y_wake - y_log) if y_wake > y_log else 1e-6
        w_out = np.clip(0.5 * (1.0 + np.tanh(self.blend_c23 * (self.y - y_mid) / span_w)), 0.0, 1.0)

        U_edge = float(np.mean(U_r[-3:]))
        T_edge = float(np.mean(T_r[-3:]))
        Tw = self.wall_temperature
        order = np.argsort(U_r)
        U_sorted, T_sorted = U_r[order], T_r[order]

        def van_driest(U, T):
            integrand = np.sqrt(Tw / T)
            return np.concatenate(
                [[0.0], np.cumsum(0.5 * (integrand[1:] + integrand[:-1]) * np.diff(U))]
            )

        UVD_r = van_driest(U_r, T_r)
        UVD_r_edge = float(UVD_r[-1])
        UVD_inner = gamma_ut * self._gather(UVD_r, lo_i, hi_i, w_i)
        UVD_outer = gamma_ut * self._gather(UVD_r, lo_o, hi_o, w_o) + (1.0 - gamma_ut) * UVD_r_edge
        UVD_target = (1.0 - w_out) * UVD_inner + w_out * UVD_outer
        UVD_target_raw = UVD_target.copy()
        UVD_target = np.maximum.accumulate(UVD_target)
        uvd_projection_error = float(np.max(np.abs(UVD_target - UVD_target_raw))) / max(
            float(np.max(np.abs(UVD_target))), 1e-30
        )
        if uvd_projection_error > UVD_PROJECTION_TOLERANCE:
            self.rng.bit_generator.state = rng_state
            raise RuntimeError(
                'RecyclingInflow rejects non-monotone rescaled mean profile: '
                f'van-Driest target monotone projection error {uvd_projection_error:.4f} '
                f'> {UVD_PROJECTION_TOLERANCE} (gamma_ut={gamma_ut:.4f}; inner/outer '
                'blending produced a descending target — refuse instead of silently '
                'rewriting it)'
            )
        U_inner0 = gamma_ut * self._gather(U_r, lo_i, hi_i, w_i)
        U_outer0 = U_edge - gamma_ut * (U_edge - self._gather(U_r, lo_o, hi_o, w_o))
        U_i = (1.0 - w_out) * U_inner0 + w_out * U_outer0
        U_i = np.maximum.accumulate(U_i)  # 保单调（变换反演的合法性）
        uvd_inverse_residual = 0.0
        if float(U_r[-1] - U_r[0]) > 1e-8 * max(abs(U_edge), 1.0):
            for _ in range(3):
                T_i = np.interp(U_i, U_sorted, T_sorted)  # T–U 数值关系（式 26，端点夹持）
                table = van_driest(U_i, T_i)
                U_i = np.maximum.accumulate(np.interp(UVD_target, table, U_i))
            T_i = np.interp(U_i, U_sorted, T_sorted)
            residual_table = van_driest(U_i, T_i)
            uvd_inverse_residual = float(np.max(np.abs(residual_table - UVD_target))) / max(
                float(np.max(np.abs(UVD_target))), 1e-30
            )
            if uvd_inverse_residual > UVD_INVERSE_TOLERANCE:
                self.rng.bit_generator.state = rng_state
                raise RuntimeError(
                    'RecyclingInflow rejects unconverged van-Driest inversion: '
                    f'normalized residual {uvd_inverse_residual:.3e} > '
                    f'{UVD_INVERSE_TOLERANCE} after 3 fixed-point iterations '
                    '(fail closed, not masked by more sweeps)'
                )
        else:
            U_i = np.minimum(U_i, U_edge)  # 退化（近均匀 U）：原始缩放夹持
        U_i = np.maximum.accumulate(U_i)
        T_i = np.interp(U_i, U_sorted, T_sorted)

        taper_y = self.freestream_start_frac * max(delta99_rec, self.delta99_target, 1e-9)
        taper_w = max(
            self.freestream_width_frac * max(delta99_rec, self.delta99_target, 1e-9), 1e-9
        )
        taper_mean = 0.5 * (1.0 - np.tanh((self.y - taper_y) / taper_w))  # BL 内=1，远上方=0
        U_i = U_i + (self._U_freestream - U_i) * (1.0 - taper_mean)
        T_i = T_i + (self._T_freestream - T_i) * (1.0 - taper_mean)
        P_in = np.full_like(pressure_profile, self._p_freestream)
        rho_in_mean = P_in * self.physics.pressure_denominator / T_i

        rho_in_prev = rho_in_mean
        dr_inner = np.sqrt(
            np.maximum(self._gather(rho_r, lo_i, hi_i, w_i), 1e-9) / np.maximum(rho_in_prev, 1e-9)
        )
        dr_outer = np.sqrt(
            np.maximum(self._gather(rho_r, lo_o, hi_o, w_o), 1e-9) / np.maximum(rho_in_prev, 1e-9)
        )
        mass_i = rho_in_mean * U_i
        theta_i_local = self._boundary_integral(U_i, rho_in_mean)[1]
        flux_e = float(np.mean(rho_in_mean[-3:] * U_i[-3:] ** 2))
        tau_w_rec = (
            self._wall_viscosity(self.wall_temperature) * U_r[1] / float(self.y[1] - self.y[0])
        )
        beta = rho_in_mean[0] * gamma_ut**2 * tau_w_rec / (rho_r[0] * flux_e)
        cum_mass = np.concatenate(
            [[0.0], np.cumsum(0.5 * (mass_i[1:] + mass_i[:-1]) * np.diff(self.y))]
        )
        W_in = (
            (beta / max(theta_i_local, 1e-12))
            * (self.y * mass_i - cum_mass)
            / np.maximum(rho_in_mean, 1e-9)
        )
        W_in = W_in * taper_mean
        if self.outer_upwash_velocity is not None:
            rho_edge = self._p_freestream * self.physics.pressure_denominator / self._T_freestream
            edge_flux = rho_edge * self.outer_upwash_velocity
            W_in += (1.0 - taper_mean) * (edge_flux / rho_in_mean)

        source_inner = fluc  # 内层不平移（C1）
        source_outer = self._span_roll(fluc)  # 外层 z+Lz/2（C1）
        f_inner = gamma_ut * gamma_rw * dr_inner
        f_outer = gamma_ut * gamma_rw * dr_outer
        fluc_inner = self._gather_plane(source_inner, lo_i, hi_i, w_i)
        fluc_outer = self._gather_plane(source_outer, lo_o, hi_o, w_o)
        w_dev = self._cast(w_out)[None, :]
        fluctuation = (1.0 - w_dev) * fluc_inner * self._cast(f_inner)[
            None, :
        ] + w_dev * fluc_outer * self._cast(f_outer)[None, :]

        T_r_in = self._gather(T_r, lo_i, hi_i, w_i)
        T_r_out = self._gather(T_r, lo_o, hi_o, w_o)
        U_r_in = self._gather(U_r, lo_i, hi_i, w_i)
        U_r_out = self._gather(U_r, lo_o, hi_o, w_o)
        U_local = np.maximum(U_i, 1e-12)  # U_i->0 由壁面极限分支接管
        f_T_inner = f_inner * (U_r_in / U_local) * (T_i / np.maximum(T_r_in, 1e-9))
        f_T_outer = f_outer * (U_r_out / U_local) * (T_i / np.maximum(T_r_out, 1e-9))
        wall_temperature_ratio = self.wall_temperature / max(float(T_r[0]), 1e-9)
        wall_limit_inner = (
            gamma_rw * gamma_nw / max(gamma_ut, 1e-9) * dr_inner * wall_temperature_ratio
        )
        wall_limit_outer = (
            gamma_rw * gamma_nw / max(gamma_ut, 1e-9) * dr_outer * wall_temperature_ratio
        )
        u_ref = max(U_edge, 1e-9)
        switch = wall_switch(U_i / u_ref)  # R6：紧支撑精确极限切换
        f_T_inner = switch * wall_limit_inner + (1.0 - switch) * f_T_inner
        f_T_outer = switch * wall_limit_outer + (1.0 - switch) * f_T_outer
        temp_fluc = (
            (1.0 - w_dev) * fluc_inner[4:5] * self._cast(f_T_inner)[None, :]
            + w_dev * fluc_outer[4:5] * self._cast(f_T_outer)[None, :]
        )[0]

        taper_y = self.freestream_start_frac * max(delta99_rec, 1e-9)
        taper_w = max(self.freestream_width_frac * max(delta99_rec, 1e-9), 1e-9)
        taper = self._cast(0.5 * (1.0 - np.tanh((self.y - taper_y) / taper_w)))[None, :]
        fluctuation = fluctuation * taper
        temp_fluc = temp_fluc * taper[0]

        fluctuation[:, :, 0] = 0.0  # 壁面脉动精确为零（无滑移/等温）
        fluctuation[:, :, -1] = 0.0  # 顶点脉动精确为零（来流无湍流）
        temp_fluc[:, 0] = 0.0
        temp_fluc[:, -1] = 0.0
        clip_v, clip_t, floor_t = 0, 0, 0
        base = self._cast(np.stack([rho_in_mean, U_i, W_in, np.zeros(self.ny), T_i]))[:, None, :]
        fluct_velocity = fluctuation[1:4]
        peak = float(np.max(np.abs(fluct_velocity)))
        if peak > self.guard_velocity:
            clip_v += 1
            fluct_velocity = fluct_velocity * (self.guard_velocity / peak)
        velocity = base[1:4] + fluct_velocity
        t_ceiling = self.guard_temperature_frac * base[4]
        excess = np.abs(temp_fluc) > t_ceiling
        clip_t += int(np.count_nonzero(excess))
        if bool(np.any(excess)):
            sign = np.sign(temp_fluc)
            temp_fluc = sign * np.minimum(np.abs(temp_fluc), t_ceiling)
        temperature = base[4] + temp_fluc
        t_floor = self.temperature_floor_frac * max(T_edge, 1e-9)
        if float(np.min(temperature)) < t_floor:
            floor_t += 1
            temperature = np.maximum(temperature, t_floor)
        velocity[0, :, 0] = 0.0  # 壁面 U（无滑移）
        velocity[1, :, 0] = 0.0  # 壁面 W
        temperature[:, 0] = self.wall_temperature
        velocity[0, :, -1] = self._U_freestream
        temperature[:, -1] = self._T_freestream
        velocity[1, :, -1] = (
            0.0 if self.outer_upwash_velocity is None else self.outer_upwash_velocity
        )
        P_in[-1] = self._p_freestream  # R2：顶点压力精确锁定（taper 仅为渐近）
        density = self._cast(P_in)[None, :] * self.physics.pressure_denominator / temperature

        candidate = np.concatenate([density[None], velocity, temperature[None]], axis=0)

        host = candidate
        if not np.all(np.isfinite(host)):
            self.rng.bit_generator.state = rng_state
            raise RuntimeError(
                'RecyclingInflow candidate has non-finite values '
                f'(min rho={np.nanmin(host[0])}, min T={np.nanmin(host[4])})'
            )
        if host[0].min() <= 0 or host[4].min() <= 0:
            self.rng.bit_generator.state = rng_state
            raise RuntimeError(
                'RecyclingInflow candidate is non-physical '
                f'(min rho={host[0].min()}, min T={host[4].min()})'
            )

        self.mean_rec = mean_rec
        self.ema_initialized = True
        self.delta99_rec, self.theta_rec = delta99_rec, theta_rec
        self.counters['scale_clamped'] += clamped_count
        self.counters['interp_clamped'] += 1 if clamp_i + clamp_o > 0 else 0
        self.counters['velocity_clipped'] += clip_v
        self.counters['temperature_clipped'] += clip_t
        self.counters['temperature_floored'] += floor_t
        self.field[...] = candidate
        span_gen = host[:, : self.span_nodes].mean(axis=1)  # 展向诊断只在独立节点上统计
        self.delta99_in_measured, self.theta_in_measured = self._boundary_integral(
            span_gen[1], span_gen[0]
        )

        inside = self.y < self.delta99_target
        rms = {}
        for index, name in ((1, 'u'), (2, 'v'), (3, 'w'), (4, 'T')):
            column = host[index][: self.span_nodes][:, inside]  # (nz, ny):展向在第 0 轴
            deviation = column - column.mean(axis=0, keepdims=True)
            rms[name] = float(np.sqrt(np.mean(deviation**2)))
        self.updates += 1
        self.last_update_step = step
        self.last_scales = dict(
            gamma_ut=gamma_ut,
            gamma_nw=gamma_nw,
            gamma_rw=gamma_rw,
            gamma_d=gamma_d,
            u_tau_in=u_tau_in,
            u_tau_rec=u_tau_rec,
            gamma_ut_measured=u_tau_in / u_tau_rec,
            pressure_edge=float(np.mean(pressure_profile[-3:])),
            pressure_bl_max_dev=(
                float(np.max(np.abs(pressure_profile[inside] - np.mean(pressure_profile[inside]))))
                if inside.any()
                else 0.0
            ),
            ema_weight=weight,
            correlation_shift=self.correlation_shift,
            inlet_k=self.inlet_k_value,
            uvd_iterations=3,
            uvd_projection_error=uvd_projection_error,
            uvd_inverse_residual=uvd_inverse_residual,
        )
        self.last_field_stats = rms
        self.history.append(
            dict(
                step=step,
                updates=self.updates,
                delta99_target=self.delta99_target,
                theta_target=self.theta_target,
                delta99_in_measured=self.delta99_in_measured,
                theta_in_measured=self.theta_in_measured,
                delta99_rec=self.delta99_rec,
                theta_rec=self.theta_rec,
                **self.last_scales,
                **rms,
            )
        )
        return self.history[-1]

    def _arrays_digest(self, mean, field):
        """R3：JSON(scalars) 与 NPZ(arrays) 的内容绑定——排序键的逐字节
        SHA-256。恢复端重算核对，防止"另一时刻的合法数组 + 本步 JSON"
        的错配被静默接受。"""
        import hashlib

        digest = hashlib.sha256()
        digest.update(np.ascontiguousarray(mean, dtype=self.dtype).tobytes())
        digest.update(np.ascontiguousarray(field, dtype=self.dtype).tobytes())
        return digest.hexdigest()

    def state_payload(self):
        """入口控制器全部状态（重启严格一致；确定性更新策略无需随机数）。"""
        state = self.rng.bit_generator.state
        mean_host = self.mean_rec
        field_host = self.field.copy()
        return dict(
            arrays=dict(mean_rec=mean_host, field=field_host),
            scalars=dict(
                schema='inflow-controller-v2',
                **(
                    {'outer_upwash_velocity': self.outer_upwash_velocity}
                    if self.outer_upwash_velocity is not None
                    else {}
                ),
                updates=int(self.updates),
                last_update_step=int(self.last_update_step),
                delta99_target=self.delta99_target,
                theta_target=self.theta_target,
                delta99_in_measured=self.delta99_in_measured,
                theta_in_measured=self.theta_in_measured,
                delta99_rec=self.delta99_rec,
                theta_rec=self.theta_rec,
                counters=dict(self.counters),
                inlet_k=float(self.inlet_k_value),
                last_scales=dict(self.last_scales),
                ema_initialized=bool(self.ema_initialized),
                correlation_shift=int(self.correlation_shift),
                arrays_digest=self._arrays_digest(mean_host, field_host),
            ),
            rng=dict(
                bit_generator=state['bit_generator'],
                state=int(state['state']['state']),
                inc=int(state['state']['inc']),
                has_uint32=int(state['has_uint32']),
                uinteger=int(state['uinteger']),
            ),
            history=self.history[-500:],
        )

    def validate_payload(self, payload):
        """检查入口存档和随机数状态，返回恢复所需的值，保持当前流场不变。"""
        scalars = payload.get('scalars')
        if not isinstance(scalars, dict) or scalars.get('schema') != 'inflow-controller-v2':
            raise ValueError(
                'inflow controller sidecar schema mismatch (fail closed): '
                f'{scalars.get("schema") if isinstance(scalars, dict) else None}'
            )
        arrays = payload.get('arrays')
        rng = payload.get('rng')
        if not isinstance(arrays, dict) or not isinstance(rng, dict):
            raise ValueError('inflow sidecar payload requires arrays/rng objects')
        mean = np.asarray(arrays['mean_rec'], dtype=self.dtype)
        field = np.asarray(arrays['field'], dtype=self.dtype)
        if mean.shape != (6, self.ny) or field.shape != (5, self.nz, self.ny):
            raise ValueError(
                f'inflow sidecar array shape mismatch: '
                f'mean_rec {mean.shape} != {(6, self.ny)} or '
                f'field {field.shape} != {(5, self.nz, self.ny)}'
            )
        if not (np.all(np.isfinite(mean)) and np.all(np.isfinite(field))):
            raise ValueError('inflow sidecar arrays contain non-finite values')
        if field[0].min() <= 0 or field[4].min() <= 0:
            raise ValueError(
                'inflow sidecar field is non-physical '
                f'(min rho={field[0].min()}, min T={field[4].min()})'
            )
        if mean[0].min() <= 0 or mean[4].min() <= 0:
            raise ValueError(
                'inflow sidecar mean_rec is non-physical '
                f'(min rho={mean[0].min()}, min T={mean[4].min()})'
            )
        if mean[5].min() <= 0:
            raise ValueError(
                'inflow sidecar mean pressure channel is non-physical '
                f'(min rho*T average={mean[5].min()})'
            )
        expected_digest = scalars.get('arrays_digest')
        if expected_digest is None:
            raise ValueError(
                'inflow sidecar missing arrays_digest '
                '(JSON/NPZ content binding is required; fail closed)'
            )
        actual_digest = self._arrays_digest(mean, field)
        if actual_digest != expected_digest:
            raise ValueError(
                'inflow sidecar arrays/NPZ content binding mismatch '
                f'(digest {actual_digest[:16]}… != {str(expected_digest)[:16]}…) '
                '- arrays from a different snapshot cannot be restored'
            )
        required = (
            'updates',
            'last_update_step',
            'delta99_target',
            'theta_target',
            'delta99_in_measured',
            'theta_in_measured',
            'delta99_rec',
            'theta_rec',
            'inlet_k',
            'correlation_shift',
            'ema_initialized',
            'counters',
        )
        missing = [key for key in required if key not in scalars]
        if missing:
            raise ValueError(f'inflow sidecar missing scalars: {missing}')
        for key in ('updates', 'last_update_step', 'correlation_shift'):
            value = scalars[key]
            if isinstance(value, bool) or not isinstance(value, int):
                raise ValueError(
                    f'illegal sidecar {key}: {value!r} '
                    '(strict integer required, fractional values rejected)'
                )
        if not isinstance(scalars['ema_initialized'], bool):
            raise ValueError('illegal sidecar ema_initialized: strict bool required')
        if (
            float(scalars['delta99_target']) != self.delta99_target
            or float(scalars['theta_target']) != self.theta_target
            or int(scalars['correlation_shift']) != self.correlation_shift
            or scalars.get('outer_upwash_velocity') != self.outer_upwash_velocity
        ):
            raise ValueError(
                'inflow sidecar identity mismatch '
                '(delta99/theta targets, correlation shift or outer upwash)'
            )
        updates = int(scalars['updates'])
        last_update_step = int(scalars['last_update_step'])
        inlet_k = float(scalars['inlet_k'])
        if updates < 0 or last_update_step < -1:
            raise ValueError(
                f'illegal sidecar counters: updates={updates}, last_update_step={last_update_step}'
            )
        ema_flag = bool(scalars['ema_initialized'])
        if updates > 0 and not ema_flag:
            raise ValueError(
                f'illegal sidecar state: updates={updates} > 0 but '
                'ema_initialized=false (next update would replace the '
                'saved EMA wholesale instead of blending)'
            )
        if updates == 0 and (ema_flag or last_update_step != -1):
            raise ValueError(
                f'illegal sidecar state: updates=0 requires '
                f'ema_initialized=false and last_update_step=-1 '
                f'(got ema={ema_flag}, step={last_update_step})'
            )
        if updates > 0 and last_update_step == -1:
            raise ValueError(
                f'illegal sidecar state: updates={updates} > 0 but '
                'last_update_step=-1 (sentinel means never updated)'
            )
        if last_update_step > 0 and last_update_step % self.update_every != 0:
            raise ValueError(
                f'illegal sidecar rhythm: last_update_step {last_update_step} '
                f'is not a multiple of update_every {self.update_every} '
                '(configuration mismatch across checkpoints)'
            )
        if not (np.isfinite(inlet_k) and inlet_k >= 0):
            raise ValueError(
                f'illegal sidecar inlet_k: {inlet_k} '
                '(zero is the legal WMLES default; '
                'negative/non-finite rejected)'
            )
        counters = dict(scalars['counters'])
        if set(counters) != set(self.counters):
            raise ValueError('inflow sidecar counter keys mismatch (fail closed)')
        if any(
            isinstance(value, bool) or not isinstance(value, int) or value < 0
            for value in counters.values()
        ):
            raise ValueError('inflow sidecar counters must be nonnegative integers')
        for key in ('delta99_in_measured', 'theta_in_measured', 'delta99_rec', 'theta_rec'):
            value = float(scalars[key])
            if not (np.isfinite(value) and value > 0):
                raise ValueError(f'illegal sidecar {key}: {value}')
        state_keys = {'bit_generator', 'state', 'inc', 'has_uint32', 'uinteger'}
        if not state_keys <= set(rng):
            raise ValueError(f'inflow sidecar rng missing keys: {sorted(state_keys - set(rng))}')
        trial_state = {
            'bit_generator': rng['bit_generator'],
            'state': {'state': int(rng['state']), 'inc': int(rng['inc'])},
            'has_uint32': int(rng['has_uint32']),
            'uinteger': int(rng['uinteger']),
        }
        try:
            trial_rng = np.random.default_rng(self.seed)
            trial_rng.bit_generator.state = trial_state
        except Exception as error:
            raise ValueError(
                f'inflow sidecar rng is not loadable (fail closed): {type(error).__name__}: {error}'
            ) from error
        history = list(payload.get('history', []))
        if history and isinstance(history[-1], dict):
            tail = history[-1]
            if (
                int(tail.get('step', last_update_step)) != last_update_step
                or int(tail.get('updates', updates)) != updates
            ):
                raise ValueError(
                    'inflow sidecar history tail disagrees with '
                    f'last_update_step/updates ({tail.get("step")}/'
                    f'{tail.get("updates")} vs {last_update_step}/{updates})'
                )
        return dict(
            mean=mean,
            field=field,
            updates=updates,
            last_update_step=last_update_step,
            inlet_k=inlet_k,
            counters=counters,
            trial_state=trial_state,
            history=history,
            scalars=scalars,
        )

    def restore_state(self, payload):
        """恢复控制器状态：先完整验证（含 RNG 可装载性、内容绑定、严格
        类型），后一次性提交（失败不留下部分恢复）。入口 sidecar 的
        'inlet_k' 键恢复到运行属性 inlet_k_value（S6）。"""
        values = self.validate_payload(payload)
        mean, field = values['mean'], values['field']
        scalars = values['scalars']
        self.mean_rec = mean.copy()
        self.field[...] = self._cast(field)
        self._bind()
        self.updates = values['updates']
        self.last_update_step = values['last_update_step']
        self.delta99_in_measured = float(scalars['delta99_in_measured'])
        self.theta_in_measured = float(scalars['theta_in_measured'])
        self.delta99_rec = float(scalars['delta99_rec'])
        self.theta_rec = float(scalars['theta_rec'])
        self.inlet_k_value = values['inlet_k']
        self.correlation_shift = int(scalars['correlation_shift'])
        self.counters = values['counters']
        self.last_scales = dict(scalars.get('last_scales') or {})
        self.ema_initialized = bool(scalars['ema_initialized'])
        self.rng.bit_generator.state = values['trial_state']
        self.history = values['history']

    def diagnostics(self):
        return dict(
            updates=self.updates,
            last_update_step=self.last_update_step,
            delta99_target=self.delta99_target,
            delta99_in_measured=self.delta99_in_measured,
            delta99_rec=self.delta99_rec,
            theta_target=self.theta_target,
            theta_in_measured=self.theta_in_measured,
            theta_rec=self.theta_rec,
            counters=dict(self.counters),
            **{k: self.last_scales.get(k) for k in self.last_scales},
        )


# 回收截面和壁面行由设备采样，缩放与 v2 载荷复用主机控制器。
@partial(jax.jit, static_argnums=(2,))
def sample(primitive, index, halo):
    core = primitive[:, halo:-halo, halo:-halo, halo:-halo]
    plane = jax.lax.dynamic_index_in_dim(
        core, index, axis=3, keepdims=False, allow_negative_indices=False
    )
    wall = jnp.stack((core[0, :, 0, :], core[1, :, 1, :], core[3, :, 1, :]))
    return plane, wall


class RecyclingInflow(Recycling):
    """直接单块可编程绑定。配置式多块由 RecyclingMultiblock 指定入口块。"""

    def __init__(
        self,
        solver,
        *,
        block='block',
        region_name,
        i_recycle,
        y_wall,
        analytic_mean,
        wall_temperature,
        delta99_initial,
        theta_initial,
        update_every,
        dt_nominal,
        ema_tau,
        seed=20261113,
        blend_c23=4.0,
        scale_clamp=(0.25, 4.0),
        guard_velocity=0.35,
        guard_temperature_frac=0.5,
        temperature_floor_frac=0.15,
        freestream_start_frac=1.1,
        freestream_width_frac=0.10,
        inlet_k_floor=1e-9,
        recycle_tau=0.6,
        correlation_shift_frac=0.5,
        freestream=None,
        span_nodes=None,
        bounded_span=False,
        outer_upwash_velocity=None,
    ):
        self.solver = solver
        self.region_name = region_name
        self.block = block
        self.dtype = solver.dtype
        self.grid = solver.assembly.geometry[block].grid
        self.physics = solver.configuration.physics
        self.nz, self.ny = self.grid.nz, self.grid.ny
        self.i_recycle = int(i_recycle)
        self.y = np.asarray(y_wall, dtype=self.dtype).copy()
        self.wall_temperature = float(wall_temperature)
        self.update_every = int(update_every)
        self.dt_nominal = float(dt_nominal)
        self.ema_tau = float(ema_tau)
        self.blend_c23 = float(blend_c23)
        self.scale_clamp = (float(scale_clamp[0]), float(scale_clamp[1]))
        self.guard_velocity = float(guard_velocity)
        self.guard_temperature_frac = float(guard_temperature_frac)
        self.temperature_floor_frac = float(temperature_floor_frac)
        self.outer_upwash_velocity = outer_upwash_velocity
        self.freestream_start_frac = float(freestream_start_frac)
        self.freestream_width_frac = float(freestream_width_frac)
        self.inlet_k_floor = float(inlet_k_floor)
        self.recycle_tau = float(recycle_tau)
        self.seed = int(seed)
        self.rng = np.random.default_rng(seed)  # 更新过程不消耗（确定性策略）；保留供启动模式
        # ---- 配置/布局校验（fail closed）
        if self.update_every < 1:
            raise ValueError('update_every must be >= 1')
        if not (self.ema_tau > 0 and self.dt_nominal > 0):
            raise ValueError('ema_tau and dt_nominal must be positive')
        if self.y.size != self.ny or self.y.ndim != 1:
            raise ValueError('y_wall must be a length-ny 1-D array')
        if not np.all(np.diff(self.y) > 0):
            raise ValueError('y_wall must be strictly increasing')
        if abs(self.y[0]) > 1e-12:
            raise ValueError('y_wall must start at the wall (y[0]=0)')
        if not 1 <= self.i_recycle <= self.grid.nx - 2:
            raise ValueError('i_recycle must be an interior x index')
        # 摩擦速度的九列平均窗必须完整落在回收块内。
        if self.i_recycle < 4 or self.i_recycle > self.grid.nx - 5:
            raise ValueError(
                'i_recycle requires 4 <= i <= nx-5 (recycling-plane friction average window)'
            )
        analytic = np.asarray(analytic_mean, dtype=self.dtype)
        if analytic.shape != (5, self.ny):
            raise ValueError('analytic_mean must have shape (5, ny)')
        # 固定入口目标（B2）：构造时锁定，不随入口实测漂移
        self.delta99_target = float(delta99_initial)
        self.theta_target = float(theta_initial)
        if not (self.delta99_target > 0 and self.theta_target > 0):
            raise ValueError('inlet delta99/theta targets must be positive')
        # S3+R2：固定来流端点（构造时锁定）——外缘松弛目标与顶点端点不得
        # 随回收 EMA 顶部值漂移。freestream 显式给出 (rho,u,v,w,T) 时以配置
        # 来流为准（与边界 region 的 state 一致）；默认回落到解析剖面顶部。
        # 完整热力学：U/T/压力(p=rho*T/denominator) 三者同源锁定。
        if freestream is not None:
            fs = np.asarray(freestream, dtype=self.dtype)
            if fs.shape != (5,) or not np.all(np.isfinite(fs)) or fs[0] <= 0 or fs[4] <= 0:
                raise ValueError('freestream must be a finite (rho,u,v,w,T) with rho,T > 0')
            self._U_freestream = float(fs[1])
            self._T_freestream = float(fs[4])
            self._p_freestream = float(fs[0]) * float(fs[4]) / self.physics.pressure_denominator
        else:
            self._U_freestream = float(np.mean(analytic[1][-3:]))
            self._T_freestream = float(np.mean(analytic[4][-3:]))
            # 压力口径与初始 EMA 的逐点乘积一致（顶点单点 rho*T），
            # 避免三点均值与单点之差在 BL 外引入系统性 EOS 偏差
            self._p_freestream = (
                float(analytic[0][-1]) * float(analytic[4][-1]) / self.physics.pressure_denominator
            )
        if not (self._U_freestream > 0 and self._T_freestream > 0 and self._p_freestream > 0):
            raise ValueError('analytic_mean freestream edge must be positive')
        # EMA 通道：[rho,u,v,w,T, rhoT(逐点乘积的展向平均)]
        self.mean_rec = np.zeros((6, self.ny))
        self.mean_rec[:5] = analytic
        self.mean_rec[5] = analytic[0] * analytic[4]
        self.ema_initialized = False
        # 实测入口积分量（仅记录/报告）
        self.delta99_in_measured = self.delta99_target
        self.theta_in_measured = self.theta_target
        self.delta99_rec = self.delta99_target
        self.theta_rec = self.theta_target
        self.updates = 0
        self.inlet_k_value = (
            float(solver.model.models[block].parameters.get('inlet_k', self.inlet_k_floor))
            if solver.model
            else self.inlet_k_floor
        )
        self.last_update_step = -1
        self.counters = dict(
            scale_clamped=0,
            velocity_clipped=0,
            temperature_clipped=0,
            temperature_floored=0,
            interp_clamped=0,
            k_floored=0,
        )
        self.history = []
        self.last_scales = {}
        self.last_field_stats = {}
        # 展向独立节点数:周期方向首尾是同一个节点时比 nz 少 1(最后一行是第一行的另一份
        # 拷贝)。入口面与回收面同在入口块里,两站的展向两端是同一种布局
        self.span_nodes = self.nz if span_nodes is None else int(span_nodes)
        self.correlation_shift = int(round(self.span_nodes * float(correlation_shift_frac)))
        # 两端是对称面:法向分量在整个展向上恒为零,不存在展向均值
        self.bounded_span = bool(bounded_span)
        self.field = np.broadcast_to(analytic[:, None, :], (5, self.nz, self.ny)).copy()
        self._bind()

    def _bind(self):
        field = jax.device_put(self.field.copy())
        self.solver.bind_inlet_field(
            self.region_name, field.reshape(5, -1) if self.solver.direct else {self.block: field}
        )

    def samples(self):
        return sample(self.solver.p[self.block], np.int32(self.i_recycle), self.grid.halo)

    def restore_state(self, payload):
        super().restore_state(payload)
        if self.solver.model:
            self.solver.model.models[self.block].parameters['inlet_k'] = self.inlet_k_value

    def update(self, step):
        result = self._rescale(step, *jax.device_get(self.samples()))
        self._bind()
        return result


def synthetic_modes(
    shape_xyz,
    coordinates,
    *,
    length_scales,
    amplitudes,
    delta99,
    boundary_layer_depth=0.75,
    wall_damping=0.08,
    domain=None,
    span='periodic',
    spacing=None,
    rng=None,
    seed=None,
    dtype=np.float64,
):
    """有空间相关性、可复现的启动扰动（仅用于初场，非湍流入口本身）。

    谱合成：u/v/w 各为 Fourier 模态之和，kx/kz >= 1（不含均值模态），幅值谱
    ~ (kx*kz)^(-1/2) 截断到 length_scales 给出的波数带宽；壁面阻尼
    exp(-y/(wall_damping*delta99))，高斯包络中心 0.55*delta99、宽
    boundary_layer_depth*delta99。v 分量附加流向正弦调制使壁面法向速度在两端归零。
    返回 (3, nz, ny, nx) 速度扰动（主机数组）。坐标只取 x、y、z 各一条线，即假定
    块内是张量积网格；y 是到壁面的距离（壁面在 y=0）。

    domain：可选的 dict(x0, lx, z0, lz)——全域的物理原点、流向长度与展向长度。
    多块/分布式下每块只拿到自己的坐标数组，必须传入同一个 domain 并使用相同
    的 rng 种子：波数与相位在全域一致，每块得到的是同一个全局扰动场在本块的
    限制。给出 domain 时不做展向去均值（零均值由 span 的模态选择保证）。

    两条路径的谱与相位不同：
    - 不给 domain（单块 launch.py 的直接调用）：HEAD 的硬截止与顺序相位，只多了防混叠的
      上限（请求的展向模态数超过节点数时不同于 HEAD；M6 算例的参数下只差舍入）。
    - 给出 domain（多块、配置驱动）并给出 seed：幅值谱在带宽处光滑截止（_cutoff），相位
      逐模态生成（_mode_phases）。扰动是坐标与长度的**连续**函数——同一张网格的坐标换一种
      等价写法（整体平移几个周期）时长度之比有 1e-16 量级的差，不能让模态数这种整数翻转。

    span：展向边界的类型。
    - 'periodic'（缺省）：lz 是一个周期的长度。多块网格是节点中心、相邻块共享节点
      的格式，周期方向首尾两个节点是同一个点，lz = 展向范围；不给 domain 时按
      “节点不重复端点”推算（lz = 展向范围 + 一个格距）。kz >= 一个周期内节点数的
      模态在节点上混叠成常数，已排除；其余模态在完整周期上均值为零。
    - 'bounded'：两个端面是物理边界（如 symmetry），lz 是两端面之间的宽度。切向
      分量（u、v）取奇数阶半波 cos(k·π·(z-z0)/lz)（k=1,3,5,…）：端面上法向导数为零；
      法向分量（w）取整波 sin(2k·π·(z-z0)/lz)：端面上 w'=0。两类模态在“两端都算
      节点”的展向网格上的和都为零（半波正弦与偶数阶半波余弦的离散和不为零，不用）。

    y 是到壁面的距离（壁面在 y = 0）。

    求值：sin(px+phase) 对 x、z 两向可分离，先在流向合成 (kx, nx)，再左乘展向
    基函数 (nz, kz)。
    """
    nz, ny, nx = shape_xyz
    x = np.asarray(coordinates[2][0, 0], dtype=dtype)  # (nx,)
    y = np.asarray(coordinates[1][0, :, 0], dtype=dtype)  # (ny,)
    z = np.asarray(coordinates[0][:, 0, 0], dtype=dtype)  # (nz,)
    if domain is None:
        x0, z0 = float(x[0]), float(z[0])
        lx = float(x[-1] - x0)
        lz = float(z[-1] - z0)
        if span == 'periodic':
            lz += float(z[1] - z[0])
    else:
        x0, lx, z0, lz = (float(domain[key]) for key in ('x0', 'lx', 'z0', 'lz'))
    legacy = domain is None  # 单块直接调用:HEAD 的硬截止与顺序相位(外加防混叠上限)
    if legacy:
        kx_max = max(1, int(round(lx / length_scales['x'])))
        kz_max = max(1, int(round(lz / length_scales['z'])))
    else:
        # 截止点不低于一阶模态:相关长度比域还大时只保留一阶,权重不为零(norm 不会是 0)
        ratio_x = max(lx / length_scales['x'], 1.0)
        ratio_z = max(lz / length_scales['z'], 1.0)
        kx_max = max(1, int(np.floor(ratio_x + 0.5)))
        kz_max = max(1, int(np.floor(ratio_z + 0.5)))
    if spacing is None and nz > 1 and z[1] > z[0]:
        spacing = float(z[1] - z[0])
    if spacing is not None and spacing > 0:
        # 展向节点数（periodic：一个周期里 lz/spacing 个节点；bounded：两端面各算一个）。
        # periodic：kz ≥ 节点数的模态在节点上混叠成常数；bounded：切向最高阶
        # 2·kz_max − 1 与法向最高阶 2·kz_max 都要低于两端之间的间隔数，否则法向整波
        # 会混叠成另一个模态
        span_nodes = int(round(lz / spacing)) + (0 if span == 'periodic' else 1)
        kz_max = max(
            1, min(kz_max, span_nodes - 1 if span == 'periodic' else (span_nodes - 2) // 2)
        )
    kx = np.arange(1, kx_max + 1)
    span_waves = np.arange(1, kz_max + 1)
    if span == 'periodic':
        kz = span_waves
        cos_pz = np.cos(2.0 * np.pi * np.outer(kz, z - z0) / lz)  # (kz, nz)
        sin_pz = None
    else:
        kz = 2 * span_waves - 1  # 切向:奇数阶半波
        cos_pz = np.cos(np.pi * np.outer(kz, z - z0) / lz)
        sin_pz = np.sin(2.0 * np.pi * np.outer(span_waves, z - z0) / lz)  # 法向:整波
    weight = 1.0 / (kx[:, None] * kz[None, :]) ** 0.5  # (kx, kz)
    if not legacy:
        weight = (
            weight
            * _cutoff(kx, ratio_x, dtype)[:, None]
            * _cutoff(span_waves, ratio_z, dtype)[None, :]
        )
    norm = float(weight.sum()) ** 0.5
    px = 2.0 * np.pi * np.outer(kx, x - x0) / lx  # (kx, nx)
    sin_px, cos_px = np.sin(px), np.cos(px)
    envelope = np.exp(-(((y - 0.55 * delta99) / (boundary_layer_depth * delta99)) ** 2))
    wall = 1.0 - np.exp(-y / (wall_damping * delta99))
    result = np.zeros((3, nz, ny, nx), dtype=dtype)
    for index in range(3):
        if legacy:
            phase = 2.0 * np.pi * rng.random(weight.shape)  # 每个模态一个相位
        else:
            phase = _mode_phases(seed, index, kx_max, kz_max)
        if index == 1:  # 壁面法向：流向正弦调制使 v 在两端归零
            along = (
                (weight * np.cos(phase)).T @ cos_px - (weight * np.sin(phase)).T @ sin_px
            ) * np.sin(np.pi * (x - x0) / lx)[None, :]
        else:
            along = (weight * np.cos(phase)).T @ sin_px + (weight * np.sin(phase)).T @ cos_px
        basis = sin_pz if (index == 2 and sin_pz is not None) else cos_pz
        field = (
            (basis.T @ along)[:, None, :] * envelope[None, :, None] * wall[None, :, None]
        )  # (nz, ny, nx)
        if domain is None:
            field = field - field.mean(axis=0, keepdims=True)
        result[index] = field / norm * amplitudes[index]
    return result


def _cutoff(orders, ratio, dtype):
    """幅值谱在带宽处的光滑截止。模态阶数 k 与截止点 ratio(长度 / 相关长度)的距离
    s = k − ratio 在 [−1/2, 1/2] 内 smoothstep 过渡,两端之外取 1 / 0。模态集在边界模态
    幅值为零的地方增减,所以扰动是 ratio 的连续函数:任何把实数比值四舍五入成整数模态数的
    规则都有不连续点,换个容差只是把它挪到别处。"""
    t = np.clip(np.asarray(orders, dtype=dtype) - ratio + 0.5, 0.0, 1.0)
    return 1.0 - t * t * (3.0 - 2.0 * t)


def _mode_phases(seed, index, count_x, count_z):
    """各模态的随机相位 (count_x, count_z)。第 (a, b) 个模态的相位只依赖
    (seed, index, a, b),与模态集的大小无关——否则模态数一变,所有模态分到的相位都会变。"""
    children = np.random.SeedSequence([int(seed), int(index)]).spawn(count_x)
    return (
        2.0 * np.pi * np.stack([np.random.default_rng(child).random(count_z) for child in children])
    )


# 独立多块的站点定位、启动谱和接受步回收。几何检查与开发树同序。


INLET_FIELD_TYPES = ('supersonic_inlet', 'turbulent_inlet')


def analytic_profile(y, *, delta99, wall_temperature, freestream, physics, dtype=np.float64):
    """入口解析平均剖面(tanh 族;测试支持函数的物理推广)。

    y 从壁面起算;freestream=[rho,u,v,w,T] 为外缘(与入口 region state
    同源);T(y) 取恢复温度二次式(比热用 physics.cp:
    pressure_denominator 是气体常数 R 不是 cp),rho(y) 等压。返回
    (5, ny) 原始量。"""
    y = np.asarray(y, dtype=dtype)
    rho_e, u_e, v_e, w_e, T_e = (float(v) for v in freestream)
    f = np.tanh(np.arctanh(0.99) * y / float(delta99))
    cp_gas = float(physics.cp)
    recovery = physics.prandtl ** (1 / 3)
    # 恢复温度用**实际外缘** (T_e,u_e)——旧式
    # 硬编码单位外缘在非单位来流下顶部温度会跳变(单位来流数值不变)
    tr = T_e + recovery * 0.5 * u_e * u_e / cp_gas
    T_w = float(wall_temperature)
    # 二次式 T = T_w + (T_aw − T_w)·f + (T_e − T_aw)·f²:f→1 时趋于来流温度 T_e
    # (末项原写成 (1 − tr)·f²,外缘趋向 1 而不是 T_e;单位来流下逐位不变)
    temperature = T_w + (tr - T_w) * f + (T_e - tr) * f * f
    temperature[-1] = T_e  # 外缘端点锁定来流
    density = rho_e * T_e / temperature
    return np.stack([density, u_e * f, v_e * f, w_e * f, temperature])


def _theta_from_profile(mean, y):
    """可压缩动量厚度 θ=∫ (rho u/rho_e u_e)(1-u/u_e) dy,只积到 δ99(非均匀 y
    梯形积分;外缘量用**末三点均值**、99% 首次交点截断——与单块
    _boundary_integral 同口径)。"""
    trapz = getattr(np, 'trapezoid', None) or np.trapz
    rho, u = mean[0], mean[1]
    rho_e = float(np.mean(rho[-3:]))
    u_e = float(np.mean(u[-3:]))
    crossing = np.where(u >= 0.99 * u_e)[0]
    end = int(crossing[0]) + 1 if crossing.size and crossing[0] != 0 else y.size
    integrand = (rho * u) * (u_e - u) / (rho_e * u_e * u_e)
    return float(trapz(integrand[:end], y[:end]))


def _validate_wall_layout(owner, block, regions, wall_temperature):
    grid = owner.mesh.blocks[block].grid
    walls_all = [r for r in regions[block] if r.type == 'wall']
    if len(walls_all) != 1 or walls_all[0].face != 'y-low':
        raise ValueError(
            f'Block {block!r} must have exactly one wall region, the full '
            f'y-low face (got {len(walls_all)} wall regions); dual/partial '
            'wall layouts unsupported; refusing'
        )

    region = walls_all[0]
    if tuple(region.start) != (0, 0) or tuple(region.stop) != (grid.nz, grid.nx):
        raise ValueError(
            f'y-low wall region on {block!r} covers {tuple(region.start)}..'
            f'{tuple(region.stop)}, not the full (nz,nx)={grid.nz, grid.nx} '
            'face (partial wall layouts unsupported); refusing'
        )
    temperature = region.parameters.get('temperature', 0.0)
    if not (
        np.isfinite(temperature)
        and temperature > 0.0
        and abs(float(temperature) - float(wall_temperature))
        <= 1e-12 * max(1.0, abs(float(wall_temperature)))
    ):
        raise ValueError(
            f'the y-low wall on {block!r} must be isothermal with '
            f'temperature == inflow.wall_temperature ({wall_temperature}); '
            f'got {temperature!r} (adiabatic/mismatched walls unsupported); '
            'refusing'
        )


def _station(block, grid, coords, x_recycle, *, split=False):
    """按本块的坐标定位回收截面，保留完整的九列摩擦窗。"""
    h = grid.halo
    x_core = coords[0, h, h, h : h + grid.nx]
    if not np.isfinite(x_core).all():
        raise ValueError('recycle-plane x coordinates are non-finite')
    distance = np.abs(x_core - x_recycle)
    i_recycle = int(np.argmin(distance))
    tolerance = 1e-6 * max(1.0, abs(x_recycle))
    if distance[i_recycle] > tolerance or distance[i_recycle] >= min(
        np.abs(np.diff(x_core)).min() if grid.nx > 1 else 1.0, tolerance
    ):
        reason = (
            'refusing (move the station onto a plane of this block)'
            if split
            else 'refusing (cross-block recycle is not supported in v1 — '
            'move the station into the inlet block)'
        )
        raise ValueError(
            f'x_recycle={x_recycle} not unambiguously on a grid plane of '
            f'{block} (nearest off by {distance[i_recycle]:.3e}); {reason}'
        )
    if not 4 <= i_recycle <= grid.nx - 5:
        raise ValueError(
            f'i_recycle={i_recycle} outside the friction window '
            f'[4, nx-5={grid.nx - 5}] of {block}; refusing'
        )
    return i_recycle, coords[:, h : h + grid.nz, h : h + grid.ny, h + i_recycle]


def _check_y(block, grid, coords, dtype):
    h = grid.halo
    # y 网格必须**仅随 j 变**(整块拉伸切向网格)——
    # 单块核心只持一维 y 核线,解析 τ_w shim 的标量 Δy₁ 也以此为
    # 逐点真值;实测首层间距沿 x 变 1.5× 会让 u_tau 比值在线性剖面
    # 下偏 7%(0.930),静默错标定。容差**随本块 y 幅值缩放**
    # (round2:绝对 1e-9 在缩尺网格上会漏过 50% 的首层变形)
    y_face = coords[1, h : h + grid.nz, h : h + grid.ny, h : h + grid.nx]
    y_scale = max(float(np.abs(y_face).max()), 1e-30 if dtype == np.float32 else 1e-300)
    if not np.allclose(y_face, y_face[:1, :, :1], rtol=1e-9, atol=1e-9 * y_scale):
        raise ValueError(
            f'y-grid on {block} varies along z/x (non-extruded '
            'tangent grid); the recycling core and the resolved-wall '
            'friction shim assume one shared 1-D wall-normal grid; '
            'refusing'
        )


class RecyclingMultiblock:
    def _sample_plane(self, block, coords, x_recycle):
        return block.name, *_station(block.name, block.grid, coords, x_recycle)

    def _make_inflow(self, owner, **options):
        return RecyclingInflow(owner, **options)

    def __init__(self, owner, spec):
        self._owner = owner
        self._mesh = mesh = owner.mesh
        regions = owner.assembly.boundary.regions
        if spec.get('type') != 'recycling':
            raise ValueError('inflow.type must be "recycling"')
        label = spec['label']
        self._label = label
        x_inlet = float(spec['x_inlet'])
        x_recycle = float(spec['x_recycle'])
        # ---- 全局量有限性在任何解析之前(fail closed) ----
        for name, value in (('x_inlet', x_inlet), ('x_recycle', x_recycle)):
            if not np.isfinite(value):
                raise ValueError(f'inflow {name} must be finite (got {value})')
        delta99 = float(spec['delta99_inlet'])
        if not (np.isfinite(delta99) and delta99 > 0):
            raise ValueError('inflow delta99_inlet must be finite positive')
        self.span = str(spec.get('span', 'periodic'))
        self.startup = _startup_spec(spec.get('startup'), delta99)
        self._startup_domain = self._startup_spacing = None  # 展向布局定下来之后再算

        wall_temperature = float(spec['wall_temperature'])
        if not (np.isfinite(wall_temperature) and wall_temperature > 0):
            raise ValueError('inflow wall_temperature must be finite positive')
        # ---- 入口类型按目标 patch:标签只允许出现在
        # x-low 面(其他面上的同名标签会被 bind_inlet_field 用切向形状
        # 误绑/漏绑),且每个目标 patch 的执行区域必须是逐节点入口类型
        if any(p.face != 'x-low' for p in mesh.boundaries if p.label == label):
            raise ValueError(
                f'inflow label {label!r} also appears on non-x-low faces; '
                'v1 recycling requires x-low inlet planes (fix mesh labels)'
            )
        patches = [p for p in mesh.boundaries if p.label == label and p.face == 'x-low']
        if not patches:
            raise ValueError(f'inflow label {label!r} matched no x-low mesh patches')
        candidates = []
        for p in patches:
            block = mesh.blocks[p.block]
            coords = np.asarray(block.coordinates)
            grid = block.grid
            h = grid.halo
            if not (np.isfinite(coords[0]).all()):
                raise ValueError(f'block {p.block} has non-finite X coordinates')
            # 整面定 x 校验(斜面拒绝)——patch 全脸 (nz,ny) 的 x
            # 极差判据(对照标量;旧写法对照首行向量,z 行全同的 y 向倾斜
            # 会漏过)
            plane_x = coords[0, h + p.start[0] : h + p.stop[0], h + p.start[1] : h + p.stop[1], h]
            span = float(plane_x.max() - plane_x.min())
            if span > 1e-9 * max(1.0, abs(float(plane_x.mean()))):
                raise ValueError(
                    f'inflow patch {label} on {p.block} is not a constant-x '
                    f'plane (x spans {span:.3e} over the face); refusing'
                )
            if p.stop[0] - p.start[0] != grid.nz or p.stop[1] - p.start[1] != grid.ny:
                raise ValueError(
                    f'inflow patch {label} on {p.block} must cover the full '
                    f'(nz, ny) face (got {p.stop[0] - p.start[0]}x'
                    f'{p.stop[1] - p.start[1]} vs {grid.nz}x{grid.ny})'
                )
            if abs(float(plane_x[0, 0]) - x_inlet) > 1e-9 * max(1.0, abs(x_inlet)):
                continue
            candidates.append((p, block, coords, grid, h))
        if not candidates:
            raise ValueError(
                f'x_inlet={x_inlet} does not match any x-low face of label '
                f'{label!r}; refusing (v1: inlet plane within one block)'
            )
        if len({c[1].name for c in candidates}) > 1:
            raise ValueError(
                'inlet plane spans multiple blocks; refusing (move the station or the mesh)'
            )
        if len(patches) > 1:
            # 收紧(防静默错绑):v1 恰好一个 x-low 站点——其他
            # x 站点的同名 patch 会被目标循环绑上同一 canonical 场(语义
            # 错误);切向拆分入口(每块部分脸)同样不支持,显式拒绝
            raise ValueError(
                f'inflow label {label!r} appears on {len(patches)} x-low '
                'patches; v1 requires exactly one inlet station '
                '(tangentially split inlet planes are not supported)'
            )
        inlet_patch, block, coords, grid, h = candidates[0]
        inlet_block = block.name
        self._inlet_block = inlet_block
        sample_block, i_recycle, station = self._sample_plane(block, coords, x_recycle)
        # 回收面整面校验+切向网格与入口面**逐节点**一致
        # ——单块核心只持一组 y,采样/插值隐含两面同网格;斜回收面或
        # 相对变形网格(含核线外的内点漂移)会静默错采
        rec_plane = station[0]
        span = float(rec_plane.max() - rec_plane.min())
        if span > 1e-9 * max(1.0, abs(float(rec_plane.mean()))):
            raise ValueError(
                f'recycle plane i={i_recycle} of {sample_block} is not a '
                f'constant-x plane (x spans {span:.3e}); refusing'
            )
        inlet_plane = (slice(h, h + grid.nz), slice(h, h + grid.ny))
        for name, comp in (('y', 1), ('z', 2)):
            inlet_grid = coords[comp, inlet_plane[0], inlet_plane[1], h]
            rec_grid = station[comp]
            if not np.allclose(inlet_grid, rec_grid, rtol=0.0, atol=1e-9):
                raise ValueError(
                    f'recycle plane {name}-grid differs from the inlet plane '
                    f'on {inlet_block}; refusing (single-block core assumes '
                    'one shared wall-normal grid)'
                )
        _check_y(inlet_block, grid, coords, owner.dtype)
        # ---- 同标签全部目标块预检(防静默错绑) ----
        # 目标 = 该标签的所有 x-low patch;逐块校验全脸 + 执行类型 +
        # 切向网格一致(在任何 bind 之前;全部在全局元数据上完成)
        source_y = coords[1, h, h : h + grid.ny, h]
        source_z = coords[2, h : h + grid.nz, h, h]  # 整条 z 核线
        for p in patches:
            target = mesh.blocks[p.block]
            tgrid = target.grid
            tcoords = np.asarray(target.coordinates)
            th = tgrid.halo
            covering = [
                r
                for r in regions[p.block]
                if r.face == p.face
                and not any(
                    a < pa or b > pb for a, b, pa, pb in zip(r.start, r.stop, p.start, p.stop)
                )
            ]
            types = {r.type for r in covering}
            if not covering or not types <= set(INLET_FIELD_TYPES):
                raise ValueError(
                    f'inflow label {label!r} on {p.block} {p.face} executes '
                    f'as region types {sorted(types) or ["<none>"]}; '
                    'per-node inlet fields require '
                    'supersonic_inlet/turbulent_inlet (fix boundary_mapping)'
                )
            if (tgrid.nz, tgrid.ny) != (grid.nz, grid.ny):
                raise ValueError(
                    f'inflow target block {p.block} has (nz,ny)='
                    f'({tgrid.nz},{tgrid.ny}) != inlet ({grid.nz},{grid.ny}); '
                    'refusing (same-label blocks must share the tangent grid)'
                )
            t_y = tcoords[1, th, th : th + tgrid.ny, th]
            t_z = tcoords[2, th : th + tgrid.nz, th, th]
            if not (
                np.allclose(t_y, source_y, rtol=0.0, atol=1e-9)
                and np.allclose(t_z, source_z, rtol=0.0, atol=1e-9)
            ):
                raise ValueError(
                    f'inflow target block {p.block} tangent grid differs '
                    'from the inlet block; refusing (field would silently '
                    'misbind)'
                )
        # ---- 墙布局契约 ----
        _validate_wall_layout(owner, inlet_block, regions, wall_temperature)
        # ---- y 壁面核线(入口面;严格递增、起于壁——平移到 0 基) ----
        y_line = np.asarray(coords[1, h, h : h + grid.ny, h], dtype=owner.dtype)
        y_wall = y_line - y_line[0]
        if not np.all(np.diff(y_wall) > 0):
            raise ValueError('inflow y core line must be strictly increasing')
        # ---- 解析族 + 目标量(δ 为输入) ----
        freestream = spec.get('freestream')
        if freestream is None:
            covering = [
                r
                for r in regions[inlet_block]
                if r.face == inlet_patch.face
                and not any(
                    a < pa or b > pb
                    for a, b, pa, pb in zip(r.start, r.stop, inlet_patch.start, inlet_patch.stop)
                )
            ]
            state = next((r.parameters['state'] for r in covering if 'state' in r.parameters), None)
            if state is None:
                raise ValueError(
                    f'no supersonic_inlet/turbulent_inlet state on the '
                    f'{label!r} patch of {inlet_block} to source the '
                    'freestream; provide inflow.freestream explicitly'
                )
            freestream = state
        freestream = [float(v) for v in freestream]
        analytic = analytic_profile(
            y_wall,
            delta99=delta99,
            wall_temperature=wall_temperature,
            freestream=freestream,
            physics=owner.configuration.physics,
            dtype=owner.dtype,
        )
        if not np.isfinite(analytic).all() or analytic[0].min() <= 0 or analytic[4].min() <= 0:
            raise ValueError('analytic inlet profile is non-physical; refusing')
        theta = spec.get('theta_inlet')
        theta = float(theta) if theta is not None else _theta_from_profile(analytic, y_wall)
        passthrough = {
            k: v
            for k, v in spec.items()
            if k
            not in (
                'type',
                'label',
                'x_inlet',
                'x_recycle',
                'delta99_inlet',
                'theta_inlet',
                'wall_temperature',
                'freestream',
                'startup',
                'span',
            )
        }
        passthrough.setdefault('dt_nominal', owner.configuration.dt)
        nodes, bounded = _span_layout(mesh, inlet_block, self.span)
        if self.startup is not None:
            self._set_startup_domain(mesh, inlet_block, nodes, bounded)
        if bounded:
            # 两端是物理边界的展向:不做半周期平移(会把一侧端面的脉动搬到另一侧);
            # 法向分量的展向均值恒为零
            passthrough['correlation_shift_frac'] = 0.0
            passthrough['bounded_span'] = True
        else:
            passthrough['span_nodes'] = nodes
        self.inflow = self._make_inflow(
            owner,
            block=inlet_block,
            region_name=label,
            i_recycle=i_recycle,
            y_wall=y_wall,
            analytic_mean=analytic,
            wall_temperature=wall_temperature,
            delta99_initial=delta99,
            theta_initial=theta,
            freestream=freestream,
            **passthrough,
        )
        # 初次绑定用解析剖面，并在首次边界刷新前施加指定的外缘上洗。
        upwash = self.inflow.outer_upwash_velocity
        if upwash is not None:
            center = self.inflow.freestream_start_frac * delta99
            width = max(self.inflow.freestream_width_frac * delta99, 1e-9)
            taper = 0.5 * (1.0 - np.tanh((y_wall - center) / width))
            analytic[2] = analytic[2] * taper + (1.0 - taper) * (
                freestream[0] * upwash / analytic[0]
            )
            analytic[2, 0] = 0.0
            analytic[1:4, -1] = freestream[1], upwash, 0.0
            self.inflow.field[:] = analytic[:, None, :]
            self.inflow._bind()
        self.owner_rank_block = inlet_block
        self.update_every = self.inflow.update_every

    def _set_startup_domain(self, mesh, inlet_block, nodes, bounded):
        """启动扰动的全域参数。展向长度按首尾是否同一个节点取:同一个节点(多块网格共享
        节点的格式)时坐标范围就是周期;两个不同节点(不重复端点)时范围差一个格距,补上。
        对称面的两端取两个端面之间的宽度。"""
        same_ends = bounded or nodes != mesh.blocks[inlet_block].grid.nz
        self._startup_domain, self._startup_spacing = _startup_domain(mesh, inlet_block, same_ends)

    def startup_field(self, name, shape):
        """块 name 核心区上的启动扰动 (3, nz, ny, nx)（宿主数组）。各块用同一个
        全域 domain 与种子求值，得到的是同一个全局扰动场在本块的限制；未配置
        startup 或该块不在网格里时返回 None。壁面阻尼按**入口块壁面**的高度计算：
        平壁平板（所有块共用一面壁）精确；壁面不等高时只是启动种子的近似——低于
        入口壁面的节点扰动为 0。"""
        if self.startup is None or name not in self._mesh.blocks:
            return None

        block = self._mesh.blocks[name]
        coords, h = np.asarray(block.coordinates), block.grid.halo
        core = coords[:, h:-h, h:-h, h:-h]  # (X, Y, Z), nz, ny, nx
        inlet, hi = (
            self._mesh.blocks[self._inlet_block],
            self._mesh.blocks[self._inlet_block].grid.halo,
        )
        wall_y = float(np.asarray(inlet.coordinates)[1, hi, hi, hi])
        spec = self.startup
        return synthetic_modes(
            shape,
            (core[2], np.maximum(core[1] - wall_y, 0.0), core[0]),
            seed=int(spec['seed']),
            length_scales=spec['length_scales'],
            amplitudes=spec['amplitudes'],
            delta99=spec['delta99'],
            domain=self._startup_domain,
            span=self.span,
            spacing=self._startup_spacing,
            dtype=self._owner.dtype,
        )

    def update(self, step):
        if step % self.update_every == 0:
            self.inflow.update(step)
            self._owner.stamp = None

    # 恢复分片存档时会切换入口对象，始终使用当前对象的存档方法。
    state_payload = property(attrgetter('inflow.state_payload'))
    validate_payload = property(attrgetter('inflow.validate_payload'))
    restore_state = property(attrgetter('inflow.restore_state'))


def _startup_spec(section, delta99):
    """inflow.startup 配置段：amplitudes=(au, av, aw)、length_scales={x, z}（与速度、
    delta99 同单位）、seed（可选）。未给出时返回 None——初场保持原样。"""
    if not section:
        return None
    scales = section['length_scales']
    return dict(
        amplitudes=[float(value) for value in section['amplitudes']],
        length_scales=dict(x=float(scales['x']), z=float(scales['z'])),
        delta99=float(delta99),
        seed=int(section.get('seed', 20261113)),
    )


def _span_layout(mesh, block, span):
    """入口块展向两端的布局 → (展向独立节点数, 是否是对称面)。两个端面各自整面被恒等切向映射
    的自连接(两个面片索引范围相同、切向变换为恒等)接成周期时,首尾是同一个节点,独立节点数
    nz − 1;没有这样的连接时是 nz。span = 'bounded' 表示两个端面都是对称面。"""
    grid = mesh.blocks[block].grid
    faces = {
        'z-low': np.zeros((grid.ny, grid.nx), dtype=bool),
        'z-high': np.zeros((grid.ny, grid.nx), dtype=bool),
    }
    for connection in mesh.connections:
        for patch, partner in (
            (connection.left, connection.right),
            (connection.right, connection.left),
        ):
            if (
                patch.block == block
                and partner.block == block
                and patch.face in faces
                and partner.face in faces
                and tuple(patch.start) == tuple(partner.start)
                and tuple(patch.stop) == tuple(partner.stop)
                and tuple(connection.tangential_permutation) == (0, 1)
                and tuple(connection.tangential_signs) == (1, 1)
            ):
                (j0, i0), (j1, i1) = tuple(patch.start), tuple(patch.stop)
                faces[patch.face][j0:j1, i0:i1] = True
    whole = bool(faces['z-low'].all() and faces['z-high'].all())
    return grid.nz - int(whole), span == 'bounded'


def _startup_domain(mesh, inlet_block, same_ends=True):
    """启动扰动用的全域参数 dict(x0, lx, z0, lz) 与展向最小格距。x 取各块核心区的整体范围;
    z 的长度、原点与格距只取入口块——各块的展向坐标可以相差整数个周期(同一周期网格的等价
    表示),也可以有不同的舍入,对所有块取范围或取最细格距都会让结果随别的块改变。展向长度
    取入口块的展向坐标范围——same_ends 为真(周期方向首尾是同一个节点,或两端是对称面)时
    范围就是长度;same_ends 为假(首尾是两个不同节点,不重复端点)时范围差一个格距,补上。"""
    x_low, x_high, z_low, z_high, gap = np.inf, -np.inf, np.inf, -np.inf, None
    for name, block in mesh.blocks.items():
        coords, grid = np.asarray(block.coordinates), block.grid
        h = grid.halo
        x_line = coords[0, h, h, h : h + grid.nx]
        x_low, x_high = min(x_low, float(x_line.min())), max(x_high, float(x_line.max()))
        if name == inlet_block:
            z_line = coords[2, h : h + grid.nz, h, h]  # 入口块的核心节点(含两端的共享节点)
            z_low, z_high = float(z_line.min()), float(z_line.max())
            gaps = np.abs(np.diff(z_line))  # 索引方向可以相反
            gap = float(gaps.min()) if gaps.size else None
    lz = z_high - z_low
    if not same_ends:
        lz += gap  # 不重复端点:补上末尾那一个格距
    return dict(x0=x_low, lx=x_high - x_low, z0=z_low, lz=lz), gap


@jax.jit
def perturb_conservative(q, velocity, gas):
    p = flow_vars.primitive(q, gas)
    return flow_vars.conservative(p.at[1:4].add(velocity), gas)


def apply_startup(controller, fields, *, conservative=False):
    if controller is None or controller.startup is None:
        return fields
    result = {}
    for name, field in fields.items():
        perturbation = controller.startup_field(name, field.shape[1:])
        field = jnp.asarray(field, controller._owner.dtype)
        delta = jnp.asarray(perturbation, field.dtype)
        result[name] = (
            perturb_conservative(field, delta, controller._owner.gas)
            if conservative
            else field.at[1:4].add(delta)
        )
    return result


def attach(solver, config):
    spec = (config or {}).get('inflow')
    return RecyclingMultiblock(solver, spec) if spec else None


# 分面合成入口。全域枚举模态，按区域在设备上沿模态轴收缩。
@jax.jit
def synthesize(state, amplitudes, spatial, omega, phase, envelope, time):
    # 每个速度分量独立收缩。所有谱表均为动态输入，禁止 TF32 乘积。
    tau = jnp.sin(omega * time + phase)
    line = jnp.einsum('cm,cmn->cn', tau, spatial, precision=jax.lax.Precision.HIGHEST)
    velocity = state[1:4, None, None] + (amplitudes[:, None] * line)[:, :, None] * envelope
    shape = velocity.shape[1:]
    return jnp.concatenate(
        (jnp.broadcast_to(state[0], shape)[None], velocity, jnp.broadcast_to(state[4], shape)[None])
    )


def _core_lines(block, face):
    """入口面上 (z核线, y核线):分量序 (X,Y,Z),轴序 (z,y,x)。"""
    coordinates = np.asarray(block.coordinates)
    grid = block.grid
    halo = grid.halo
    x_index = (grid.shape[2] - 1) if face.endswith('high') else 0
    z_line = coordinates[2, halo : halo + grid.shape[0], halo, halo + x_index]
    y_line = coordinates[1, halo, halo : halo + grid.shape[1], halo + x_index]
    return z_line, y_line


class _RegionPlan:
    """一个 turbulent_inlet 区域的预计算表与设备缓冲。"""

    def __init__(
        self,
        name,
        block,
        face,
        start,
        stop,
        coordinates,
        grid,
        halo,
        x_index,
        inlet,
        array=jnp.asarray,
    ):
        self.name = name
        self.block = block
        self.face = face
        self.start, self.stop = tuple(start), tuple(stop)
        span = coordinates[2, halo + start[0] : halo + stop[0], halo + start[1], halo + x_index]
        wall = coordinates[1, halo + start[0], halo + start[1] : halo + stop[1], halo + x_index]
        self.n_span, self.n_wall = span.size, wall.size
        # 整面张量积校验(round23 A4):区域矩形内 Z 平面逐行一致、
        # Y 平面逐列一致(不只是首尾线)
        z_plane = coordinates[
            2, halo + start[0] : halo + stop[0], halo + start[1] : halo + stop[1], halo + x_index
        ]
        y_plane = coordinates[
            1, halo + start[0] : halo + stop[0], halo + start[1] : halo + stop[1], halo + x_index
        ]
        # Z 逐列一致(不随 y 变);Y 逐行一致(不随 z 变)
        if not (
            np.allclose(z_plane, z_plane[:, 0:1], rtol=0.0, atol=1e-12)
            and np.allclose(y_plane, y_plane[0:1], rtol=0.0, atol=1e-12)
        ):
            raise NotImplementedError(
                f'turbulent_inlet plane {block}:{face} is not tensor-product '
                '(tangent coordinates vary with the other tangent)'
            )
        del z_plane, y_plane
        # 空间表 (3, M, n_span) = 谱权 × cos(kz·(z-z0) + 空间相位)
        # (round23 A2:谱权乘在 cos 外,不再混入相位)
        argument = inlet.kz_argument[:, None] * (span - inlet.z0)[None, :]
        self.spatial = array(
            inlet.mode_weight[None, :, None]
            * np.cos(argument[None] + inlet.phase_spatial.T[:, :, None])
        )
        self.omega = array(inlet.omega)
        self.phase_t = array(inlet.phase_temporal.T)  # (3, M)
        # 包络(距壁高度)与常量行
        height = wall - inlet.y_wall
        envelope = np.exp(
            -(((height - 0.55 * inlet.delta99) / (inlet.bl_depth * inlet.delta99)) ** 2)
        ) * (1.0 - np.exp(-height / (inlet.wall_damping * inlet.delta99)))
        self.envelope = array(envelope)


class SyntheticTurbulentInlet:
    """turbulent_inlet 区域的逐节点入口场生成与绑定。"""

    def __init__(self, solver, full_topology, boundary_config):
        self.solver = solver
        labels = {
            label
            for label, spec in boundary_config.items()
            if spec.get('type') == 'turbulent_inlet'
        }
        if not labels:
            raise ValueError(
                'SyntheticTurbulentInlet requires a '
                "boundary_mapping entry of type 'turbulent_inlet'"
            )
        params = boundary_config[sorted(labels)[0]].get('parameters') or {}
        for label in sorted(labels):
            if (boundary_config[label].get('parameters') or {}) != params:
                raise ValueError(
                    f'All turbulent_inlet labels must share identical parameters: {sorted(labels)}'
                )
        self.state = np.asarray(params['state'], dtype=solver.dtype)
        if self.state.shape != (5,):
            raise ValueError('turbulent_inlet state must be (rho,u,v,w,T)')
        scales = params.get('length_scales') or {}
        self.amplitudes = np.asarray(
            params.get('amplitudes', (0.05, 0.025, 0.025)), dtype=solver.dtype
        )
        if (
            self.amplitudes.shape != (3,)
            or np.any(self.amplitudes < 0)
            or not np.isfinite(self.amplitudes).all()
        ):
            raise ValueError('amplitudes must be 3 nonnegative finite values')
        self.delta99 = float(params.get('delta99', 1.0))
        self.u_conv = float(params.get('u_convection', float(self.state[1])))
        self.bl_depth = float(params.get('boundary_layer_depth', 0.75))
        self.wall_damping = float(params.get('wall_damping', 0.08))
        for name, value in (
            ('delta99', self.delta99),
            ('u_convection', self.u_conv),
            ('boundary_layer_depth', self.bl_depth),
            ('wall_damping', self.wall_damping),
        ):
            if not np.isfinite(value) or value <= 0:
                raise ValueError(
                    f'turbulent_inlet {name} must be positive and finite (got {value})'
                )
        length_x = float(scales.get('x', 1.0))
        length_z = float(scales.get('z', 1.0))
        for name, value in (('length_scales.x', length_x), ('length_scales.z', length_z)):
            if not np.isfinite(value) or value <= 0:
                raise ValueError(
                    f'turbulent_inlet {name} must be positive and finite (got {value})'
                )
        self.seed = int(params.get('seed', 0))

        # 入口 patch(x 法向)+ 核线;张量积可分离性校验
        patches = [p for p in full_topology.boundaries if p.label in labels]
        if not patches:
            raise ValueError('turbulent_inlet labels matched no mesh patches')
        blocks = full_topology.blocks
        span_all, wall_all = [], []
        for p in patches:
            if boundary_ops.FACES.index(p.face) // 2 != 0:
                raise NotImplementedError(
                    'turbulent_inlet requires x-normal inlet faces; '
                    f'patch {p.block}:{p.face} is not'
                )
            block = blocks[p.block]
            z_line, y_line = _core_lines(block, p.face)
            coordinates = np.asarray(block.coordinates)
            grid = block.grid
            halo = grid.halo
            x_index = (grid.shape[2] - 1) if p.face.endswith('high') else 0
            z_other = coordinates[
                2, halo : halo + grid.shape[0], halo + grid.shape[1] - 1, halo + x_index
            ]
            y_other = coordinates[
                1, halo + grid.shape[0] - 1, halo : halo + grid.shape[1], halo + x_index
            ]
            if not (
                np.allclose(z_line, z_other, rtol=0.0, atol=1e-12)
                and np.allclose(y_line, y_other, rtol=0.0, atol=1e-12)
            ):
                raise NotImplementedError(
                    'turbulent_inlet requires tensor-product inlet planes '
                    f'(tangent lines must not vary with the other tangent): '
                    f'{p.block}:{p.face}'
                )
            # 全局带按 patch 范围取(round24 A4:整块核线会把 patch 外的
            # 展向范围也算进 Lz)
            # round25 A4: 取 patch 矩形自身的线(Z[:,0]/Y[0,:]),
            # 不用块首线(中间行翘曲时首线不代表 patch 内坐标)
            span_all.append(
                coordinates[
                    2, halo + p.start[0] : halo + p.stop[0], halo + p.start[1], halo + x_index
                ]
            )
            wall_all.append(
                coordinates[
                    1, halo + p.start[0], halo + p.start[1] : halo + p.stop[1], halo + x_index
                ]
            )
            # 物理 x 法向校验:面上 X 坐标须为常值(拒 X=ξ+y 剪切面)
            x_plane = coordinates[
                0,
                halo + p.start[0] : halo + p.stop[0],
                halo + p.start[1] : halo + p.stop[1],
                halo + x_index : halo + x_index + 1,
            ]
            if not np.allclose(x_plane, x_plane[0, 0, 0], rtol=0.0, atol=1e-12):
                raise NotImplementedError(
                    f'turbulent_inlet face {p.block}:{p.face} is not '
                    'physically x-normal (X varies on the face)'
                )
        span_union = np.concatenate(span_all)
        wall_union = np.concatenate(wall_all)
        self.z0 = float(span_union.min())
        self.lz = float(span_union.max() - span_union.min())  # 核线全域=周期
        if self.lz <= 0:
            raise ValueError('turbulent_inlet spanwise extent is degenerate')
        self.y_wall = float(wall_union.min())

        # 模态表:相位均匀 [0,2π);kz 展向波数,kx 时间频率阶
        rng = np.random.default_rng(self.seed)
        kz_max = max(1, int(round(self.lz / length_z)))
        kx_max = max(1, int(round(self.lz / length_x)))
        weight, omega, phase_s, phase_t, kz_list = [], [], [], [], []
        for kx in range(1, kx_max + 1):
            for kz in range(1, kz_max + 1):
                weight.append(1.0 / (kx * kz) ** 0.5)
                omega.append(2.0 * np.pi * kx * self.u_conv / self.lz)
                draws = rng.random(6) * (2.0 * np.pi)
                phase_s.append(draws[0::2])
                phase_t.append(draws[1::2])
                kz_list.append(kz)
        self.omega = np.asarray(omega)
        self.phase_temporal = np.asarray(phase_t)
        self.kz_argument = 2.0 * np.pi * np.asarray(kz_list) / self.lz
        self.mode_weight = np.asarray(weight) / sum(weight) ** 0.5
        self.phase_spatial = np.asarray(phase_s)  # (M,3) 纯相位
        self._last_t = None
        self._prepare(solver, patches)

    def _prepare(self, solver, patches):
        self._state_gpu = jnp.asarray(self.state)
        self._amplitudes_gpu = jnp.asarray(self.amplitudes)
        # 本地无入口区域时只更新时刻并清刷新戳。
        # 只给映射里标签的 patch 覆盖到的区域建计划:回收控制器占用的 turbulent_inlet 标签不在映射里,
        # 它的区域不再留缓冲、也不再绑定(区域名里没有标签,按块、面和切向矩形与 patch 的重叠判断)
        self.regions = self._plans(solver, patches, jnp.asarray)

    def _plans(self, solver, patches, array):
        plans = []
        for name in solver.bc:
            for region in solver.bc[name].regions:
                if region.type != 'turbulent_inlet':
                    continue
                if not any(
                    p.block == name
                    and p.face == region.face
                    and all(
                        a0 < b and a < b0
                        for a, b, a0, b0 in zip(region.start, region.stop, p.start, p.stop)
                    )
                    for p in patches
                ):
                    continue
                block = solver.mesh.blocks[name]
                grid = block.grid
                coordinates = np.asarray(block.coordinates)
                x_index = (grid.shape[2] - 1) if region.face.endswith('high') else 0
                plans.append(
                    _RegionPlan(
                        region.name,
                        name,
                        region.face,
                        region.start,
                        region.stop,
                        coordinates,
                        grid,
                        grid.halo,
                        x_index,
                        self,
                        array,
                    )
                )
        return plans

    def update(self, t):
        if self._last_t == t:
            return
        self._last_t = t
        self.solver.stamp = None
        for plan in self.regions:
            plan.buffer = synthesize(
                self._state_gpu,
                self._amplitudes_gpu,
                plan.spatial,
                plan.omega,
                plan.phase_t,
                plan.envelope,
                self.solver.dtype(t),
            )
            self.solver.bc[plan.block].bind_inlet_field(plan.name, plan.buffer.reshape(5, -1))


def inlet_target_time(solver):
    """本步入口场求值时刻(与 solver.step 的实际 dt 同源,含 end_time 截断)。

    BDF2 步内全部求值用 f(end);SSPRK3/稳态用 f(t_n)(分步常值,
    v1 recycling 接受步契约)。
    """
    if solver.mode != 'steady' and solver.options['time_method'] == 'BDF2_DPLUR':
        remaining = solver.configuration.end_time - solver.time
        dt = min(solver.configuration.dt, remaining)
        return solver.time + dt
    return solver.time


def attach_synthetic(solver, full_topology, boundary_config):
    """构造并绑定 t=solver.time 的合成湍流入口;无该类边界返回 None。"""
    if not any(spec.get('type') == 'turbulent_inlet' for spec in boundary_config.values()):
        return None
    inlet = SyntheticTurbulentInlet(solver, full_topology, boundary_config)
    inlet.update(solver.time)
    return inlet
