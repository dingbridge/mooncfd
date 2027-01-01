"""湍流输运、闭合、对主流场的反馈和模型诊断。"""

from functools import lru_cache, partial
from types import SimpleNamespace
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

from . import backend as runtime_backend
from . import bc as boundary_ops
from . import bc_plan
from . import config as settings_api
from . import exchange as exchanges
from . import flux as flux_ops
from . import grid as mesh_grid
from . import variables as flow_vars
from . import viscous as viscous_ops
from . import wmles

# 原有壁面模型公开入口直接绑定到 wmles。
from .wmles import (
    EquilibriumWallModel as EquilibriumWallModel,
    Wall as Wall,
    WallCoupling as WallCoupling,
    WallModelFailure as WallModelFailure,
    WallModelSolution as WallModelSolution,
    build as build,
    columns as columns,
    dot as dot,
    equilibrium as equilibrium,
    face_flux as face_flux,
    finite_solution as finite_solution,
    geometry as geometry,
    input_checks as input_checks,
    integrate as integrate,
    molecular_guess as molecular_guess,
    positive_batch as positive_batch,
    replace_flux as replace_flux,
    replay as replay,
    sample_wall as sample_wall,
    shoot as shoot,
    viscosity as viscosity,
    wall_arguments as wall_arguments,
    wall_rhs as wall_rhs,
)


# 模型组的准备、交换、闭合、反馈、扩散和发布。
@jax.jit
def padded_group(group, rho, indices):
    if rho.ndim == group.ndim:
        rho = rho[0]
    return boundary_ops.pad(group / rho, indices)


halo = jax.jit(boundary_ops.pad)


@jax.jit
def flow_fields(p, geo, vg, gas):
    h = (p.shape[-1] - geo.inverse.shape[-1]) // 2
    core = p[:, h:-h, h:-h, h:-h]
    return viscous_ops.physical_gradients(p, geo, vg), flow_vars.properties(core, gas)[2]


@jax.jit
def molecular(p, grad, mu, gas):
    h = (p.shape[-1] - mu.shape[-1]) // 2
    return viscous_ops.constitutive(p[:, h:-h, h:-h, h:-h], grad, mu, gas)[:2]


@jax.jit
def direct_molecular(rhs, p, grad, mu, geo, vg, gas, indices):
    """直接单块先累加分子项。后续闭合共用梯度，壁面直接取已延拓的张量。"""
    h = (p.shape[-1] - mu.shape[-1]) // 2
    stress, energy = molecular(p, grad, mu, gas)
    tensor = viscous_ops.pack_tensor(stress, energy, grad, mu, vg, indices, h)
    return viscous_ops.add_viscous(rhs, tensor, geo, vg, p, gas), tensor


@jax.jit
def feedback_tensor(p, grad, mu, stress, energy, mut, vg, indices, gas, heat, wall, direct):
    """多块合并两项后交换。壁面只保留各自的四分量面通量。"""
    h = (p.shape[-1] - grad.shape[-1]) // 2
    viscosity = mut
    conductivity = None
    if direct is None:
        tau, thermal = molecular(p, grad, mu, gas)
        if wall is not None:
            laminar = viscous_ops.wall_samples(tau, thermal, grad, mu, vg, indices, wall[0])
            subgrid = viscous_ops.wall_samples(stress, energy, grad, mut, vg, indices, wall[0])
        stress += tau
        energy += thermal
        viscosity = mu + mut
        conductivity = mu * gas.heat + mut * heat
    tensor = viscous_ops.pack_tensor(stress, energy, grad, viscosity, vg, indices, h, conductivity)
    faces = None
    if wall is not None:
        if direct is not None:
            stencil = wall[0][0]
            laminar = viscous_ops.sample_tensor(direct, stencil)
            subgrid = viscous_ops.sample_tensor(tensor, stencil)
        faces = (
            wmles.face_flux(laminar, p, gas.heat, wall),
            wmles.face_flux(subgrid, p, heat, wall),
        )
    return tensor, faces


@jax.jit
def feedback(rhs, tensor, geo, vg, p, gas, heat, source):
    base = jnp.zeros_like(rhs).at[4].set(-source[0])
    return viscous_ops.add_viscous(base, tensor, geo, vg, p, gas._replace(heat=heat))


@jax.jit
def valid(q):
    return jnp.all(jnp.isfinite(q) & (q >= 0))


def flux_signs(axes, dtype, xp=np):
    """法向扩散系数不变，交叉项和通量按 x、y、z 的方向取符号。"""
    xyz = axes[::-1]
    return xp.asarray(((1, 1, 1), xyz, xyz), dtype)[..., None, None, None]


def _logical_flux(fields, signs):
    for n, axes in signs.items():
        if axes != (1, 1, 1):
            v = fields[n]
            fields[n] = v * flux_signs(axes, v.dtype, jnp)


class TransportGroup:
    """单卡和多卡共用模型选择、物性参数和存档标识。"""

    def __init__(self, selection, initial, viscous):
        self.initial = initial or {}
        choice = selection if isinstance(selection, str) else selection['choice']
        self.spec = settings_api.groups_entry(choice, freestream=initial)
        self.parameters = self.spec['parameters']
        if isinstance(selection, dict):
            self.parameters.update(selection.get('parameters') or {})
        self.name = self.spec['name']
        self.variables = tuple(self.spec['variables'])
        self.kw = self.name == 'kw'
        self.resolved, self.wall = settings_api.model_parameters(self.spec)
        if not viscous:
            model = 'k-omega' if self.kw else 'LES_KSGS'
            raise ValueError(model + ' requires molecular viscosity enabled')

    def constants_for(self, gas, dtype):
        """在主机按求解精度组装一次。设备放置由各自的求解器决定。"""
        cast = np.dtype(dtype).type
        p = self.resolved
        controls = ('closure_variant', 'coefficient_mode', 'dynamic_moments_mixed', 'enabled')
        constants = {k: cast(v) for k, v in p.items() if k not in controls}
        constants['cp'] = cast(gas.cp)
        prt = p['prt' if self.kw else 'Prt']
        wall = floor = None
        if self.kw:
            constants.update(
                legacy=np.bool_(p.get('closure_variant') == 'legacy'),
                diffusivity_factor=cast(max(4.0 / 3.0, gas.gamma / prt)),
            )
            wall = np.asarray((p['wall_omega'], p['beta0']), dtype)
        elif p['coefficient_mode'] == 'dynamic':
            floor = cast(p['dynamic_k_floor'] ** 1.5)
        return constants, cast(gas.cp / prt), wall, floor

    def inlet(self, model, block=None):
        # 回收入口续算时只更新入口参数发生变化的块。
        p = model.parameters
        key = (p['inlet_k'], p['inlet_omega']) if self.kw else (p['inlet_k'],)
        if getattr(model, '_inlet_key', None) != key:
            values = np.asarray(key, self.owner.dtype)
            model.inlet = (
                jax.device_put(values) if block is None else self.placement.upload(block, values)
            )
            model._inlet_key = key
        return model.inlet

    def identity(self):
        model = self.spec['model']
        parameters = self.sample.parameters if self.owner.direct else self.parameters
        return {
            self.name: dict(
                model=model,
                version=settings_api.VERSIONS[model],
                variables=list(self.variables),
                parameters=parameters,
            )
        }


class Coupling(TransportGroup):
    """单设备上的输运组，支持直接单块和多块。"""

    def __init__(self, s, selection, initial):
        super().__init__(selection, initial, s.options['viscous'])
        self.owner = s
        self.flux_signs = {} if s.direct else s.assembly.boundary.signs
        params = self.resolved
        self.models = {}
        self.group_q, self.group_eval, self.group_rhs = {}, {}, {}
        self.constants, self.heat, self.wall_factor, floor = jax.device_put(
            self.constants_for(s.configuration.physics, s.dtype)
        )
        self._pin_order = jax.device_put(np.bool_(not s.direct))
        self._pin_faces = jax.device_put(
            tuple(
                np.int32(-1 if s.direct or s.merged else i)
                for i in range(1 if s.direct else len(s.owners))
            )
        )
        distances = (
            wall_distances(s.assembly.geometry, s.bc) if self.spec['model'] == 'KOMEGA_SST' else {}
        )
        all_faces = bc_plan.conservative_open(
            tuple(r for b in s.bc.values() for r in b.regions)
        )
        for n, g in s.assembly.geometry.items():
            areas = None
            if s.interface_curved:
                areas = {
                    (n, a): jnp.stack(flux_ops.end_area(s.metrics[n][a]), axis=1).reshape(3, 2, -1)
                    for a in range(3)
                }
            block = SimpleNamespace(
                configuration=SimpleNamespace(grid=g.grid),
                block_name=n,
                endpoint_regions=s.bc[n].regions,
                _conservative_open=all_faces,
                boundary_area=areas,
            )
            convection = ScalarConvection(block)
            if s.direct:
                closed = [not v for v in g.periodic for _ in range(2)]
            else:
                closed = [s.assembly.boundary.closure_masks[n, f] for f in mesh_grid.FACES]
            plan = boundary_plan(g, block.endpoint_regions, closed, self.kw)
            self.models[n] = SimpleNamespace(
                parameters=dict(params),
                distance=distances.get(n),
                delta=None
                if self.kw
                else filter_width(
                    s.geo[n].inverse, s.dtype(np.prod(g.spacing)), self.constants['delta_scale']
                ),
                convection=convection,
                endpoints=convection.plan(s.dtype),
                boundary=plan,
                area=None if areas is None else tuple(areas.values()),
                work={},
            )
        self.sample = next(iter(self.models.values()))
        self.couplings = {}
        if self.wall is not None:
            self.couplings = wmles.build(s, self.models, self.wall)
        self.wall_stencils = {n: c.face_stencil for n, c in self.couplings.items() if c.count}
        self.dynamic = None
        if params.get('coefficient_mode') == 'dynamic':
            self.dynamic = Dynamic(s, self.models, params, floor_power=floor)

    def prepare(self, q, groups):
        s = self.owner
        fields = dict(groups)
        # 隐式求值在外层 jit 内追踪，面号和次序是该图中的标量。
        faces = getattr(self, '_pin_faces', None)
        for i, owners in enumerate([None] if s.direct else s.owners):
            for n, m in self.models.items():
                fields[n] = pin_transport(
                    fields[n],
                    q[n],
                    s.p[n],
                    s.gas,
                    m.boundary._replace(ends=None, projection=()),
                    self.inlet(m),
                    self.wall_factor,
                    faces[i] if faces is not None else np.int32(-1 if s.direct or s.merged else i),
                    self._pin_order if faces is not None else np.bool_(not s.direct),
                )
            if not s.direct:
                fields = s.exchange(s.publication, s.exchange(owners, fields))
        self.group_eval = fields
        return fields

    def initialize(self, groups, *, loaded=False):
        s = self.owner
        if groups is None:
            values = np.asarray(settings_api.uniform_values(self.spec, self.initial), s.dtype)[
                :, None, None, None
            ]
            self.group_q = {n: values * v[0] for n, v in s.q.items()}
            # 直接单块初场再做一次完整边界，保留远场的非幂等性。
            if s.direct:
                s.q = boundary_ops.prepare_into(s, s.q)
            self.prepare(s.q, self.group_q)
            if s.direct:
                self.group_q = self.group_eval
        else:
            self.group_q = {n: jnp.asarray(groups[n], s.dtype) for n in s.q}
            self.prepare(s.q, self.group_q)
            adjusted = []
            for n, initial in self.group_q.items():
                if not bool(jnp.allclose(initial, self.group_eval[n], rtol=1.0e-12, atol=1.0e-13)):
                    self.group_q[n] = self.group_eval[n]
                    adjusted.append(self.name + ':' + n)
            if loaded and adjusted:
                import warnings

                warnings.warn(
                    'Applied current boundary/shared-node preparation to loaded fields: '
                    + ', '.join(adjusted),
                    RuntimeWarning,
                )

    def exchange_shell(self, fields):
        if not self.owner.direct:
            for route in self.owner.shell:
                fields = self.owner.exchange(route, fields)
        return fields

    def evaluate(self, rhs, q, candidate):
        s = self.owner
        # 新一轮 RHS 只依赖输入场。先放开上轮诊断的引用，避免两轮梯度和应力同时驻留。
        # 重新绑定字典，调用方保留的旧快照仍有效。
        self.group_rhs, self.feedback = {}, {}
        for m in self.models.values():
            m.work = {}
        groups = self.prepare(q, self.group_q if candidate is None else candidate[self.name])
        phi = self.exchange_shell(
            {n: padded_group(v, q[n], s.bc[n].plan.periodic) for n, v in groups.items()}
        )
        hydro = {n: flow_fields(s.p[n], s.geo[n], s.vg[n], s.gas) for n in self.models}
        direct = None
        if s.direct:
            rhs['block'], direct = direct_molecular(
                rhs['block'],
                s.p['block'],
                *hydro['block'],
                s.geo['block'],
                s.vg['block'],
                s.gas,
                s.bc['block'].plan.periodic,
            )
        if self.dynamic is not None:
            dynamic = self.dynamic.evaluate(q, groups, hydro, self.constants)
        tensors, flux, self.wall_faces = {}, {}, {}
        for n, m in self.models.items():
            p, g, vg = s.p[n], s.geo[n], s.vg[n]
            # 赋值和 ghost 只读取 rows。梯度所用的投影表长度随块变化，
            # 传给这两个 JIT 会为相同程序重复追踪、lower 和重载。
            boundary = m.boundary._replace(ends=None, projection=())
            k = ghosts(phi[n], p, g, s.gas, boundary, self.inlet(m), self.wall_factor)
            advection = convection(k, p, s.mass[n], g, m.endpoints, m.area)
            logical = gradients(k, g, vg, m.boundary)
            grad, mu = hydro[n]
            if self.kw:
                w = closure(p, k, logical, grad, g, mu, m.distance, self.constants)
                coefficient = w['diffusivity']
            else:
                constants = self.constants
                if self.dynamic is not None:
                    constants = dict(constants, Ck=dynamic[n]['Ck'], Ce=dynamic[n]['Ce'])
                w = les_closure(q[n], groups[n], grad, mu, m.delta, constants)
                if self.dynamic is not None:
                    w.update(dynamic[n])
                coefficient = w['coefficient']
            flux[n] = pack(coefficient, logical, g, q[n] if self.kw else None)
            tensors[n], faces = feedback_tensor(
                p,
                grad,
                mu,
                w['stress'],
                w['energy'],
                w['mu_t'],
                vg,
                s.bc[n].plan.periodic,
                s.gas,
                self.heat,
                self.wall_stencils.get(n),
                direct,
            )
            if faces is not None:
                self.wall_faces[n] = faces
            w.update(k=k, logical=logical, convection=advection, gradients=grad, mu=mu)
            m.work = w
        if not s.direct:
            tensors = s.exchange(s.halo, tensors, consume=True)
            _logical_flux(flux, self.flux_signs)
            flux = s.exchange(s.publication, flux)
        flux = self.exchange_shell({n: halo(v, s.bc[n].plan.periodic) for n, v in flux.items()})
        _logical_flux(flux, self.flux_signs)
        group_rhs, force = {}, {}
        for n, m in self.models.items():
            w = m.work
            force[n] = feedback(
                rhs[n], tensors[n], s.geo[n], s.vg[n], s.p[n], s.gas, self.heat, w['source']
            )
            total = diffuse(
                w['convection'], w['k'], flux[n], s.geo[n], m.boundary.ends, w['source']
            )
            if self.kw:
                total, w['face_diffusion'] = total
            group_rhs[n] = finish(
                total, rhs[n], m.boundary.rows, self.inlet(m), w.get('face_diffusion')
            )
        if not s.direct:
            for owners in s.owners:
                group_rhs = s.exchange(s.publication, s.exchange(owners, group_rhs))
            # 组 RHS 更新不触碰主方程反馈。网格发布直接从根属主复制到每个
            # 副本，且从不写根，因此主方程反馈在这里发布一次即可。
            force = s.exchange(s.publication, force)
        self.group_rhs = group_rhs
        self.feedback = force
        # 直接单块在模型反馈前替换，多块在合并黏性反馈后、主 RHS 发布前替换。
        if self.couplings:
            for n, coupling in self.couplings.items():
                if coupling.count:
                    coupling.f_molecular, coupling.f_sgs = self.wall_faces[n]
            if s.direct:
                rhs = {'block': self.sample.coupling.apply(rhs['block'], s.p['block'])}
        result = {n: rhs[n] + force[n] for n in rhs}
        if not s.direct:
            for n, coupling in self.couplings.items():
                result[n] = coupling.apply(result[n], s.p[n])
        return result

    def validate(self, flow_checks=()):
        # 同时发起组和主场的回读，错误仍按原先的组、主场次序判定。
        group, flow = jax.device_get(([valid(v) for v in self.group_q.values()], flow_checks))
        if not all(group):
            raise exchanges.InvalidStateError(
                'transported group state must be a nonnegative conserved density'
            )
        if not all(flow):
            raise exchanges.InvalidStateError('Invalid accepted state')


# 模型诊断。沿网格线采样，方向由第一个内节点确定。
def physical_gradient(logical, metric, *, xp=np):
    return xp.einsum('ma...,aj...->mj...', logical, metric)


def wall_quantities(gradient, rho, mu, area, displacement, *, xp=np):
    length = xp.sqrt(xp.sum(area * area, axis=0))
    if not bool(xp.all(xp.isfinite(length) & (length > 0))):
        raise ValueError('Wall normal must be finite and nonzero')
    n = area / length
    projection = xp.sum(n * displacement, axis=0)
    n = n * xp.where(projection < 0, -1.0, 1.0)
    y = xp.abs(projection)
    if not bool(xp.all(xp.isfinite(y) & (y > 0))):
        raise ValueError('First inward node must have positive normal distance')
    if not bool(xp.all(xp.isfinite(rho) & (rho > 0) & xp.isfinite(mu) & (mu > 0))):
        raise ValueError('Positive finite wall density and viscosity required')
    if not bool(xp.all(xp.isfinite(gradient))):
        raise ValueError('Finite wall velocity gradient required')
    t = mu * xp.einsum('ij...,j...->i...', gradient + gradient.swapaxes(0, 1), n)
    shear = t - n * xp.sum(t * n, axis=0)
    tau = xp.sqrt(xp.sum(shear**2, axis=0))
    friction = xp.sqrt(tau / rho)
    nu = mu / rho
    return dict(
        normal=n,
        tau_wall=shear,
        tau_magnitude=tau,
        u_tau=friction,
        nu_wall=nu,
        y_first=y,
        y_plus_first=y * friction / nu,
        zero_shear=tau == 0,
    )


def wall_profile(coordinates, velocity, k, omega, mu_t, mu, wall, *, xp=np):
    n = wall['normal'][:, None]
    y = xp.sum(n * (coordinates - coordinates[:, :1]), axis=0)
    relative = velocity - velocity[:, :1]
    tangent = relative - n * xp.sum(n * relative, axis=0)
    defined = bool(wall['u_tau'] > 0)
    if defined:
        direction = wall['tau_wall'] / wall['tau_magnitude']
        u = xp.sum(tangent * direction[:, None], axis=0) / wall['u_tau']
        speed = xp.sqrt(xp.sum(tangent**2, axis=0)) / wall['u_tau']
    else:
        u = xp.full(y.shape, xp.nan, dtype=y.dtype)
        speed = xp.full(y.shape, xp.nan, dtype=y.dtype)
    path = xp.concatenate(
        (
            xp.zeros(1, dtype=coordinates.dtype),
            xp.cumsum(xp.sqrt(xp.sum(xp.diff(coordinates) ** 2, axis=0))),
        )
    )
    return dict(
        coordinates=coordinates.copy(),
        y_normal=y,
        distance_path=path,
        y_plus=y * wall['u_tau'] / wall['nu_wall'],
        velocity_tangent=tangent,
        u_plus=u,
        speed_plus=speed,
        friction_defined=xp.full(y.shape, defined, dtype=bool),
        k=k.copy(),
        omega=omega.copy(),
        mu_t=mu_t.copy(),
        mu=mu.copy(),
        mu_t_over_mu=mu_t / mu,
    )


def diagnostic_coefficients(model):
    """按块报告当前求值的动态系数，限幅计数取本块未裁剪的值。"""
    report = {}
    for key in ('Ck', 'Ce'):
        value, raw = model.work[key], model.work['raw_' + key]
        report[key] = dict(
            minimum=float(value.min()),
            maximum=float(value.max()),
            raw_maximum=float(raw.max()),
            limited_nodes=int((raw > model.parameters['dynamic_' + key + '_max']).sum()),
            negative_clipped_nodes=int((raw < 0.0).sum()),
        )
    return report


# 局部动态 KSGS 的张量积测试滤波及两次最小二乘。


COMPONENTS = ((0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2))


SYM = ((0, 1, 2), (1, 3, 4), (2, 4, 5))


def shell(grid):
    slabs = []
    for dim in range(3):
        for high in (False, True):
            axes = [
                (np.array([n if high else -1]) if i == dim else np.arange(-1, n + 1))
                for i, n in enumerate(grid.shape)
            ]
            slab = tuple(a.ravel() + grid.halo for a in np.meshgrid(*axes, indexing='ij'))
            slabs.append(np.ravel_multi_index(slab, grid.padded_shape))
    return np.unique(np.concatenate(slabs))


def reflection(s, n):
    g = s.assembly.geometry[n]
    grid = g.grid
    regions = s.bc[n].regions
    if not any(r.type in ('symmetry', 'slip') for r in regions):
        return None
    ids = shell(grid)
    if not s.direct:
        ids = np.intersect1d(ids, s.mesh.halo_plan.unresolved[n])
        ids = np.setdiff1d(ids, s.assembly.boundary.interior_extensions[n])
    xyz = tuple(a - grid.halo for a in np.unravel_index(ids, grid.padded_shape))
    anchor = tuple(
        a % size if g.periodic[2 - i] else np.clip(a, 0, size - 1)
        for i, (a, size) in enumerate(zip(xyz, grid.shape))
    )
    donor = [a.copy() for a in anchor]
    active = np.zeros((len(ids), 6), bool)
    physical_only = np.ones(len(ids), bool)
    for face in range(6):
        a, side = divmod(face, 2)
        if g.periodic[a]:
            continue
        d = 2 - a
        outer = xyz[d] >= grid.shape[d] if side else xyz[d] < 0
        covered = np.zeros(len(ids), bool)
        tangent = [x for i, x in enumerate(anchor) if i != d]
        for r in regions:
            if (r.axis, r.side) != (a, side):
                continue
            select = outer.copy()
            for x, lo, hi in zip(tangent, r.start, r.stop):
                select &= (lo <= x) & (x < hi)
            covered |= select
            if r.type in ('symmetry', 'slip'):
                active[:, face] |= select
        physical_only &= ~outer | covered
        hit = active[:, face]
        donor[d][hit] = (2 * (grid.shape[d] - 1) if side else 0) - xyz[d][hit]
    keep = physical_only & active.any(axis=1)
    if not keep.any():
        return None

    def index(values):
        return np.ravel_multi_index(tuple(v[keep] + grid.halo for v in values), grid.padded_shape)

    src, dst = index(donor), ids[keep]
    area = g.area_vectors.reshape(3, 3, -1)[:, :, index(anchor)].transpose(2, 0, 1)
    area = area / np.sqrt(np.sum(area * area, axis=2, keepdims=True))
    normals = area.repeat(2, axis=1) * active[keep, :, None]
    matrix = 2 * bc_plan.projector(normals) - np.eye(3)
    return boundary_ops.device((src, dst, matrix), s.dtype)


@jax.jit
def reflect(field, rows):
    src, dst, matrix = rows
    x = field.reshape(field.shape[0], -1)
    v = jnp.take(x, src, axis=1, mode='clip')
    if len(v) == 2:
        result = v
    else:
        values = []
        if len(v) == 10:
            values.extend(sum(matrix[:, a, b] * v[b] for b in range(3)) for a in range(3))
        for offset in (3,) if len(v) == 10 else (0, 6):
            for a, b in COMPONENTS:
                values.append(
                    sum(
                        matrix[:, a, j] * v[offset + SYM[j][k]] * matrix[:, b, k]
                        for j in range(3)
                        for k in range(3)
                    )
                )
        if len(v) == 10:
            values.append(v[9])
        result = jnp.stack(values)
    return x.at[:, dst].set(result, mode='drop', wrap_negative_indices=False).reshape(field.shape)


@jax.jit
def inputs(q, grad, inverse):
    theta = grad[0, 0] + grad[1, 1] + grad[2, 2]
    trace = theta / lax.optimization_barrier(jnp.asarray(3, theta.dtype))
    dev = jnp.stack(
        [0.5 * (grad[a, b] + grad[b, a]) - (trace if a == b else 0.0) for a, b in COMPONENTS]
    )
    return jnp.concatenate((q[1:4] / q[0], dev, (q[0] / inverse)[None]))


def sample(x, i, h, dtype):
    # 与生成树同序遍历 z、y、x，每个方向上的权重为 1、2、1。
    z, y, u = i // 9, (i // 3) % 3, i % 3
    offset = (h - 1 + z, h - 1 + y, h - 1 + u)
    shape = tuple(n - 2 * h for n in x.shape[-3:])
    patch = lax.dynamic_slice(
        x, (jnp.int32(0), *offset), (len(x), *shape), allow_negative_indices=False
    )
    weight = (
        (1 + (z == 1).astype(jnp.int32))
        * (1 + (y == 1).astype(jnp.int32))
        * (1 + (u == 1).astype(jnp.int32))
    ).astype(dtype)
    return patch, weight


def neighbours(body, initial):
    return lax.fori_loop(jnp.int32(0), jnp.int32(27), body, initial)


@partial(jax.jit, static_argnums=(3,))
def moments(x, delta, floor, mixed):
    h = (x.shape[-1] - delta.shape[-1]) // 2
    center = x[:9, h:-h, h:-h, h:-h]
    dtype = jnp.float32 if mixed else x.dtype
    zero = jnp.zeros_like(delta, dtype=dtype)

    def local(i):
        v, w = sample(x, i, h, dtype)
        # 混精下中心差先在主场精度计算，再窄化差值和体积权重。
        return (v[:9] - center).astype(dtype), w * v[9].astype(dtype)

    def first(i, carry):
        total, mean = carry
        diff, weight = local(i)
        return total + weight, mean + weight * diff

    total, mean = neighbours(first, (zero, jnp.zeros_like(center, dtype=dtype)))
    mean = mean / total

    def second(i, carry):
        cov, var = carry
        diff, weight = local(i)
        w = weight / total
        d = diff - mean
        add = []
        for c, (a, b) in enumerate(COMPONENTS):
            add.append(w * d[a] * d[b])
            var += w * (1.0 if a == b else 2.0) * d[c + 3] * d[c + 3]
        return cov + jnp.stack(add), var

    cov, var = neighbours(second, (jnp.zeros_like(center[3:], dtype=dtype), zero))
    trace = (cov[0] + cov[3] + cov[5]).astype(x.dtype)
    third = trace / lax.optimization_barrier(jnp.asarray(3, x.dtype))
    deviator = jnp.stack(
        [cov[c].astype(x.dtype) - (third if a == b else 0.0) for c, (a, b) in enumerate(COMPONENTS)]
    )
    kk = jnp.where(0.5 * trace > floor, 0.5 * trace, 0.0)
    shear = center[3:] + mean[3:].astype(x.dtype)
    return jnp.concatenate((deviator, (-2.0 * delta * flow_vars.sqrt(kk)) * shear)), jnp.stack(
        (kk, var.astype(x.dtype))
    )


@jax.jit
def smooth(x, weights, delta):
    h = (x.shape[-1] - delta.shape[-1]) // 2
    total = jnp.zeros_like(delta)
    result = jnp.zeros((len(x), *delta.shape), delta.dtype)
    # 固定的 3×3×3 模板，仍按 z、y、x 累加。直接读两份输入，省去拼接场。
    for z, y, u in np.ndindex(3, 3, 3):
        start = (h - 1 + z, h - 1 + y, h - 1 + u)
        region = tuple(slice(i, i + n) for i, n in zip(start, delta.shape))
        weight = (1 + (z == 1)) * (1 + (y == 1)) * (1 + (u == 1)) * weights[region]
        total += weight
        result += weight * x[(slice(None), *region)]
    return result / total


@jax.jit
def contractions(f):
    num = den = 0.0
    for c, (a, b) in enumerate(COMPONENTS):
        factor = 1.0 if a == b else 2.0
        num += 0.5 * factor * f[c] * f[c + 6]
        den += factor * f[c + 6] * f[c + 6]
    return jnp.stack((num, den))


@jax.jit
def quotient(f, maximum, tiny, threshold):
    raw = f[0] / (f[1] + tiny)
    if threshold is not None:
        raw = jnp.where(f[1] > threshold, raw, 0.0)
    return raw, jnp.clip(raw, 0.0, maximum)


@jax.jit
def dissipation(q, group, mu, ck, delta, stats, floor_power):
    nu = mu / q[0] + ck * delta * flow_vars.sqrt(group[0] / q[0])
    stage = jnp.stack((nu * stats[1], stats[0] * flow_vars.sqrt(stats[0]) / (2.0 * delta)))
    return stage, floor_power / (2.0 * delta)


class Dynamic:
    def __init__(self, s, models, params, *, floor_power=None):
        self.owner = s
        self.models = models
        self.mixed = params['dynamic_moments_mixed']
        if floor_power is None:
            floor_power = jax.device_put(s.dtype(params['dynamic_k_floor'] ** 1.5))
        self.floor_power = floor_power
        self.rows = {n: reflection(s, n) for n in models}
        if not s.direct:
            self.exterior = exchanges.CopyPlan(
                s.assembly.boundary.routes,
                {n: g.grid.padded_shape for n, g in s.assembly.geometry.items()},
            )

    def exchange(self, fields):
        s = self.owner
        x = {n: halo(v, s.bc[n].plan.periodic) for n, v in fields.items()}
        if not s.direct:
            # 主场已按完整路由的供体依赖判定 halo 与外部交换能否合并。
            for route in s.shell:
                x = s.exchange(route, x)
        x = {n: reflect(v, self.rows[n]) if self.rows[n] is not None else v for n, v in x.items()}
        return x if s.direct else s.exchange(self.exterior, x)

    def evaluate(self, q, groups, hydro, c):
        s = self.owner

        def publish(x):
            # 交换计划按末三维展平，标量场无需另加、再删除分量轴。
            return x if s.direct else s.exchange(s.publication, x)

        models = self.models
        x = self.exchange({n: inputs(q[n], hydro[n][0], s.geo[n].inverse) for n in models})
        weights = {n: v[9] for n, v in x.items()}

        def average(field):
            packed = self.exchange(field)
            return {n: smooth(v, weights[n], models[n].delta) for n, v in packed.items()}

        fields, stats = {}, {}
        for n, m in models.items():
            fields[n], stats[n] = moments(x[n], m.delta, c['dynamic_k_floor'], self.mixed)
        del x
        f = average(fields)
        del fields
        ck_terms = average({n: contractions(v) for n, v in f.items()})
        del f
        raw_k, ck = {}, {}
        for n, v in ck_terms.items():
            raw_k[n], ck[n] = quotient(v, c['dynamic_Ck_max'], c['dynamic_small'], None)
        ck = publish(ck)
        terms, threshold = {}, {}
        for n, m in models.items():
            terms[n], threshold[n] = dissipation(
                q[n], groups[n], hydro[n][1], ck[n], m.delta, stats[n], self.floor_power
            )
        raw_e, ce = {}, {}
        for n, v in average(terms).items():
            raw_e[n], ce[n] = quotient(v, c['dynamic_Ce_max'], c['dynamic_small'], threshold[n])
        ce = publish(ce)
        return {
            n: dict(Ck=ck[n], Ce=ce[n], raw_Ck=raw_k[n], raw_Ce=raw_e[n], stats=stats[n])
            for n in models
        }


# 单块湍流组的隐式谱预算及逐分量方向探针。
class Model(NamedTuple):
    boundary: object
    distance: object
    inlet: object
    constants: object
    wall_factor: object
    endpoints: object
    area: object
    heat: object
    tables: object
    delta: object
    factor: object
    dynamic: object
    wall: object


class Work(NamedTuple):
    eddy: object
    diffusivity: object
    source: object


class SGSWork(NamedTuple):
    ck: object
    ce: object
    failed: object


@lru_cache(None)
def stencil(n, halo, scheme, closed, spacing):
    # 参考的主机基函数和绝对权重表在两精度下均以 NumPy float 建立。
    g = mesh_grid.Grid(n, 3, 3, halo)
    length = n + 2 * halo
    rows = [[] for _ in range(n)]
    for start in range(0, length, 16):
        col = np.arange(start, min(start + 16, length))
        basis = (col[:, None] == np.arange(length)).astype(float)
        field = np.broadcast_to(basis[:, None, None, :], (len(col), *g.padded_shape))
        result = np.empty((len(col), *g.shape))
        mesh_grid.derivative_numpy(
            field, result, g, 0, scheme=scheme, closure=(closed, closed), spacing=spacing
        )
        matrix = result[:, 1, 1].T
        for i, j in zip(*np.nonzero(matrix)):
            rows[i].append((col[j], abs(matrix[i, j])))
    shape = n, max(map(len, rows))
    ids, weights = np.zeros(shape, np.int32), np.zeros(shape)
    for i, row in enumerate(rows):
        for j, (index, w) in enumerate(row):
            ids[i, j], weights[i, j] = index, w
    return ids, weights


def arguments(s, n='block'):
    model = s.model
    m = model.models[n]
    g = s.assembly.geometry[n]
    if model.kw and not hasattr(m, 'tables'):
        tables = tuple(
            stencil(
                g.grid.shape[2 - a],
                g.grid.halo,
                s.configuration.schemes.viscous,
                not g.periodic[a],
                float(g.spacing[a]),
            )
            for a in range(3)
        )
        m.tables = boundary_ops.device(tables, s.dtype)
    factor, dynamic = None, None
    if not model.kw:
        par = m.parameters
        factor = s.dtype(
            max(4.0 / 3.0, s.configuration.physics.gamma / par['Prt'], 1.0 / par['sigma_k'])
        )
        if model.dynamic is not None:
            d = model.dynamic
            dynamic = (d.rows[n], d.floor_power, () if d.mixed else None)
    return Model(
        m.boundary,
        m.distance,
        model.inlet(m),
        model.constants,
        model.wall_factor,
        m.endpoints,
        m.area,
        model.heat,
        getattr(m, 'tables', None),
        m.delta,
        factor,
        dynamic,
        wmles.wall_arguments(m.coupling) if model.wall is not None and m.coupling.count else None,
    )


def pin(data, q, p, group):
    m = data.model
    return pin_transport(
        group, q[0], p, data.gas, m.boundary, m.inlet, m.wall_factor, np.int32(-1), np.bool_(False)
    )


def dynamic_coefficients(m, q, group, grad, mu, g, periodic):
    rows, power, mixed = m.dynamic
    c = m.constants

    def exchange(v):
        padded = halo(v, periodic)
        return reflect(padded, rows) if rows is not None else padded

    x = exchange(inputs(q, grad, g.inverse))

    def average(v):
        return smooth(exchange(v), x[9], m.delta)

    fields, stats = moments(x, m.delta, c['dynamic_k_floor'], mixed is not None)
    terms = average(contractions(average(fields)))
    _, ck = quotient(terms, c['dynamic_Ck_max'], c['dynamic_small'], None)
    eps, threshold = dissipation(q, group, mu, ck, m.delta, stats, power)
    _, ce = quotient(average(eps), c['dynamic_Ce_max'], c['dynamic_small'], threshold)
    return dict(c, Ck=ck, Ce=ce)


def evaluate_group(data, q, p, group, mass, rhs):
    m, g, vg, gas = data.model, data.geo, data.viscous, data.gas
    periodic = data.plan.periodic
    group = pin(data, q, p, group)
    phi = padded_group(group, q[0], periodic)
    grad, mu = flow_fields(p, g, vg, gas)
    rhs, direct = direct_molecular(rhs, p, grad, mu, g, vg, gas, periodic)
    k = ghosts(phi, p, g, gas, m.boundary, m.inlet, m.wall_factor)
    adv = convection(k, p, mass, g, m.endpoints, m.area)
    logical = gradients(k, g, vg, m.boundary)
    if m.delta is None:
        w = closure(p, k, logical, grad, g, mu, m.distance, m.constants)
        coefficient = q[0] * w['diffusivity']
        work = Work(w['eddy_diffusivity'], w['diffusivity'], w['implicit_source'])
    else:
        c = (
            m.constants
            if m.dynamic is None
            else dynamic_coefficients(m, q, group, grad, mu, g, periodic)
        )
        w = les_closure(q, group, grad, mu, m.delta, c)
        coefficient = w['coefficient']
        work = SGSWork(c['Ck'], c['Ce'], jnp.bool_(False))
    flux = pack(coefficient, logical, g)
    tensor, faces = feedback_tensor(
        p,
        grad,
        mu,
        w['stress'],
        w['energy'],
        w['mu_t'],
        vg,
        periodic,
        gas,
        m.heat,
        None if m.wall is None else m.wall.stencil,
        direct,
    )
    force = feedback(rhs, tensor, g, vg, p, gas, m.heat, w['source'])
    total = adv + w['source']
    padded = halo(flux, periodic)
    if m.delta is None:
        total += diffuse(jnp.zeros_like(total), k, padded, g, m.boundary.ends)
    else:
        total = diffuse(total, k, padded, g, m.boundary.ends)
    scalar = finish(total, rhs[0], m.boundary.rows, m.inlet)
    if m.wall is not None:
        rhs, failed = wmles.wall_rhs(m.wall, p, rhs, faces)
        work = work._replace(failed=failed)
    return jnp.concatenate((q, group)), jnp.concatenate((rhs + force, scalar)), work


def metric_bounds(area, rows):
    # 沿各区域声明顺序求逻辑梯度投影。角点的多个投影一般不可交换。
    metric = jnp.stack([jnp.sum(area * normal, axis=1) for normal in area])
    eye = jnp.eye(3, dtype=area.dtype)[:, :, None]
    flat = metric.reshape(3, 3, -1)

    def project(p, r):
        a = r.face // 2
        normal = take(jnp.take(flat, a, axis=0, mode='clip'), r.ids)
        part = take(p, r.ids)
        error = jnp.sum(normal[:, None] * part, axis=0) / jnp.take(normal, a, axis=0, mode='clip')
        delta = jnp.where(r.kind == 2, -error, 0.0)
        return p.at[a, :, r.ids].add(delta.T, mode='drop', wrap_negative_indices=False), None

    p = lax.scan(project, jnp.broadcast_to(eye, flat.shape), rows)[0].reshape(metric.shape)
    diagonal = jnp.stack([metric[a, a] for a in range(3)])
    off = jnp.where(eye.reshape(3, 3, 1, 1, 1) == 0, metric, 0.0)

    def apply(v):
        return abs(jnp.stack([jnp.sum(row[:, None] * p, axis=0) for row in v]))

    return diagonal, apply(off), apply(metric)


def absolute_gradient(field, table, a, h):
    ids, weights = table
    at = [slice(h, -h)] * 3
    at[2 - a] = slice(None)
    lines = jnp.moveaxis(field[tuple(at)], 2 - a, -1)

    def term(k, value):
        weight = jnp.take(weights, k, axis=1, mode='clip')
        idx = jnp.take(ids, k, axis=1, mode='clip')
        return value + weight * abs(jnp.take(lines, idx, axis=-1, mode='clip'))

    out = lax.fori_loop(
        0, ids.shape[1], term, jnp.zeros((*lines.shape[:-1], ids.shape[0]), field.dtype)
    )
    return jnp.moveaxis(out, -1, 2 - a)


def diffusion_bound(hydro, data, diffusivity):
    g, m = data.geo, data.model
    h = (g.area.shape[-1] - hydro.shape[-1]) // 2
    center = (slice(h, -h),) * 3
    area = g.area[(slice(None), slice(None), *center)]
    diagonal, cross, metric = metric_bounds(area, m.boundary.rows)
    rho = boundary_ops.pad(1.0 / hydro[0], data.plan.periodic)
    grad = jnp.stack([absolute_gradient(rho, t, a, h) for a, t in enumerate(m.tables)])
    coefficient = diffusivity * hydro[0] * g.inverse
    packed = jnp.stack((diagonal, jnp.sum(cross * grad, axis=1), jnp.sum(metric * grad, axis=1)))
    flux = boundary_ops.pad(coefficient[:, None, None] * packed, data.plan.periodic)
    total = 0.0
    for a in range(3):
        direction = flux[:, :, a]
        d, c, full = direction[(slice(None), slice(None), *center)].swapaxes(0, 1)

        def half(step):
            at = list(center)
            at[2 - a] = slice(h + step, h + step + hydro.shape[-1 - a])
            nd, nc = direction[(slice(None), slice(0, 2), *at)].swapaxes(0, 1)
            return 0.5 * (d + nd) * (rho[tuple(at)] + rho[center]) / g.spacing[a] + 0.5 * (c + nc)

        plus, minus = half(1), half(-1)
        end = m.boundary.ends[a]
        wall = jnp.where(abs(end) == 2, 0.0, full)
        total += (
            jnp.where(end == 0, plus + minus, 2.0 * jnp.where(end < 0, plus + wall, wall + minus))
            / g.spacing[a]
        )
    return g.inverse * total


def local_step(hydro, data, work, cfl):
    g = data.geo
    h = (g.area.shape[-1] - hydro.shape[-1]) // 2
    area = g.area[..., h:-h, h:-h, h:-h]
    return group_timestep(
        hydro,
        area,
        g.inverse,
        g.spacing,
        work.diffusivity,
        work.source,
        cfl,
        diffusion_bound(hydro, data, work.diffusivity),
    )


def direction(q, delta, component, epsilon):
    floor = 1e-30 if q.dtype == jnp.float32 else 1e-300

    def hydro():
        x = q[:5].reshape(5, -1)
        rms = flow_vars.sqrt(
            jnp.sum(x * x, axis=1, keepdims=True) / runtime_backend.extent(x, 1).astype(q.dtype)
        )
        scale = jnp.maximum(abs(x), jnp.maximum(1.0, rms))
        norm = jnp.max(abs(delta[:5].reshape(5, -1)) / scale)
        return delta.at[5:].set(0.0), norm, epsilon / jnp.where(norm > 0, norm, 1.0)

    def positive():
        index = component + 4
        x = jnp.take(q, index, axis=0, mode='clip')
        d = jnp.take(delta, index, axis=0, mode='clip')
        active = d != 0
        count = jnp.maximum(jnp.sum(active, dtype=jnp.int32), 1).astype(q.dtype)
        rms = flow_vars.sqrt(jnp.sum(jnp.where(active, x * x, 0.0)) / count)
        norm = jnp.max(abs(d) / jnp.maximum(jnp.maximum(abs(x), rms), floor))
        bound = jnp.min(jnp.where(d < 0, 0.5 * x / jnp.where(d < 0, -d, 1.0), jnp.inf))
        h = jnp.minimum(epsilon / jnp.where(norm > 0, norm, 1.0), bound)
        return jnp.zeros_like(delta).at[index].set(d), norm, h

    return lax.cond(component == 0, hydro, positive)


# Wilcox 2006 与 SST 两种闭合。主机壁距只随网格装配。
def wall_distances(geometry, boundaries):
    from scipy.spatial import cKDTree

    points = []
    coords = {}
    for name, g in geometry.items():
        xyz = g.coordinate_authority if g.conservative is None else g.conservative.authority
        for r in boundaries[name].regions:
            if r.type == 'wall':
                points.append(xyz[bc_plan.face_slice(g.grid, r)].reshape(3, -1).T)
        coords[name] = xyz[(slice(None), *g.grid.interior)]
    if not points:
        raise NotImplementedError('KOMEGA_SST requires a wall patch in the domain')
    tree = cKDTree(np.concatenate(points))
    distances = {}
    for n, x in coords.items():
        d, _ = tree.query(x.reshape(3, -1).T, k=1)
        if not np.all(np.isfinite(d) & (d >= 0)):
            raise ValueError('Wall distance must be finite and non-negative')
        distances[n] = jnp.asarray(d.reshape(x.shape[1:]), dtype=geometry[n].data.dtype)
    return distances


def stress_energy(grad, velocity, theta, eddy, rho_k, cp, prt):
    stress = []
    for a, b in ((0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2)):
        tau = eddy * (grad[a, b] + grad[b, a])
        if a == b:
            tau -= (2.0 / 3.0) * (eddy * theta + rho_k)
        stress.append(tau)
    sym = ((0, 1, 2), (1, 3, 4), (2, 4, 5))
    production = sum(stress[sym[i][j]] * grad[i, j] for i in range(3) for j in range(3))
    energy = jnp.stack(
        [
            sum(velocity[i] * stress[sym[i][j]] for i in range(3)) + cp * eddy * grad[3, j] / prt
            for j in range(3)
        ]
    )
    return jnp.stack(stress), energy, production


@jax.jit
def closure(p, phi, logical, grad, geo, mu, distance, c):
    h = (p.shape[-1] - geo.inverse.shape[-1]) // 2
    core = p[:, h:-h, h:-h, h:-h]
    rho = core[0]
    k, w = phi[:, h:-h, h:-h, h:-h]
    kd, wd = jnp.fmax(k, c['k_floor']), jnp.fmax(w, c['omega_floor'])
    area = geo.area[..., h:-h, h:-h, h:-h] * geo.inverse
    gk, gw = sum(logical[:, a, None] * area[a] for a in range(3))
    cross = sum(gk[j] * gw[j] for j in range(3))
    theta = grad[0, 0] + grad[1, 1] + grad[2, 2]
    strain = 0.5 * (grad[:3] + grad[:3].swapaxes(0, 1))
    rotation = 0.5 * (grad[:3] - grad[:3].swapaxes(0, 1))
    bs = c['beta_star']
    extra = {}
    if distance is None:
        norm = sum(
            (strain[i, j] - (theta / 3 if i == j else 0.0)) ** 2 for i in range(3) for j in range(3)
        )
        limited = jnp.fmax(w, 0.875 * flow_vars.sqrt(jnp.fmax(2.0 * norm, 0.0) / bs))
        eddy = rho * k / jnp.fmax(limited, c['omega_floor'])
    else:
        vort2 = sum(rotation[i, j] * rotation[i, j] for i in range(3) for j in range(3))
        vort = flow_vars.sqrt(2.0 * jnp.fmax(vort2, 0.0))
        d = jnp.where(distance > 0, distance, 1.0e-30)
        viscous = 500.0 * (mu / rho) / (d * d * wd)
        arg2 = jnp.fmax(2.0 * flow_vars.sqrt(kd) / (bs * wd * d), viscous)
        f2 = jnp.tanh(arg2 * arg2)
        denom = jnp.fmax(c['a1'] * wd, vort * f2)
        wt = denom / c['a1']
        legacy = c['legacy']
        eddy = jnp.where(legacy, rho * c['a1'] * kd / denom, rho * jnp.fmax(k, 0.0) / wt)
    stress, energy, production = stress_energy(
        grad, core[1:4], theta, eddy, rho * k, c['cp'], c['prt']
    )
    if distance is None:
        triple = sum(
            rotation[a, b] * rotation[b, j] * (strain[j, a] - (0.5 * theta if j == a else 0.0))
            for a in range(3)
            for b in range(3)
            for j in range(3)
        )
        b = bs * wd
        chi = abs(triple) / (b * b * b)
        fb = (1.0 + 85.0 * chi) / (1.0 + 100.0 * chi)
        sk = production - bs * rho * k * w
        sw = (
            c['alpha'] * (w / kd) * production
            - c['beta0'] * fb * rho * w * w
            + rho * 0.125 * jnp.fmax(cross, 0.0) / wd
        )
        transport = rho * k / wd
        nu = jnp.stack(
            ((mu + c['sigma_star'] * transport) / rho, (mu + c['sigma'] * transport) / rho)
        )
        implicit = jnp.stack(
            (
                bs * w + jnp.fmax(production, 0.0) / (rho * kd),
                2.0 * c['beta0'] * fb * w + abs(sw) / (rho * wd),
            )
        )
    else:
        limited = jnp.fmin(
            production,
            jnp.where(legacy, 10.0 * bs * rho * kd * wd, 20.0 * bs * rho * jnp.fmax(k, 0.0) * w),
        )
        cd = jnp.fmax(2.0 * rho * c['sigma_w2'] / wd * cross, jnp.where(legacy, 1.0e-10, 1.0e-20))
        arg1 = jnp.fmin(
            jnp.fmax(flow_vars.sqrt(kd) / (bs * wd * d), viscous),
            4.0 * rho * c['sigma_w2'] * kd / (cd * d * d),
        )
        f1 = jnp.tanh(arg1 * arg1 * arg1 * arg1)

        def blend(key):
            return f1 * c[key + '1'] + (1.0 - f1) * c[key + '2']

        beta, gamma = blend('beta'), blend('gamma')
        sk = limited - bs * rho * k * w
        ratio = -(2.0 / 3.0) * (theta * theta + wt * theta)
        for i in range(3):
            for j in range(3):
                ratio += 2.0 * strain[i, j] * strain[i, j]
        prod_w = jnp.where(
            legacy, gamma * limited * rho / jnp.fmax(eddy, 1.0e-30), gamma * rho * ratio
        )
        sw = prod_w - beta * rho * w * w + 2.0 * (1.0 - f1) * rho * c['sigma_w2'] / wd * cross
        nu = jnp.stack(((mu + blend('sigma_k') * eddy) / rho, (mu + blend('sigma_w') * eddy) / rho))
        implicit = jnp.stack(
            (bs * wd + jnp.fmax(limited, 0.0) / (rho * kd), 2.0 * beta * wd + abs(sw) / (rho * wd))
        )
        extra = dict(F1=f1, F2=f2, limited=limited)
    return dict(
        stress=stress,
        energy=energy,
        source=jnp.stack((sk, sw)),
        mu_t=eddy,
        diffusivity=nu,
        implicit_source=implicit,
        eddy_diffusivity=eddy * c['diffusivity_factor'] / rho,
        **extra,
    )


# 单方程 KSGS 的本构与阶段投影。
@jax.jit
def filter_width(inverse, volume, scale):
    return scale * jnp.cbrt(volume / inverse)


@jax.jit
def les_closure(q, group, grad, mu, delta, c):
    rho = q[0]
    k = group[0] / rho
    root = flow_vars.sqrt(k)
    eddy = ((c['Ck'] * rho) * delta) * root
    theta = grad[0, 0] + grad[1, 1] + grad[2, 2]
    stress, energy, production = stress_energy(
        grad, q[1:4] / rho, theta, eddy, group[0], c['cp'], c['Prt']
    )
    source = production - (((c['Ce'] * rho) * k) * root) / delta
    return dict(
        stress=stress,
        energy=energy,
        source=source[None],
        mu_t=eddy,
        coefficient=(mu + eddy / c['sigma_k'])[None],
    )


@jax.jit
def project(group):
    # 与 cp.copyto(where=rk < 0) 相同，保留非有限状态供验收检查。
    return jnp.where(group < 0, 0.0, group)


# 标量 donor 对流、非正交面扩散与物理边界。计划在装配期生成，作为 JIT 实参传递。


INLETS = ('supersonic_inlet', 'turbulent_inlet')


def indices(grid, r):
    xyz = list(np.meshgrid(*(np.arange(a, b) for a, b in zip(r.start, r.stop)), indexing='ij'))
    axis = 2 - r.axis
    xyz.insert(axis, np.full_like(xyz[0], grid.shape[axis] - 1 if r.side else 0))
    return [v.ravel() for v in xyz]


class ScalarConvection:
    """保留配置均值端点。曲网格界面通量才需要缓存面积的横向下标。"""

    def __init__(self, solver):
        g = solver.configuration.grid
        self.endpoint_faces = []
        for r in solver.endpoint_regions:
            if r.type not in bc_plan.SOLID and not solver._conservative_open:
                continue
            d = 2 - r.axis
            xyz = indices(g, r)
            ids = np.ravel_multi_index(xyz, g.shape)
            padded = np.ravel_multi_index([v + g.halo for v in xyz], g.padded_shape)
            shape = list(g.shape)
            shape[d] += 1
            xyz[d] = xyz[d] + r.side
            outer = np.ravel_multi_index(xyz, shape)
            xyz[d] = xyz[d] + (1 - 2 * r.side)
            inner = np.ravel_multi_index(xyz, shape)
            transverse = None
            if (
                solver.boundary_area is not None
                and (solver.block_name, r.axis) in solver.boundary_area
            ):
                transverse = np.ravel_multi_index(
                    xyz[:d] + xyz[d + 1 :], shape[:d] + shape[d + 1 :]
                ).astype(np.int64)
            code = 1 if r.type in bc_plan.SOLID else 2 if r.type in INLETS else 3
            mean = np.asarray(r.parameters.get('state', (0.0,) * 5), dtype=float)
            self.endpoint_faces.append(
                (r.axis, r.side, ids, padded, outer, inner, code, mean, transverse)
            )

    def plan(self, dtype):
        return boundary_ops.device(
            tuple(tuple(row[1:] for row in self.endpoint_faces if row[0] == a) for a in range(3)),
            dtype,
        )


def take(values, indices):
    # 表中的有效索引非负。补齐行读取末点，写回时以 drop 丢弃。
    return jnp.take(values, indices, axis=-1, mode='clip')


@jax.jit
def convection(phi, primitive, mass_faces, geo, endpoints, boundary_area):
    shape = geo.inverse.shape
    h = (phi.shape[-1] - shape[-1]) // 2
    scalars = phi.reshape(phi.shape[0], -1)
    core = primitive.reshape(5, -1)
    out = jnp.zeros((phi.shape[0], *shape), phi.dtype)
    faces = []
    for a, mass in enumerate(mass_faces):
        at = [slice(h, -h)] * 3
        at[2 - a] = slice(h - 1, h + shape[2 - a] + 1)
        line = jnp.moveaxis(phi[(slice(None), *at)], -1 - a, -1)
        flux = mass * jnp.moveaxis(
            jnp.where(jnp.moveaxis(mass, -1 - a, -1) >= 0, line[..., :-1], line[..., 1:]),
            -1,
            -1 - a,
        )
        faces.append(flux)
        out -= geo.inverse * jnp.diff(flux, axis=-1 - a) / geo.spacing[a]
    result = out.reshape(phi.shape[0], -1)
    for a, rows in enumerate(endpoints):
        f = faces[a].reshape(phi.shape[0], -1)
        for side, ids, padded, outer, inner, code, mean, transverse in rows:
            values = jnp.where(code == 2, mean[:, None], take(core, padded))
            if transverse is None:
                area = take(geo.area[a].reshape(3, -1), padded)
            else:
                area = take(boundary_area[a][:, side], transverse)
            mass = jnp.where(code == 1, 0.0, values[0] * jnp.sum(area * values[1:4], axis=0))
            delta = 2 * mass * take(scalars, padded) - take(f, inner) - take(f, outer)
            result = result.at[:, ids].add(
                (1 - 2 * side) * take(geo.inverse.ravel(), ids) * delta / geo.spacing[a],
                wrap_negative_indices=False,
            )
    return result.reshape(out.shape)


class Rows(NamedTuple):
    face: object
    kind: object
    ids: object
    padded: object
    ghosts: object
    distance: object
    writes: object


class BoundaryPlan(NamedTuple):
    rows: Rows
    ends: object
    projection: tuple


_DECLARED, _BY_FACE, _ONE_FACE, _GHOST = map(np.int32, (1, 2, 4, 8))


_DROP = np.int32(2**31 - 1)


def _writes(faces, kinds, ids, ghosts, kw):
    """覆盖赋值只保留原顺序中最后一次有效写入。各投影、累加仍逐次执行。"""
    writes = np.zeros_like(ids)
    declared = np.arange(len(faces))
    ordered = np.argsort(faces, kind='stable')

    def mark(order, destinations, active, bit):
        i, j = np.nonzero((ids[order] != _DROP) & active[order, None])
        i = order[i]
        _, last = np.unique(destinations[i, j][::-1], return_index=True)
        at = len(i) - 1 - last
        writes[i[at], j[at]] |= bit

    prescribed = kinds <= 1
    mark(declared, ids, prescribed, _DECLARED)
    mark(ordered, ids, prescribed, _BY_FACE)
    # 第一层单向 ghost 的位置唯一确定面和内区点。重叠声明在同一面上
    # 读取同一速度和法向，因此远场入流判据也相同。
    surface = ghosts[:, 0]
    mark(declared, surface, prescribed, _ONE_FACE)
    mark(declared, surface, (kinds == 1) | (kinds == 3) | (kw & (kinds == 0)), _GHOST)
    return writes


def boundary_plan(g, regions, closed, kw):
    grid, dtype = g.grid, g.data.dtype
    ends = np.zeros((3, *grid.shape), 'i1')
    for i, mask in enumerate(closed):
        at = [slice(None)] * 3
        at[2 - i // 2] = -1 if i % 2 else 0
        ends[(i // 2, *at)] = np.where(mask, 1 if i % 2 else -1, 0)
    first = np.zeros(grid.shape)
    for r in regions:
        at = bc_plan.face_slice(grid, r, padded=False)[1:]
        if r.type in ('slip', 'symmetry'):
            ends[(r.axis, *at)] *= 2
        if kw and r.type == 'wall':
            normal = g.area_vectors[r.axis][bc_plan.face_slice(grid, r)]
            delta = (
                g.coordinates[bc_plan.face_slice(grid, r, 1, False)]
                - g.coordinates[(slice(None), *at)]
            )
            y = abs(np.sum(delta * normal, axis=0)) / np.linalg.norm(normal, axis=0)
            if not np.all(np.isfinite(y) & (y > 0)):
                raise ValueError('k-omega requires positive wall first-node distances')
            first[at] = y
    # k-omega 按区域顺序逐次投影。SGS 同时求解一个节点上的所有入射约束。
    projection = ()
    if not kw:
        ids, flags = viscous_ops.constraint_nodes(
            grid, [r for r in regions if r.type in ('slip', 'symmetry')]
        )
        if ids.size:
            metric = g.area_vectors[(slice(None), slice(None), *grid.interior)]
            area = metric.reshape(3, 3, -1)[:, :, ids].transpose(2, 0, 1)
            projection = ids, viscous_ops.logical_projectors(area, flags)
    width = max(np.prod([n for j, n in enumerate(grid.shape) if j != d]) for d in range(3))
    selected = [
        r for r in regions if r.type in (*bc_plan.SOLID, *INLETS, 'characteristic_farfield')
    ]
    count = len(selected)
    ids = np.full((count, width), 2**31 - 1, np.int32)
    padded = np.full_like(ids, 2**31 - 1)
    ghosts = np.full((count, grid.halo, width), 2**31 - 1, np.int32)
    distance = np.ones((count, width), dtype)
    kinds = np.zeros(count, np.int32)
    faces = np.zeros(count, np.int32)
    for i, r in enumerate(selected):
        xyz = indices(grid, r)
        at = slice(xyz[0].size)
        faces[i] = mesh_grid.FACES.index(r.face)
        kinds[i] = (
            0
            if r.type == 'wall'
            else 1
            if r.type in INLETS
            else 2
            if r.type in bc_plan.SOLID
            else 3
        )
        ids[i, at] = np.ravel_multi_index(xyz, grid.shape)
        if kw and r.type == 'wall':
            distance[i, at] = first[tuple(xyz)]
        pos = [v + grid.halo for v in xyz]
        padded[i, at] = np.ravel_multi_index(pos, grid.padded_shape)
        for layer in range(grid.halo):
            pos[2 - r.axis] += 2 * r.side - 1
            ghosts[i, layer, at] = np.ravel_multi_index(pos, grid.padded_shape)
    writes = _writes(faces, kinds, ids, ghosts, kw)
    rows = Rows(faces, kinds, ids, padded, ghosts, distance, writes)
    return boundary_ops.device(BoundaryPlan(rows, ends, projection), dtype)


def prescribed(row, p, gas, inlet, wall_factor):
    if inlet.size == 1:
        return jnp.where(row.kind == 0, 0.0, inlet[:, None])
    state = take(p.reshape(5, -1), row.padded)
    t = state[4]
    mu = gas.mu0 * t * flow_vars.sqrt(t) / (gas.sutherland + t)
    w, beta = wall_factor
    omega = w * mu / (beta * state[0] * row.distance * row.distance)
    return jnp.where(row.kind == 0, jnp.stack((jnp.zeros_like(omega), omega)), inlet[:, None])


@jax.jit
def pin_transport(group, rho, p, gas, plan, inlet, wall_factor, face, ordered):
    if rho.ndim == group.ndim:
        rho = rho[0]
    r = plan.rows
    value = jax.vmap(lambda row: prescribed(row, p, gas, inlet, wall_factor), out_axes=1)(r)
    value = value * take(rho.ravel(), r.ids)
    mode = jnp.where(face < 0, jnp.where(ordered, _BY_FACE, _DECLARED), _ONE_FACE)
    active = ((r.writes & mode) != 0) & ((face < 0) | (face == r.face[:, None]))
    ids = jnp.where(active, r.ids, _DROP)
    q = group.reshape(group.shape[0], -1)
    return q.at[:, ids].set(value, mode='drop', wrap_negative_indices=False).reshape(group.shape)


@jax.jit
def ghosts(phi, p, geo, gas, plan, inlet, wall_factor):
    kw = phi.shape[0] == 2
    v = phi.reshape(phi.shape[0], -1)
    r = plan.rows

    def evaluate(row):
        value = prescribed(row, p, gas, inlet, wall_factor)
        normal = jnp.take(
            take(geo.area.reshape(3, 3, -1), row.padded), row.face // 2, axis=0, mode='clip'
        )
        vel = take(p.reshape(5, -1)[1:4], row.padded)
        incoming = (2 * (row.face % 2) - 1) * jnp.sum(normal * vel, axis=0) < 0
        return value, incoming

    value, incoming = jax.vmap(evaluate, out_axes=(1, 0))(r)
    if kw:
        node = jnp.where((r.writes & _BY_FACE) != 0, r.padded, _DROP)
        v = v.at[:, node].set(value, mode='drop', wrap_negative_indices=False)
        # k-ω 远场流出不写，退回到该面最后一个壁面或入口赋值。
        use = (r.writes & jnp.where(incoming, _GHOST, _ONE_FACE)) != 0
    else:
        value = jnp.where((r.kind[:, None] == 3) & ~incoming, take(v, r.padded), value)
        use = (r.writes & _GHOST) != 0
    dest = jnp.where(use[:, None, :], r.ghosts, _DROP)
    return (
        v.at[:, dest]
        .set(value[:, :, None, :], mode='drop', wrap_negative_indices=False)
        .reshape(phi.shape)
    )


@jax.jit
def finish(rhs, density_rhs, rows, inlet, diffusion=None):
    if diffusion is not None:
        rhs += diffusion
    if density_rhs.ndim == rhs.ndim:
        density_rhs = density_rhs[0]

    ids = jnp.where((rows.writes & _DECLARED) != 0, rows.ids, _DROP)
    if rhs.shape[0] == 1:
        value = jnp.where(rows.kind[:, None] == 1, inlet[0] * take(density_rhs.ravel(), ids), 0.0)
    else:
        value = 0.0
    q = rhs.reshape(rhs.shape[0], -1)
    return q.at[:, ids].set(value, mode='drop', wrap_negative_indices=False).reshape(rhs.shape)


@jax.jit
def gradients(phi, geo, vg, plan):
    h = (phi.shape[-1] - geo.inverse.shape[-1]) // 2
    degree = vg.extrapolation.shape[1]
    # 参考标量 derivative 传布尔闭合标志，独立于分子梯度的 viscous_end_order。
    d = jnp.stack(
        [
            viscous_ops.logical_derivative(
                flow_vars.trim(phi, h), vg.closed, degree, 4, geo.spacing, a
            )
            for a in range(3)
        ],
        axis=1,
    )
    if phi.shape[0] == 2:

        def project(g, r):
            a = r.face // 2
            metric = take(geo.area.reshape(3, 3, -1), r.padded)
            dots = jnp.sum(metric * jnp.take(metric, a, axis=0, mode='clip'), axis=1)
            part = take(g, r.ids)
            error = jnp.sum(part * dots, axis=1)
            correction = jnp.where(r.kind == 2, error / jnp.take(dots, a, axis=0, mode='clip'), 0.0)
            return g.at[:, a, r.ids].add(
                -correction, mode='drop', wrap_negative_indices=False
            ), None

        d = jax.lax.scan(project, d.reshape(2, 3, -1), plan.rows)[0].reshape(d.shape)
    elif plan.projection:
        ids, matrix = plan.projection
        g = d.reshape(3, -1)
        values = jnp.einsum('nij,jn->in', matrix, take(g, ids), precision=jax.lax.Precision.HIGHEST)
        d = g.at[:, ids].set(values, mode='drop', wrap_negative_indices=False).reshape(d.shape)
    return d


@jax.jit
def pack(coefficient, logical, geo, state=None):
    """coefficient 为 rho*nu 或 mu+mu_t/sigma，输出 [分量,法向/交叉/全通量,轴,...]。"""
    if state is not None:
        coefficient = state[0] * coefficient
    h = (geo.area.shape[-1] - geo.inverse.shape[-1]) // 2
    area = geo.area[..., h:-h, h:-h, h:-h]
    coeff = coefficient * geo.inverse
    diagonal, cross = [], []
    for a in range(3):
        mixed = 0.0
        for b in range(3):
            metric = sum(area[a, k] * area[b, k] for k in range(3))
            if a == b:
                diagonal.append(coeff * metric)
            else:
                mixed += coeff * metric * logical[:, b]
        cross.append(mixed)
    normal, mixed = jnp.stack(diagonal, axis=1), jnp.stack(cross, axis=1)
    return jnp.stack((normal, mixed, mixed + normal * logical), axis=1)


@jax.jit
def diffuse(rhs, phi, flux, geo, ends, source=None):
    if source is not None:
        rhs += source
    h = (phi.shape[-1] - rhs.shape[-1]) // 2
    central = (slice(h, -h),) * 3
    f = flux.reshape(phi.shape[0], 3, 3, *phi.shape[-3:])
    kw = phi.shape[0] == 2
    total = 0.0
    for a in range(3):
        spacing = geo.spacing[a]
        direction = f[:, :, a]
        d, c, full = direction[(slice(None), slice(None), *central)].swapaxes(0, 1)
        here = phi[(slice(None), *central)]

        def half(step):
            at = list(central)
            at[2 - a] = slice(h + step, h + step + rhs.shape[-1 - a])
            nd, nc = direction[(slice(None), slice(0, 2), *at)].swapaxes(0, 1)
            other = phi[(slice(None), *at)]
            delta = other - here if step == 1 else here - other
            return 0.5 * (d + nd) * delta / spacing + 0.5 * (c + nc)

        plus, minus = half(1), half(-1)
        end = ends[a]
        wall = jnp.where(abs(end) == 2, 0.0, full)
        value = (
            jnp.where(end == 0, plus - minus, 2 * jnp.where(end < 0, plus - wall, wall - minus))
            / spacing
        )
        if kw:
            total += value
        else:
            rhs += geo.inverse * value
    if kw:
        total = geo.inverse * total
        if source is not None:
            # 独立返回面扩散量用于诊断，在 finish 再相加，保留原有舍入点。
            return rhs, jnp.zeros_like(rhs) + total
        rhs += total
    return rhs


@jax.jit
def positive_update(state, increment, damping):
    scale = jnp.where(state > 0.0, state, 1.0)
    decay = scale * jnp.exp(jnp.minimum(damping * increment / scale, 0.0))
    return jnp.where(
        increment > 0.0, state + damping * increment, jnp.where(state > 0.0, decay, state)
    )


@jax.jit
def project_increment(increment, rows):
    """入口和壁面上的组增量为零，保留其余节点。"""
    return finish(
        increment,
        jnp.zeros_like(increment[0]),
        rows,
        jnp.zeros((increment.shape[0],), increment.dtype),
    )


@jax.jit
def group_timestep(
    hydro, area, inverse, spacing, diffusivity, source_jacobian, cfl, diffusion_rate=None
):
    """沿用组输运的局地对流、扩散和源项预算。"""
    velocity = hydro[1:4] / hydro[0]
    rate = jnp.zeros_like(source_jacobian)
    squared = jnp.zeros_like(inverse)
    for axis in range(3):
        h = spacing[axis] if jnp.ndim(spacing) else spacing
        normal = area[axis]
        rate += abs(jnp.sum(normal * velocity, axis=0)) * inverse / h
        magnitude = flow_vars.sqrt(jnp.sum(normal * normal, axis=0)) * inverse / h
        squared += magnitude * magnitude
    rate += 2.0 * diffusivity * squared if diffusion_rate is None else diffusion_rate
    return cfl / (rate + source_jacobian)
