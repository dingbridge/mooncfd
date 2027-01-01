"""多设备回收入口、启动扰动和合成湍流入口。"""

from collections import defaultdict
from functools import partial
from math import prod
from types import SimpleNamespace
from weakref import proxy

import jax
import jax.numpy as jnp
import numpy as np

from . import bc as boundary_ops
from . import grid as mesh_grid
from . import inflow as inlets


def _line(catalog, name, component):
    """只读启动谱实际使用的核心线。不能同时取三个方向的包围盒。"""
    g = catalog.blocks[name].grid
    axis = 2 - component
    stride = prod(g.padded_shape[axis + 1 :])
    start = np.ravel_multi_index((g.halo,) * 3, g.padded_shape)
    ids = start + stride * np.arange(g.shape[axis], dtype=np.int64)
    return catalog.take(name, ids)[component]


def startup(assembly, setup, dtype):
    """返回单块启动谱生成器，闭包只捕获标量和目录。"""

    catalog = assembly.catalog
    inlet, wall_y, spec, span, domain, spacing, x1 = setup
    x0 = domain["x0"]
    for name in catalog.blocks:
        if name != inlet:
            x = _line(catalog, name, 0)
            x0, x1 = min(x0, float(x.min())), max(x1, float(x.max()))
    domain.update(x0=x0, lx=x1 - x0)
    scales = spec["length_scales"]
    if not all(np.isfinite(scales[a]) and scales[a] > 0 for a in ("x", "z")):
        raise ValueError("Startup length scales must be finite and positive")

    def velocity(name):
        g = catalog.blocks[name].grid
        x, y, z = (_line(catalog, name, c) for c in range(3))
        coords = (
            z[:, None, None],
            np.maximum(y - wall_y, 0.0)[None, :, None],
            x[None, None, :],
        )
        return inlets.synthetic_modes(
            g.shape,
            coords,
            **spec,
            domain=domain,
            span=span,
            spacing=spacing,
            dtype=dtype,
        )

    return velocity


# 回收站与入口可以分属不同设备。接受步只更新一份主机缩放状态。
def _friction(p, at, mu, dy):
    rho = p[0, :, 0, at]
    u, w = p[1, :, 1, at], p[3, :, 1, at]
    ut = jnp.sqrt((mu * jnp.sqrt(u * u + w * w) / dy) / rho)
    return ut.mean(axis=0).mean(), rho.mean(axis=0).mean()


@partial(jax.jit, static_argnums=(3, 4))
def _inlet(p, mu, dy, h, nodes):
    core = p[:, h : h + nodes, h:-h, h:-h]
    return _friction(core, slice(5), mu, dy)[0]


@partial(jax.jit, static_argnums=(4, 5))
def _sample(p, local_inlet, mu, dy, h, nodes, i):
    core = p[:, h : h + nodes, h:-h, h:-h]
    window = jax.lax.dynamic_slice_in_dim(core, i - 4, 9, axis=3, allow_negative_indices=False)
    plane = window[..., 4]
    ut, rho = _friction(window, slice(None), mu, dy)
    # 密度只参与两个展向均值，逐点涨落只用 u、v、w、T。
    rows = (
        plane[1:].ravel(),
        plane[0].mean(0),
        (plane[0] * plane[4]).mean(0),
        jnp.stack((ut, rho)),
    )
    if local_inlet is not None:
        rows += (_inlet(local_inlet, mu, dy, h, nodes)[None],)
    return jnp.concatenate(rows)


class _Core(inlets.RecyclingInflow):
    def _bind(self, *, generated=False):
        # 构造期间先完成解析场和外缘上洗，二者只发布一次。
        if not self.ready:
            return
        # 生成的周期场首尾相同。恢复时逐点保留载荷中的原值。
        nodes = self.span_nodes if generated else self.nz
        device = self.solver.assembly.placement.device_for(self.block)
        field = jax.device_put(self.field[:, :nodes].copy(), device)
        if nodes != self.nz:
            field = jnp.concatenate((field, field[:, :1]), axis=1)
        boundary_ops.bind_inlet_field(self.solver, self.region_name, {self.block: field})

    def __init__(self, owner, sample, *, block, **kwargs):
        self.ready = False
        super().__init__(owner, block=sample, **kwargs)
        self.block, self.sample_block = block, sample

    def initialize(self, solver, remote):
        self.remote = remote
        wall = (
            self.dtype(self._wall_viscosity(self.wall_temperature)),
            self.y[1] - self.y[0],
        )
        put = solver.assembly.placement.upload
        self.sample_wall, self.index = put(self.sample_block, (wall, np.int32(self.i_recycle)))
        if remote:
            self.inlet_wall = put(self.block, wall)
        self.ready = True
        self._bind(generated=True)

    def samples(self):
        p = self.solver.p
        h, nodes = self.grid.halo, self.span_nodes
        inlet = p[self.block]
        packed = _sample(
            p[self.sample_block],
            None if self.remote else inlet,
            *self.sample_wall,
            h,
            nodes,
            self.index,
        )
        if self.remote:
            return packed, _inlet(inlet, *self.inlet_wall, h, nodes)
        return packed, None

    def update(self, step):
        packed, ut = jax.device_get(self.samples())
        if ut is None:
            packed, ut = packed[:-1], packed[-1]
        wall = float(ut), float(packed[-2]), None, float(packed[-1])
        result = self._rescale(step, packed[:-2], wall)
        self._bind(generated=True)
        return result

    def _friction_velocity(self, wall):
        return wall

    def _statistics(self, packed):
        values = packed[: -2 * self.ny].reshape(4, self.span_nodes, self.ny)
        mean = np.empty((5, self.ny), self.dtype)
        mean[0] = packed[-2 * self.ny : -self.ny]
        mean[1:] = values.mean(axis=1)
        if self.bounded_span:
            mean[3] = 0.0
        fluc = np.empty((5, self.nz, self.ny), self.dtype)
        fluc[0] = 0.0
        fluc[1:, : self.span_nodes] = values - mean[1:, None, :]
        if self.span_nodes != self.nz:
            fluc[:, -1] = fluc[:, 0]
        return mean, packed[-self.ny :], fluc


class Controller(inlets.RecyclingMultiblock):
    def _sample_plane(self, block, coords, x_recycle):
        if self.sample_block == block.name:
            return super()._sample_plane(block, coords, x_recycle)
        # 跨块时两根 y 线各自平直仍可能有不同的首层间距。
        h = block.grid.halo
        source = coords[1, h, h:-h, h]
        target = self.station[1][1, 0]
        if not np.allclose(source - source[0], target - target[0], rtol=1e-9, atol=0.0):
            raise ValueError("Inlet and recycle wall-normal distances differ")
        return self.sample_block, *self.station

    def _make_inflow(self, owner, **options):
        return _Core(owner, self.sample_block, **options)

    def __init__(self, state, stations, xyz):
        catalog = state.mesh
        name, sample, spec = stations.inlet, stations.sample, stations.spec
        grid = catalog.blocks[name].grid
        self.sample_block, self.station = sample, stations.station
        regions = {n: b.regions for n, b in state.bc.items()}
        if name != sample:
            if grid.nx < 5:
                raise ValueError("The inlet friction window requires five columns")
            inlets._validate_wall_layout(state, sample, regions, float(spec["wall_temperature"]))
            if inlets._span_layout(catalog, sample, spec.get("span")) != inlets._span_layout(
                catalog, name, spec.get("span")
            ):
                raise ValueError("Inlet and recycle span layouts differ")
        # 单卡配置器只接触入口块原坐标和已经截取的回收面。
        inlet = SimpleNamespace(name=name, grid=grid, coordinates=xyz)
        mesh = SimpleNamespace(
            blocks={name: inlet},
            boundaries=catalog.boundaries,
            connections=catalog.connections,
        )
        owner = SimpleNamespace(
            mesh=mesh,
            dtype=state.dtype,
            model=None,
            configuration=state.configuration,
            assembly=SimpleNamespace(
                geometry=catalog.blocks, boundary=SimpleNamespace(regions=regions)
            ),
        )
        super().__init__(owner, spec)
        del self.station
        self._mesh = catalog
        ranks = state.assembly.placement.assignment.rank_of
        self.owner_rank, self.sample_rank = ranks[name], ranks[sample]
        self.connect(state)
        self.inflow.initialize(state, self.owner_rank != self.sample_rank)
        if self.startup:
            h = grid.halo
            setup = (
                name,
                float(xyz[1, h, h, h]),
                self.startup,
                self.span,
                self._startup_domain,
                self._startup_spacing,
                float(xyz[0, h, h, grid.interior[2]].max()),
            )
            self.velocity = startup(state.assembly, setup, state.dtype)

    def connect(self, solver):
        self._owner = self.inflow.solver = proxy(solver)
        if solver.model is not None:
            parameters = solver.model.models[self.owner_rank_block].parameters
            self.inflow.inlet_k_value = float(parameters.get("inlet_k", self.inflow.inlet_k_floor))

    def startup_field(self, name, shape):
        if self.startup and name in self._mesh.blocks:
            return self.velocity(name)
        return None

    def restore_state(self, payload):
        self.inflow.restore_state(payload)
        self._owner.stamp = None


class Stations:
    """装配采样块时只保留截面。单卡配置器使用的入口块随后单独读入。"""

    def __init__(self, catalog, spec, sample, dtype):
        patches = [p for p in catalog.boundaries if p.label == spec["label"]]
        if len(patches) != 1 or patches[0].face != "x-low":
            raise ValueError("Recycling requires exactly one x-low inlet patch")
        self.inlet = patches[0].block
        self.sample = self.inlet if sample is None else sample
        if self.sample not in catalog.blocks:
            raise ValueError(f"Unknown recycling sample block {self.sample!r}")
        self.grid = catalog.blocks[self.sample].grid
        if self.grid.shape[:2] != catalog.blocks[self.inlet].grid.shape[:2]:
            raise ValueError("Inlet and recycle tangent grid shapes differ")
        self.spec, self.dtype, self.station = spec, dtype, None

    def add(self, name, xyz):
        if name == self.sample and name != self.inlet:
            inlets._check_y(name, self.grid, xyz, self.dtype)
            i, plane = inlets._station(
                name, self.grid, xyz, float(self.spec["x_recycle"]), split=True
            )
            self.station = i, plane.copy()


# 公用合成谱，入口区域在消费该区域的设备上求值。
def _planes(catalog, patches):
    """单卡的几何校验只读 x 两端。紧凑坐标的末轴只含命中的入口面。"""
    faces = defaultdict(set)
    for patch in patches:
        if patch.face in ("x-low", "x-high"):
            faces[patch.block].add(patch.face)
    blocks = {}
    for name, sides in faces.items():
        grid = catalog.blocks[name].grid
        shape = (*grid.shape[:2], len(sides))
        for i, side in enumerate(sorted(sides, key=mesh_grid.FACES.index)):
            ids = mesh_grid._face_indices(grid, side, (0, 0), grid.shape[:2])
            face = catalog.take(name, mesh_grid._padded_indices(ids, grid))
            if i == 0:
                coordinates = np.empty((3, *shape), face.dtype)
            coordinates[..., i] = face.reshape(3, *shape[:2])
        blocks[name] = SimpleNamespace(
            grid=SimpleNamespace(shape=shape, halo=0), coordinates=coordinates
        )
    return SimpleNamespace(blocks=blocks, boundaries=patches)


@jax.jit
def _synthesize(state, amplitudes, omega, phase, rows, time):
    return tuple(
        inlets.synthesize(state, amplitudes, spatial, omega, phase, envelope, time)
        for spatial, envelope in rows
    )


class Synthetic(inlets.SyntheticTurbulentInlet):
    def __init__(self, solver, mapping, patches):
        a = solver.assembly
        mesh = _planes(a.catalog, patches)
        context = SimpleNamespace(
            dtype=solver.dtype, bc=solver.bc, mesh=mesh, placement=a.placement
        )
        super().__init__(context, mesh, mapping)
        self.solver = solver

    def _prepare(self, solver, patches):
        # 模态和相位按所有入口的并集只生成一次。区域表随所属设备一起上传。
        self.regions = self._plans(solver, patches, np.asarray)
        groups = defaultdict(list)
        for plan in self.regions:
            groups[solver.placement.device_for(plan.block)].append(plan)
        self.batches = {}
        spectrum = self.state, self.amplitudes, self.omega, self.phase_temporal.T
        for device, plans in groups.items():
            local = tuple((p.spatial, p.envelope) for p in plans)
            shared, rows = solver.placement.upload(plans[0].block, (spectrum, local))
            for plan, (spatial, envelope) in zip(plans, rows):
                plan.omega, plan.phase_t = shared[2:]
                plan.spatial, plan.envelope = spatial, envelope
            self.batches[device] = (shared, rows, plans)

    def update(self, t):
        if self._last_t == t:
            return
        for device, (shared, rows, plans) in self.batches.items():
            fields = _synthesize(*shared, rows, self.state.dtype.type(t))
            with jax.default_device(device):
                for plan, field in zip(plans, fields):
                    plan.buffer = field
                    self.solver.bc[plan.block].bind_inlet_field(plan.name, field.reshape(5, -1))
        self._last_t = t
        self.solver.stamp = None


def attach(solver, boundary_config):
    labels = {k for k, v in boundary_config.items() if v.get("type") == "turbulent_inlet"}
    if not labels:
        return None
    patches = [p for p in solver.assembly.catalog.boundaries if p.label in labels]
    inlet = Synthetic(solver, boundary_config, patches)
    inlet.update(solver.time)
    return inlet
