"""多设备求解入口。装配求解器、初始化流场并组织时间推进。"""

from dataclasses import asdict, replace
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import NamedTuple
from weakref import proxy
from zipfile import ZipFile

import jax
import jax.numpy as jnp
import numpy as np

from . import advance as stepping
from . import bc as boundary_ops
from . import config as settings_api
from . import exchange as exchanges
from . import run as run_cli
from . import turbulence as turbulence_ops
from . import variables as flow_vars
from .distributed_bc import BoundaryBuilder, State, select_fields, boundary
from .distributed_exchange import Layout
from .distributed_flux import Builder, evaluate, evaluate_sensor, prepare_sensors, viscous_plan
from .distributed_grid import assemble, catalog_from_config
from .distributed_inflow import Controller, Stations, attach
from .distributed_io import read_region, restore
from .distributed_steady import BDF2DPLUR, ImplicitLayout, SteadySolver
from .distributed_turbulence import Coupling

# 兼容原有导入路径。直接导出实现对象，不参与上面的求解器依赖。
from .distributed_bc import fields_at_time as fields_at_time
from .distributed_exchange import (
    Exchange as Exchange,
    Plan as Plan,
    _faces as _faces,
    build_plan as _plan,
    _upload as _upload,
    apply_many as apply_many,
)
from .distributed_flux import (
    OperatorBlock as OperatorBlock,
    Sensor as Sensor,
    _collect as _collect,
    hydro_rhs as hydro_rhs,
)
from .distributed_grid import (
    Assembly as Assembly,
    Batch as Batch,
    BlockAssignment as BlockAssignment,
    Catalog as Catalog,
    CatalogBlock as CatalogBlock,
    Coordinates as Coordinates,
    DevicePlacement as DevicePlacement,
    Gather as Gather,
    Graph as Graph,
    Scatter as Scatter,
    _layout as _layout,
    adjacency as adjacency,
    assign_blocks as assign_blocks,
    assign_native as assign_native,
    batches as batches,
    build_graph as build_graph,
    build_metrics as build_metrics,
    cgns_catalog as cgns_catalog,
    coordinate_sha as coordinate_sha,
    crossing as crossing,
    face_pair as face_pair,
    group_routes as group_routes,
    identity as identity,
    interfaces as interfaces,
    native_catalog as native_catalog,
    patch_size as patch_size,
    shell as shell,
)
from .distributed_inflow import Synthetic as Synthetic, startup as startup
from .distributed_io import (
    BUFFER_BYTES as BUFFER_BYTES,
    Archive as Archive,
    load as load,
    load_flow as load_flow,
    restore_checkpoint as restore_checkpoint,
    save_checkpoint as save_checkpoint,
    save_flow as save_flow,
    write as write,
    write_npz as write_npz,
)
from .distributed_steady import (
    _Step as _Step,
    accept_bdf as accept_bdf,
    accept_steady as accept_steady,
    add_action as add_action,
    attempt as attempt,
    blocks as blocks,
    build as build,
    defect as defect,
    directions as directions,
    face as face,
    finish_delta as finish_delta,
    global_scales as global_scales,
    group as group,
    join as join,
    linear as linear,
    local_dt as local_dt,
    norms as norms,
    reduce as reduce,
    repeat_interface as repeat_interface,
    scales as scales,
    split as split,
    steady_diagonal as steady_diagonal,
    synchronize as synchronize,
)
from .distributed_turbulence import (
    Dynamic as Dynamic,
    Tables as Tables,
    apply_walls as apply_walls,
    prepare_filtering as prepare_filtering,
    prepare_routes as prepare_routes,
)
from .io_flow import digest as file_digest


# 每卡常量与计数，以及有界的命名块初场和首次入口绑定。
class Parameters(NamedTuple):
    gas: settings_api.GasConstants
    dt: object
    coefficients: tuple
    mach_ref: object
    counts: object
    counts_high: object
    error: object


def parameters(cfg, opt, placement, dtype):
    """小参数也是显式设备实参。所有局部块共用同一份，卡间互不引用。"""
    dtype = np.dtype(dtype).type
    mach = opt["flux_mach_ref"]
    host = Parameters(
        settings_api.physics({"physics": asdict(cfg.physics), "epsilon": opt["epsilon"]}, dtype),
        dtype(cfg.dt),
        tuple(np.asarray(row, dtype) for row in stepping.RK_COEFFICIENTS),
        dtype(cfg.physics.mach if mach is None else mach),
        np.zeros(2, np.uint32),
        np.zeros(2, np.uint32),
        np.int32(0),
    )
    return tuple(placement.upload(names[0], host) for names in placement.assignment.blocks_of)


@partial(jax.jit, static_argnums=(2,))
def _uniform_q(values, gas, shape):
    return jnp.broadcast_to(flow_vars.conservative(values, gas)[:, None, None, None], shape)


def fields(
    assembly,
    params,
    *,
    velocity=None,
    initial=None,
    uniform=(1.0, 1.0, 0.0, 0.0, 1.0),
    amplitude=0.0,
):
    """先核成员名，逐块展开、施加扰动、上传、转换并等待完成，不保留主机原始场。"""
    catalog, placement = assembly.catalog, assembly.placement
    dtype = params[0].dt.dtype.type
    if initial is not None:
        initial = Path(initial)
        with ZipFile(initial) as archive:
            if sorted(archive.namelist()) != sorted(n + ".npy" for n in catalog.blocks):
                raise ValueError(f"Initial fields in {initial} must match blocks exactly")
    else:
        base = np.asarray(uniform, dtype=dtype)
        if base.shape != (5,):
            raise ValueError("Uniform state must contain rho/u/v/w/T")

    def prepare(name, shape, gas):
        if initial is not None:
            p = read_region(initial, name, {shape: (None,) * 4}).astype(dtype, copy=False)
        elif not amplitude and velocity is None:
            return _uniform_q(placement.upload(name, base), gas, shape).block_until_ready()
        else:
            p = np.broadcast_to(base[:, None, None, None], shape).copy()
            if amplitude:
                noise = np.random.default_rng(settings_api.block_seed(name)).standard_normal(shape)
                noise *= amplitude
                p += noise
                del noise
        if velocity is not None:
            p[1:4] += velocity(name)
        primitive = placement.upload(name, p)
        del p
        return boundary_ops.to_q(primitive, gas).block_until_ready()

    result = {}
    for name, block in catalog.blocks.items():
        rank = placement.assignment.rank_of[name]
        result[name] = prepare(name, block.grid.conservative_shape, params[rank].gas)
    return result


# 单机多设备的启动入口。装配与刷新成功后才交付设备上的 q、带 halo 的 p 和计划。
class _Builder:
    def __init__(self, raw, cfg, opt, evolution, stations):
        self.stations = stations
        self.raw, self.cfg, self.opt = raw, cfg, opt
        self.evolution = evolution

    def prepare(self, catalog, graph, placement, route_points, dtype):
        bc = boundary(catalog, graph, self.raw, route_points=route_points)
        self.boundary = SimpleNamespace(identity=bc.identity)
        self.builder = BoundaryBuilder(bc, self.cfg.physics, placement, dtype)
        self.layout = Layout(graph, bc, placement, self.opt, self.builder.conservative)
        if self.evolution is not None:
            self.evolution.prepare(self.layout, graph, bc, self.cfg, self.opt, dtype)

    def begin(self, coords):
        if self.evolution is not None and self.evolution.model is not None:
            self.evolution.model.tables.begin(coords)

    def add(self, name, values, xyz, corners):
        if self.stations is not None:
            self.stations.add(name, xyz)
        self.builder.add(name, values)
        if self.evolution is not None:
            self.evolution.operators.add(name, values, xyz, corners)
            if self.evolution.implicit is not None:
                self.evolution.implicit.add(name, values["data"], self.builder.placement)

    def finish(self, upload, packets, coords):
        self.bc = self.builder.finish()
        self.exchange = self.layout.finish(upload, packets, self.evolution)
        self.read_coordinates = coords.read if self.raw.get("inflow") else None
        del self.layout, self.builder


def initialize_state(
    config,
    mesh,
    ranks,
    *,
    dtype=np.float64,
    backend="gpu",
    mapping=None,
    indices=None,
    method="weighted",
    tile_points=1 << 20,
    route_points=1 << 14,
    initial=None,
    uniform=(1.0, 1.0, 0.0, 0.0, 1.0),
    amplitude=0.0,
    sample_block=None,
    _evolution=None,
    _restart=False,
):
    """在 backend.configure 后调用，返回已完成第一次边界刷新的多卡状态。

    sample_block 缺省在入口块内定位 x_recycle。显式指定其他采样块时，
    两块须有相同的切向网格和等温壁，回收截面的九列窗须完整落在该块内。
    """
    catalog = catalog_from_config(config, mesh)
    cfg, opt = settings_api.configuration(config, "multiblock")
    if not all(b.curved for b in catalog.blocks.values()):
        raise NotImplementedError("v3 multiblock affine blocks wired after curved path")
    spec = config.get("inflow")
    stations = None
    if spec:
        stations = Stations(catalog, spec, sample_block, dtype)
    builder = _Builder(config, cfg, opt, _evolution, stations)
    a = assemble(
        catalog,
        ranks,
        dtype=dtype,
        backend=backend,
        mapping=mapping,
        indices=indices,
        method=method,
        tile_points=tile_points,
        route_points=route_points,
        builder=builder,
    )
    params = parameters(cfg, opt, a.placement, dtype)
    a = replace(a, boundary=builder.boundary)
    state = State(a, cfg, opt, params, builder.exchange, builder.bc, {}, {})
    mapping = config["boundary_mapping"]
    if spec:
        mapping = {k: v for k, v in mapping.items() if k != spec["label"]}
    state.synthetic_inlet = attach(proxy(state), mapping)
    velocity = None
    if stations is not None:
        controller = Controller(state, stations, builder.read_coordinates(stations.inlet))
        state.inflow_controller = controller
        if controller.startup:
            velocity = controller.velocity
    del builder, stations
    if _restart:
        return state
    state.q = fields(
        a,
        params,
        velocity=velocity,
        initial=initial,
        uniform=uniform,
        amplitude=amplitude,
    )
    state.refresh(0.0, first=True)
    for names in a.placement.assignment.blocks_of:
        jax.block_until_ready(tuple((state.q[n], state.p[n]) for n in names))
    return state


# 多设备多块显式和隐式推进。块内沿用单卡算子，跨块只交换本阶段需要的量。
class _Evolution:
    def __init__(self, turbulence, initial, tile_points):
        self.turbulence, self.initial, self.tile_points = (
            turbulence,
            initial,
            tile_points,
        )
        self.model = None

    def prepare(self, layout, graph, bc, cfg, opt, dtype):
        steady = opt["mode"] == "steady"
        if not steady and opt["time_method"] not in ("SSPRK3", "BDF2_DPLUR"):
            raise KeyError(opt["time_method"])
        self.operators = Builder(bc, cfg, opt, layout.placement, dtype)
        self.implicit = None
        if steady or opt["time_method"] == "BDF2_DPLUR":
            self.operators.node_area = True
            self.implicit = ImplicitLayout(graph, layout, bc, steady)
        self.sensor = prepare_sensors(layout, graph, bc, self.operators.spec)
        choice = self.turbulence
        if isinstance(choice, dict):
            choice = choice["choice"]
        if choice not in (None, "none"):
            self.model = Coupling(
                layout,
                graph,
                bc,
                cfg,
                opt,
                dtype,
                self.turbulence,
                self.initial,
                self.tile_points,
            )
            self.operators.tables = self.model.tables
            self.operators.node_area = True
        if opt["viscous"]:
            layout.plans["viscous"] = viscous_plan(layout, graph, cfg.schemes.viscous)

    def bind(self, placement, plans):
        self.sensor = self.sensor.finish(placement, plans)
        self.viscous = plans.get("viscous")
        if self.model is not None:
            self.model.bind(plans)


@partial(jax.jit, donate_argnums=2, static_argnames=("project",))
def _update(original, current, rhs, dt, coeff, groups, project):
    flow = tuple(
        stepping.update(a, b, r, dt, coeff, True) for a, b, r in zip(original, current, rhs)
    )
    updated = []
    for a, b, r in groups:
        value = stepping.update(a, b, r, dt, coeff, True)
        updated.append(turbulence_ops.project(value) if project else value)
    return flow, tuple(updated)


@jax.jit
def _copy(fields):
    return tuple(x.copy() for x in fields)


@jax.jit
def _physical(q, p, gas, groups):
    flow = jnp.stack([boundary_ops.check(a, b, gas) for a, b in zip(q, p)]).all()
    valid = jnp.stack([turbulence_ops.valid(v) for v in groups]).all() if groups else True
    return jnp.stack((valid, flow))


@jax.jit
def _rho_min(fields):
    return jnp.min(jnp.stack([v[0].min() for v in fields]))


class Solver(State):
    steady_driver = SteadySolver
    bdf2_driver = BDF2DPLUR

    def __init__(self, state, setup, shared_faces, tile_points, publish_feedback):
        super().__init__(**vars(state))
        self.spec, self.sensor, self.viscous = setup.operators.spec, setup.sensor, setup.viscous
        self.is_interface = self.spec.flux in settings_api.INTERFACE_FLUXES
        self.shared = shared_faces and not self.options["deferred_faces"]
        self.publish_rhs = replace(self.exchange.publication, stage="rhs")
        self.publish_feedback = publish_feedback
        self.groups = self.assembly.placement.assignment.blocks_of
        self.tile_points = tile_points
        self.counts = [(p.counts, p.counts_high) for p in self.params]
        self.transverse = tuple(
            self.assembly.placement.upload(names[0], np.bool_(self.options["shock_transverse_hll"]))
            if self.is_interface
            else None
            for names in self.groups
        )
        self.marks, self.mass, self.faces, self.alpha = {}, {}, [], None
        self.time, self.step_count = 0.0, 0
        self.stamp = None
        self.valid = bool(self.q)
        self.mode = self.options["mode"]
        self.model = self.turbulence_mb = setup.model
        if self.model is not None:
            self.model.owner = proxy(self)

        self.steady = self.bdf2 = None
        self.steady_controls = {
            k: self.options[k] for k in ("cfl", "steady_max_steps", "steady_rtol", "steady_atol")
        }
        if self.synthetic_inlet is not None:
            self.synthetic_inlet.solver = proxy(self)
        if self.valid:
            self._finish(setup)

    def _finish(self, setup, *, restored_inlet=False):
        # 几何 halo 与首场共享节点合并发布后才能提取面度量。
        operators = setup.operators.finish(self)
        self.geo = {n: b.geo for n, b in operators.items()}
        self.vg = {n: b.vg for n, b in operators.items()}
        self.metrics = {n: b.metrics for n, b in operators.items()}
        self.boundary_area = {n: b.boundary_area for n, b in operators.items()}
        if self.model is not None:
            self.model.finish(self, setup.operators.curved)
        if setup.implicit is not None:
            self.implicit = setup.implicit
            self.implicit.finish(self)
        if self.inflow_controller is not None and not restored_inlet:
            self.inflow_controller.connect(self)

    advance = run_cli.advance

    def minimum_density(self):
        # 数值诊断只在主机使用。每卡先合并本地块，再一起取回每卡一个标量。
        local = tuple(_rho_min(select_fields(self.q, names)) for names in self.groups)
        return min(map(float, jax.device_get(local)))

    def _total(self, index):
        return sum(
            (int(high[index]) << 32) + int(low[index]) for low, high in jax.device_get(self.counts)
        )

    def interface_fallbacks(self):
        return self._total(0)

    def interface_triggers(self):
        return self._total(1)

    def compute_rhs(self, q=None, *, time=None, groups=None):
        if not self.valid:
            raise RuntimeError("Invalid solver state")
        at = self.time if time is None else time
        try:
            self.loaded_properties = None
            if self.model is not None:
                self.model.clear_work()
            if q is not None or self.stamp != at:
                # 初次 RHS 按单卡语义再次应用开口。保留步首 q0 和调用者传入的场。
                source = self.q if q is None else q
                self.q = {}
                for names in self.groups:
                    self.q.update(zip(names, _copy(select_fields(source, names))))
                self.refresh(at, synchronized=q is None)
                self.stamp = None
            self.mass, self.faces, self.marks = {}, [], {}
            self.marks, self.alpha = evaluate_sensor(self)
            return evaluate(self, groups)
        except Exception:
            self.valid = False
            raise

    def step(self):
        if not self.valid:
            raise RuntimeError("Invalid solver state")
        cfg = self.configuration
        try:
            if self.mode == "steady":
                if self.steady is None:
                    self.steady = self.steady_driver(proxy(self))
                accepted = self.steady.step()
                if accepted:
                    self.loaded_properties = None
                return accepted
            dt = min(cfg.dt, cfg.end_time - self.time)
            if dt <= 0:
                return 0.0
            if self.options["time_method"] == "BDF2_DPLUR":
                if self.bdf2 is None:
                    self.bdf2 = self.bdf2_driver(proxy(self))
                accepted = self.bdf2.step(dt)
                self.loaded_properties = None
                return accepted
            q0 = self.q
            model = self.model
            g0 = None if model is None else model.group_q
            sizes = tuple(p.dt for p in self.params)
            if dt != cfg.dt:
                sizes = jax.device_put(
                    tuple(x.dtype.type(dt) for x in sizes),
                    self.assembly.placement.devices,
                )
            for stage, (f, end) in enumerate(stepping.STAGES):
                rhs = self.compute_rhs(time=self.time + f * dt)
                current = self.q if stage else q0
                updated, transported = {}, {}
                for rank, names in enumerate(self.groups):
                    rows, group_rows = _update(
                        select_fields(q0, names),
                        select_fields(current, names),
                        select_fields(rhs, names),
                        sizes[rank],
                        self.params[rank].coefficients[stage],
                        ()
                        if model is None
                        else tuple(
                            (
                                g0[n],
                                model.group_eval[n] if stage else g0[n],
                                model.group_rhs[n],
                            )
                            for n in names
                        ),
                        model is not None and not model.kw,
                    )
                    updated.update(zip(names, rows))
                    transported.update(zip(names, group_rows))
                del rhs, current, rows
                self.q = updated
                if model is not None:
                    model.group_q = transported
                self.stamp = None
                self.refresh(self.time + end * dt, synchronized=True)
                self.stamp = self.time + end * dt
            # 在提交时钟前结束所有卡的异步工作，设备错误不能留下已接受的步号。
            jax.block_until_ready((self.q, self.p, transported))
            every = cfg.state_check_every
            if every and (self.step_count + 1) % every == 0:
                flags = []
                for rank, names in enumerate(self.groups):
                    flags.append(
                        _physical(
                            select_fields(self.q, names),
                            select_fields(self.p, names),
                            self.params[rank].gas,
                            select_fields(transported, names) if model is not None else (),
                        )
                    )
                group_ok, flow_ok = np.all(jax.device_get(flags), axis=0)
                if not group_ok:
                    raise exchanges.InvalidStateError(
                        "transported group state must be a nonnegative conserved density"
                    )
                if not flow_ok:
                    raise exchanges.InvalidStateError("Invalid accepted state")
            self.time += dt
            self.step_count += 1
            return dt
        except Exception:
            self.valid = False
            raise


def initialize(
    config,
    mesh,
    ranks,
    *,
    shared_faces=True,
    tile_points=1 << 20,
    turbulence=None,
    turbulence_initial=None,
    groups=None,
    publish_feedback=False,
    sample_block=None,
    restart=None,
    scheduled=False,
    **options,
):
    """与 initialize_state 共用逐块输入和首次刷新，另建推进所需的设备表。

    回收站默认在入口块内，跨块时用 sample_block 指明采样块。含入口控制器的
    完整接受步用 solver.advance()，与单卡 run.advance(solver) 共用时序。
    restart 接收全局 flow 文件或分片 checkpoint 目录，直接装载，不生成替代初场。
    """
    choice = turbulence["choice"] if isinstance(turbulence, dict) else turbulence
    if config.get("inflow") and choice in ("kw", "sst", "sst-legacy"):
        raise ValueError("Recycling requires a resolved wall or wall-model coupling")
    setup = _Evolution(turbulence, turbulence_initial, tile_points)
    if restart is not None and (
        groups is not None or options.get("initial") is not None or options.get("amplitude")
    ):
        raise ValueError("A restart already supplies the initial state and groups")
    state = initialize_state(
        config,
        mesh,
        ranks,
        tile_points=tile_points,
        sample_block=sample_block,
        _evolution=setup,
        _restart=restart is not None,
        **options,
    )
    solver = Solver(state, setup, shared_faces, tile_points, publish_feedback)
    if restart is not None:
        return restore(solver, restart, scheduled=scheduled, _setup=setup)
    if solver.model is not None:
        solver.model.initialize(groups)
    return solver
