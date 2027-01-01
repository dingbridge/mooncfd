"""多设备网格切片、全局流场与分片检查点。按片在设备与主机之间搬运数值场。"""

import json
from contextlib import contextmanager
from copy import copy, deepcopy
from functools import partial
from math import prod
from pathlib import Path
from tempfile import TemporaryDirectory
from weakref import proxy
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

import jax
import jax.numpy as jnp
import numpy as np
from numpy.lib import format as npy

from . import bc as boundary_ops
from . import config as settings_api
from . import exchange as exchanges
from . import grid as mesh_grid
from . import inflow as inlets
from . import io_flow
from . import turbulence as turbulence_ops
from . import variables as flow_vars

# 仅限制每次暂存的大小，不限制成员、块或存档大小。
BUFFER_BYTES = 8 << 20
_CHUNK = 512 * 1024


def _tiles(shape, width, order=False):
    axes = shape[::-1] if order else shape
    axis = len(axes) - 1
    while axis and prod(axes[axis:]) <= width:
        axis -= 1
    count = max(1, width // prod(axes[axis + 1 :]))
    for index in np.ndindex(axes[:axis]):
        for start in range(0, axes[axis], count):
            coords = index + (start,) + (0,) * (len(axes) - axis - 1)
            sizes = (1,) * axis + (min(count, axes[axis] - start),) + axes[axis + 1 :]
            yield (coords[::-1], sizes[::-1]) if order else (coords, sizes)


@partial(jax.jit, static_argnums=2)
def _slice(x, at, sizes):
    return jax.lax.dynamic_slice(x, at, sizes, allow_negative_indices=False)


@partial(jax.jit, donate_argnums=0)
def _put(x, data, at):
    return jax.lax.dynamic_update_slice(x, data, at, allow_negative_indices=False)


def _finite(key, data):
    if data.dtype.kind == "f" and not np.isfinite(data).all():
        raise ValueError(f"Nonfinite archive member {key}")


def write_npz(path, fields, *, compress=False, buffer_bytes=BUFFER_BYTES):
    seen = set()
    method = ZIP_DEFLATED if compress else ZIP_STORED
    with ZipFile(path, "x", compression=method, allowZip64=True) as archive:
        for key, field in fields:
            if key in seen:
                raise ValueError(f"Duplicate archive key {key}")
            seen.add(key)
            with archive.open(key + ".npy", "w", force_zip64=True) as stream:
                if isinstance(field, np.ndarray):
                    _finite(key, field)
                    npy.write_array(stream, field, allow_pickle=False)
                    continue
                npy.write_array_header_2_0(
                    stream,
                    {
                        "shape": field.shape,
                        "fortran_order": False,
                        "descr": npy.dtype_to_descr(field.dtype),
                    },
                )
                for at, sizes in _tiles(field.shape, buffer_bytes // field.dtype.itemsize):
                    data = np.asarray(_slice(field, at, sizes))
                    _finite(key, data)
                    stream.write(memoryview(np.ascontiguousarray(data)).cast("B"))
                    del data
            del field


class _Header:
    # NumPy 某些版本先按声明长度读入，再检查 max_header_size。
    def __init__(self, stream):
        self.stream = stream

    def read(self, n):
        if not 0 <= n <= 10000:
            raise mesh_grid.TopologyError("Invalid NPY header length")
        return self.stream.read(n)


class Archive(ZipFile):
    def keys(self):
        names = self.namelist()
        if len(set(names)) != len(names) or any(not n.endswith(".npy") for n in names):
            raise ValueError("Unexpected or duplicate NPZ entries")
        return {name[:-4] for name in names}

    def _header(self, key, stream, error=ValueError):
        info = self.getinfo(key + ".npy")
        if info.compress_type not in (ZIP_STORED, ZIP_DEFLATED):
            raise error(f"Invalid NPZ compression for {key}")
        version = npy.read_magic(stream)
        if version == (1, 0):
            header = npy.read_array_header_1_0
        elif version in ((2, 0), (3, 0)):
            # 此处接受的标量 dtype 头是 ASCII 子集，v3 的长度字段与 v2 相同。
            header = npy.read_array_header_2_0
        else:
            raise error(f"Invalid NPY version {version}")
        shape, order, dtype = header(_Header(stream))
        if stream.tell() + prod(shape) * dtype.itemsize != info.file_size:
            raise error(f"Invalid member length for {key}")
        return shape, order, dtype

    def metadata(self):
        with self.open("__metadata__.npy") as stream:
            shape, _, dtype = self._header("__metadata__", stream)
            if shape or dtype.kind != "U":
                raise ValueError("Expected scalar flow metadata")
            return np.frombuffer(stream.read(), dtype=dtype).item()

    def check_member(self, key, shape, dtype, *, discarded=False):
        with self.open(key + ".npy") as stream:
            actual, _, source = self._header(key, stream)
            if actual != tuple(shape) or source != dtype:
                raise ValueError(f"Invalid checkpoint member {key}: {actual} {source}")
            # 跨方法不安装旧历史和辅助场，仍须逐片验证其数值及 ZIP 校验和。
            if discarded:
                while data := stream.read(BUFFER_BYTES):
                    _finite(key, np.frombuffer(data, source))

    def get(self, key, shape, dtype, device=None, *, cast=False, buffer_bytes=BUFFER_BYTES):
        with self.open(key + ".npy") as stream:
            actual, order, source = self._header(key, stream)
            if (
                actual != tuple(shape)
                or source.kind != "f"
                or source.itemsize not in (4, 8)
                or (not cast and source != dtype)
            ):
                raise ValueError(f"Unexpected shape or precision for {key}: {actual} {source}")
            if device is None:
                # 仅用于方法标量、稳态窗口及单一入口面。
                value = (
                    np.frombuffer(stream.read(), source)
                    .reshape(shape, order="F" if order else "C")
                    .astype(dtype, copy=False)
                )
                _finite(key, value)
                return value
            width = buffer_bytes // max(source.itemsize, np.dtype(dtype).itemsize)
            result = None
            for at, sizes in _tiles(shape, width, order):
                raw = stream.read(prod(sizes) * source.itemsize)
                value = (
                    np.frombuffer(raw, source)
                    .reshape(sizes, order="F" if order else "C")
                    .astype(dtype, copy=False)
                )
                _finite(key, value)
                chunk = jax.device_put(value, device)
                if sizes == actual:
                    return chunk.block_until_ready()
                if result is None:
                    result = jnp.empty(actual, dtype=dtype, device=device)
                result = _put(result, chunk, at).block_until_ready()
                del raw, value, chunk
            return result


# NPZ/NPY 矩形切片。压缩成员只向前读，跳过的数据也计入 CRC。
def _skip(stream, count):
    # ZipExtFile.seek 可在一次调用中解压数十 MiB，显式限制丢弃缓冲。
    while count:
        data = stream.read(min(_CHUNK, count))
        if not data:
            raise mesh_grid.TopologyError("Truncated NPY member")
        count -= len(data)


def _copy_region(stream, shape, region, target):
    """按源文件的快轴整行分组，单行超过缓冲上限时再切快轴。"""
    itemsize = target.itemsize
    axis = len(shape) - 1
    stride = itemsize
    while axis and stride * shape[axis] <= _CHUNK:
        stride *= shape[axis]
        axis -= 1
    width = _CHUNK // stride
    rows = tuple(range(s.start, s.stop) for s in region[:axis])
    span, tail = region[axis], region[axis + 1 :]
    pos = 0
    for dest in np.ndindex(*(len(row) for row in rows)):
        base = 0
        for i, row, n in zip(dest, rows, shape):
            base = base * n + row.start + i
        for start in range(span.start, span.stop, width):
            count = min(width, span.stop - start)
            offset = (base * shape[axis] + start) * stride
            _skip(stream, offset - pos)
            data = stream.read(count * stride)
            if len(data) != count * stride:
                raise mesh_grid.TopologyError("Truncated NPY member")
            values = np.frombuffer(data, dtype=target.dtype).reshape(count, *shape[axis + 1 :])
            at = start - span.start
            target[(*dest, slice(at, at + count))] = values[(slice(None), *tail)]
            pos = offset + len(data)
    _skip(stream, prod(shape) * itemsize - pos)


def read_region(path, member, regions):
    """regions 将允许的源形状映射到逐轴单位步长切片，None 表示整轴。

    仅读出当前块。即使是 Fortran 序，也只保留一份 C 连续输出和定长缓冲。
    """
    with Archive(path) as archive, archive.open(member + ".npy") as stream:
        shape, fortran, dtype = archive._header(member, stream, mesh_grid.TopologyError)
        if shape not in regions or dtype.kind not in "fiu" or dtype.itemsize > 8:
            raise mesh_grid.TopologyError(
                f"Invalid {member} shape/dtype in {path}: {shape} {dtype}"
            )
        region = tuple(slice(0, n) if s is None else s for s, n in zip(regions[shape], shape))
        if len(region) != len(shape) or any(
            s.step not in (None, 1) or not 0 <= s.start < s.stop <= n for s, n in zip(region, shape)
        ):
            raise mesh_grid.TopologyError(f"Invalid {member} slice: {region}")
        out = np.empty(tuple(s.stop - s.start for s in region), dtype)
        if fortran:
            _copy_region(stream, shape[::-1], region[::-1], out.T)
        else:
            _copy_region(stream, shape, region, out)
        return out


# 多设备全局 flow 与分片 checkpoint 的公共入口。
@contextmanager
def _staging(path):
    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=path.parent, prefix=path.name + ".tmp-") as folder:
        stage = Path(folder) / path.name
        yield stage
        if path.exists():
            raise FileExistsError(path)
        stage.rename(path)


def _clock(meta):
    step, time = meta["step"], meta["time"]
    if (
        type(step) is not int
        or step < 0
        or type(time) not in (int, float)
        or not np.isfinite(float(time))
    ):
        raise ValueError("Invalid archive clock")
    return step, float(time)


def _prepare(s, prepare):
    if not s.valid:
        raise RuntimeError("Cannot save an invalid solver state")
    # 沿用单卡刷新戳。已准备的接受态和同一步的第二种存档无需重发边界。
    if prepare and s.stamp != s.time:
        # 刷新会捐赠输入，保留接受态直到边界求值成功。
        staged = copy(s)
        staged.q = {n: x.copy() for n, x in s.q.items()}
        staged.refresh(s.time)
        jax.block_until_ready((staged.q, staged.p))
        s.q, s.p, s.stamp = staged.q, staged.p, s.time
        s.loaded_properties = None


def _fields(s, names):
    fields = [s.q]
    if s.model is not None:
        fields.append(s.model.group_q)
    for i, group in enumerate(fields):
        for j, n in enumerate(names):
            yield f"q_{i}_{j}", group[n]


# 分片 v1。清单绑定全部分片与唯一的回收面，候选状态只在完整恢复后交付。


def _checkpoint_layout(s):
    prefix = "mooncfd_32" if s.dtype == np.float32 else "mooncfd"
    return {
        "format": prefix + "-distributed-checkpoint-v1",
        "size": len(s.groups),
        "assignment": dict(s.assembly.placement.assignment.rank_of),
        "blocks": list(s.mesh.blocks),
    }


def _identity(s, exact):
    method = settings_api.canonical_method(s.options["time_method"])
    startup = method == "BDF2_DPLUR" and (s.bdf2 is None or s.bdf2.previous_dt == 0)
    if method == settings_api.LUSGS_METHOD:
        if s.steady is None:
            s.steady = s.steady_driver(proxy(s))
        if not s.steady.initialized:
            s.steady.initialize()
    identity = io_flow.checkpoint_identity(
        s, method, startup, exact, device=None, version=io_flow.METHOD_VERSIONS[method]
    )
    identity["mesh_identity"] = s.assembly.identity
    return identity, startup


def _arrays(s, rank, names, startup):
    yield from _fields(s, names)
    if s.steady is not None:
        driver = s.steady
        for i, v in enumerate(driver.persistent.values()):
            yield f"method_{i}", v
        yield "window_state", io_flow.window_state(driver)
    if s.bdf2 is not None and not startup:
        driver = s.bdf2
        for j, n in enumerate(names):
            yield f"h_hydro_{j}", driver.previous[n]
        if s.model is not None:
            for j, n in enumerate(names):
                yield f"h_group_{j}", driver.previous_groups[n]
        yield "method_prev_dt", np.asarray([driver.previous_dt], s.dtype)
    for j, n in enumerate(names):
        yield f"aux_{j}_primitive", s.p[n]
        g = s.mesh.blocks[n].grid
        values = (
            s.loaded_properties[n]
            if s.loaded_properties is not None
            else flow_vars.properties(s.p[n][(slice(None), *g.interior)], s.params[rank].gas)
        )
        for key, v in zip(io_flow.AUXILIARIES, values):
            yield f"aux_{j}_{key}", v
        del values, v


def _checkpoint_json(path, value):
    text = io_flow.canonical(value)
    path.write_text(text + "\n", encoding="utf8")
    if io_flow.canonical(io_flow.read(path)) != text:
        raise ValueError(f"Incomplete archive manifest {path.name}")
    return io_flow.digest(path)


def _side_info(c):
    return {
        "present": True,
        "owner_rank": c.owner_rank,
        "label": c.inflow.region_name,
        "update_every": int(c.inflow.update_every),
    }


def _write_sidecar(c, path):
    payload = c.state_payload()
    c.validate_payload(payload)
    arrays = payload.pop("arrays")
    write_npz(path / "inflow.npz", arrays.items())
    return dict(
        **_side_info(c),
        updates=int(c.inflow.updates),
        last_update_step=int(c.inflow.last_update_step),
        npz_sha256=io_flow.digest(path / "inflow.npz"),
        json_sha256=_checkpoint_json(path / "inflow.json", payload),
    )


def _read_sidecar(s, path, top, scheduled):
    c = s.inflow_controller
    if c is None:
        if "inflow" in top:
            raise ValueError("Unexpected checkpoint recycling inlet")
        return None
    info = top.get("inflow", {})
    expected = _side_info(c)
    if io_flow.canonical({k: info.get(k) for k in expected}) != io_flow.canonical(expected):
        raise ValueError("Checkpoint recycling inlet identity or owner differs")
    for ext in ("npz", "json"):
        if info[ext + "_sha256"] != io_flow.digest(path / ("inflow." + ext)):
            raise ValueError(f"Invalid inflow.{ext} digest")
    data = io_flow.read(path / "inflow.json")
    with Archive(path / "inflow.npz") as z:
        if z.keys() != {"mean_rec", "field"}:
            raise ValueError("Invalid recycling inlet fields")
        # 原协议中均值的累加精度可以高于主场，控制器按求解精度绑定摘要。
        data["arrays"] = {
            "mean_rec": z.get("mean_rec", c.inflow.mean_rec.shape, s.dtype, cast=True),
            "field": z.get("field", c.inflow.field.shape, s.dtype),
        }
    c.validate_payload(data)
    last, count = info["last_update_step"], info["updates"]
    every = info["update_every"]
    if (
        type(last) is not int
        or type(count) is not int
        or last > top["step"]
        or last != data["scalars"]["last_update_step"]
        or count != data["scalars"]["updates"]
        or (
            scheduled
            and last > 0
            and (last != top["step"] // every * every or count > last // every)
        )
    ):
        raise ValueError("Checkpoint recycling update schedule differs")
    return data


def write(s, path, exact):
    path.mkdir()
    identity, startup = _identity(s, exact)
    top = dict(**_checkpoint_layout(s), step=s.step_count, time=s.time, shards={})
    _clock(top)
    for rank, names in enumerate(s.groups):
        folder = path / f"rank{rank}"
        folder.mkdir()
        arrays = folder / "arrays.npz"
        write_npz(arrays, _arrays(s, rank, names, startup))
        digest = io_flow.digest(arrays)
        manifest = {
            "identity": identity,
            "order": io_flow.checkpoint_order(s, names),
            "step": s.step_count,
            "time": s.time,
            "rebuild": None,
            "payload_sha256": digest,
        }
        if startup:
            manifest["bdf2_startup"] = True
        with Archive(arrays) as z:
            _check_fields(s, names, z, identity["method"]["name"], startup, s.steady)
            if z.testzip() is not None:
                raise ValueError(f"Corrupted output shard {rank}")
        top["shards"][str(rank)] = [digest, _checkpoint_json(folder / "manifest.json", manifest)]
    if s.inflow_controller is not None:
        top["inflow"] = _write_sidecar(s.inflow_controller, path)
        _read_sidecar(s, path, top, False)
    _checkpoint_json(path / "manifest.json", top)


def _check_identity(s, identity, startup, steady, step, time):
    physical, domain, source = io_flow.identities(s)
    method = settings_api.canonical_method(identity["method"]["name"])
    target = settings_api.canonical_method(source["time_method"])
    if method != target and {method, target} != {"SSPRK3", "BDF2_DPLUR"}:
        raise ValueError("Incompatible checkpoint method")
    if type(startup) is not bool or (startup and method != "BDF2_DPLUR"):
        raise ValueError("Invalid BDF2 startup marker")
    if (
        identity["schema"] != io_flow.CHECKPOINT
        or identity["method"]["version"] != io_flow.METHOD_VERSIONS[method]
        or identity["history"] != (["previous"] if method == "BDF2_DPLUR" else [])
        or io_flow.canonical(identity["method_resources"])
        != io_flow.canonical(io_flow.method_resources(method, startup, steady))
    ):
        raise ValueError("Checkpoint method or history differs")
    if (
        identity.get("precision", source["precision"]) != source["precision"]
        or identity.get("mesh_identity", s.assembly.identity) != s.assembly.identity
        or io_flow.canonical(identity["groups"]) != io_flow.canonical(physical["groups"])
        or any(
            io_flow.canonical(identity["domain"][k]) != io_flow.canonical(domain[k])
            for k in ("physics", "spacing", "boundary")
        )
    ):
        raise ValueError("Checkpoint mesh, precision, physics or group identity differs")
    marker = identity.get("restart")
    if marker is not None and (
        method != "SSPRK3"
        or not step
        or io_flow.canonical(marker) != io_flow.canonical(io_flow.restart_marker(time))
    ):
        raise ValueError("Invalid checkpoint refresh marker")
    return method, method != target, marker is not None


def _check_fields(s, names, z, method, startup, steady, *, cross=False):
    expected = set()
    for j, n in enumerate(names):
        g = s.mesh.blocks[n].grid
        fields = {
            f"q_0_{j}": g.conservative_shape,
            f"aux_{j}_primitive": g.primitive_shape,
        }
        fields.update({f"aux_{j}_{key}": g.shape for key in io_flow.AUXILIARIES})
        if s.model is not None:
            fields[f"q_1_{j}"] = (len(s.model.variables), *g.shape)
        if method == "BDF2_DPLUR" and not startup:
            fields[f"h_hydro_{j}"] = g.conservative_shape
            if s.model is not None:
                fields[f"h_group_{j}"] = fields[f"q_1_{j}"]
        expected.update(fields)
        for key, shape in fields.items():
            z.check_member(key, shape, s.dtype, discarded=cross and not key.startswith("q_"))
    scalars = {}
    if method == settings_api.LUSGS_METHOD:
        for i, v in enumerate(steady.persistent.values()):
            key = f"method_{i}"
            scalars[key] = z.get(key, v.shape, s.dtype)
        window = scalars["window_state"] = z.get("window_state", (3,), np.float64)
        if (
            window[0] < -1
            or window[0] != int(window[0])
            or window[1] < 0
            or window[2] < 0
            or window[2] != int(window[2])
            or scalars["method_2"][0] <= 0
            or np.any(scalars["method_1"] <= 0)
        ):
            raise ValueError("Invalid steady scales, CFL or window")
    if method == "BDF2_DPLUR" and not startup:
        dt = scalars["method_prev_dt"] = z.get("method_prev_dt", (1,), s.dtype)
        if not dt[0] > 0:
            raise ValueError("Invalid checkpoint previous step size")
    if z.keys() != expected.union(scalars):
        raise ValueError("Unexpected checkpoint members")
    return scalars


def _preflight(s, path, top, steady):
    layout = _checkpoint_layout(s)
    if io_flow.canonical({k: top[k] for k in layout}) != io_flow.canonical(layout) or set(
        top["shards"]
    ) != {str(i) for i in range(len(s.groups))}:
        raise ValueError("Checkpoint format, assignment or blocks differ")
    clock = _clock(top)
    for rank, names in enumerate(s.groups):
        folder = path / f"rank{rank}"
        arrays, meta = folder / "arrays.npz", folder / "manifest.json"
        digest = io_flow.digest(arrays)
        if top["shards"][str(rank)] != [digest, io_flow.digest(meta)]:
            raise ValueError(f"Invalid checkpoint digest for rank{rank}")
        shard = io_flow.read(meta)
        if (
            shard["payload_sha256"] != digest
            or _clock(shard) != clock
            or shard["order"] != io_flow.checkpoint_order(s, names)
        ):
            raise ValueError(f"Checkpoint payload, clock or order differs on rank{rank}")
        ident = shard["identity"]
        startup = shard.get("bdf2_startup", False)
        descriptor = io_flow.canonical([startup, {k: v for k, v in ident.items() if k != "device"}])
        if rank == 0:
            reference = descriptor
            method, cross, exact = _check_identity(s, ident, startup, steady, *clock)
        elif descriptor != reference:
            raise ValueError("Checkpoint shard identities disagree")
        with Archive(arrays) as z:
            values = _check_fields(s, names, z, method, startup, steady, cross=cross)
        if rank == 0:
            shared = values
        elif any(not np.array_equal(v, shared[k]) for k, v in values.items()):
            raise ValueError("Checkpoint shard method state disagrees")
    return cross, exact, shared, clock


def load(s, path, scheduled, setup):
    top = io_flow.read(path / "manifest.json")
    steady = s.steady_driver(proxy(s)) if s.mode == "steady" else None
    cross, exact, values, clock = _preflight(s, path, top, steady)
    sidecar = _read_sidecar(s, path, top, scheduled)
    s.step_count, s.time = clock
    s.steady = steady
    if steady is not None:
        for i, v in enumerate(steady.persistent.values()):
            v[...] = values[f"method_{i}"]
        window, residual, backtracks = values["window_state"]
        steady.window = None if window < 0 else int(window)
        steady.window_residual = float(residual)
        steady.window_backtracks = int(backtracks)
        if not steady.parameters["cfl_adapt"]:
            steady.persistent["cfl"][0] = steady.parameters["cfl"]
        steady.initialized = True
    if "method_prev_dt" in values and not cross:
        s.bdf2 = s.bdf2_driver(proxy(s))
        s.bdf2.previous_dt = float(values["method_prev_dt"][0])
        s.bdf2.previous = {}
        if s.model is not None:
            s.bdf2.previous_groups = {}
    groups = {}
    s.loaded_properties = {}
    for rank, names in enumerate(s.groups):
        with Archive(path / f"rank{rank}" / "arrays.npz") as z:
            for j, n in enumerate(names):
                device = s.assembly.placement.device_for(n)
                g = s.mesh.blocks[n].grid
                s.q[n] = z.get(f"q_0_{j}", g.conservative_shape, s.dtype, device)
                if s.model is not None:
                    shape = (len(s.model.variables), *g.shape)
                    groups[n] = z.get(f"q_1_{j}", shape, s.dtype, device)
                if cross:
                    continue
                if s.bdf2 is not None:
                    s.bdf2.previous[n] = z.get(
                        f"h_hydro_{j}", g.conservative_shape, s.dtype, device
                    )
                    if s.model is not None:
                        s.bdf2.previous_groups[n] = z.get(f"h_group_{j}", shape, s.dtype, device)
                s.p[n] = z.get(f"aux_{j}_primitive", g.primitive_shape, s.dtype, device)
                s.loaded_properties[n] = tuple(
                    z.get(f"aux_{j}_{k}", g.shape, s.dtype, device) for k in io_flow.AUXILIARIES
                )
    if cross:
        if sidecar is not None:
            _attach_sidecar(s, sidecar)
        _fresh(s, groups, setup, restored_inlet=sidecar is not None)
    else:
        if setup is not None:
            s.publish_geometry()
            s._finish(setup)
        if s.model is not None:
            s.model.group_q = groups
        if sidecar is not None:
            _attach_sidecar(s, sidecar)
        s.stamp = s.time if exact else None


def save_flow(s, path, *, provenance=None, prepare=False, compress=False):
    """按原分布式版本的 rank、块顺序写全局 v1 场，方法历史不随场转移。"""
    with _staging(path) as stage:
        _prepare(s, prepare)
        identity, _, source = io_flow.identities(s)
        source["details"] = provenance
        names = tuple(n for blocks in s.groups for n in blocks)
        members = {
            f"q_{i}_{j}": [g, n]
            for i, g in enumerate(io_flow.group_names(s))
            for j, n in enumerate(names)
        }
        meta = io_flow.flow_metadata(identity, members, source, s.time, s.step_count)
        _clock(meta)

        def arrays():
            yield from _fields(s, names)
            yield "__metadata__", np.asarray(io_flow.canonical(meta))

        write_npz(stage, arrays(), compress=compress)
        with Archive(stage) as archive:
            if archive.keys() != {*members, "__metadata__"} or archive.testzip() is not None:
                raise ValueError("Incomplete flow archive")
    return Path(path)


def _checkpoint_candidate(s, setup):
    # 冷启动时 solver 还未交付。热装时，所有可能被重新绑定或捐赠的量独立于现态。
    if setup is not None:
        return s
    stage = copy(s)
    stage.q, stage.p = {}, {}
    stage.bdf2 = stage.steady = stage.stamp = stage.loaded_properties = None
    stage.marks, stage.mass, stage.faces, stage.alpha = {}, {}, [], None
    if s.model is not None:
        m = stage.model = stage.turbulence_mb = copy(s.model)
        m.models = {n: copy(v) for n, v in s.model.models.items()}
        m.sample = next(iter(m.models.values()))
        m.owner = proxy(stage)
        m.group_q = {}
        m.clear_work()
    if s.inflow_controller is not None or s.synthetic_inlet is not None:
        stage.bc = {n: copy(b) for n, b in s.bc.items()}
        for b in stage.bc.values():
            b.fields = dict(b.fields)
    if s.synthetic_inlet is not None:
        inlet = stage.synthetic_inlet = copy(s.synthetic_inlet)
        inlet.solver = proxy(stage)
        inlet.regions = [copy(r) for r in inlet.regions]
        plans = {id(old): new for old, new in zip(s.synthetic_inlet.regions, inlet.regions)}
        inlet.batches = {
            dev: (params, rows, [plans[id(p)] for p in local])
            for dev, (params, rows, local) in inlet.batches.items()
        }
    return stage


def _attach_sidecar(stage, payload):
    controller = stage.inflow_controller = copy(stage.inflow_controller)
    core = controller.inflow = copy(controller.inflow)
    core.field = np.empty_like(core.field)
    core.rng = deepcopy(core.rng)
    controller._owner = core.solver = proxy(stage)
    controller.restore_state(payload)


def _commit(s, stage):
    groups = None if stage.model is None else stage.model.group_q
    checks = [
        boundary_ops.check(stage.q[n], stage.p[n], stage.params[i].gas)
        for i, names in enumerate(stage.groups)
        for n in names
    ]
    if groups is not None:
        checks.extend(turbulence_ops.valid(v) for v in groups.values())
    if not all(jax.device_get(checks)):
        raise exchanges.InvalidStateError("Nonphysical archived state")
    jax.block_until_ready((stage.loaded_properties, tuple(b.plan for b in stage.bc.values())))
    if stage.model is not None:
        stage.model.owner = proxy(s)
    if stage.inflow_controller is not None and stage.inflow_controller is not s.inflow_controller:
        c = stage.inflow_controller
        c._owner = c.inflow.solver = proxy(s)
    if stage.synthetic_inlet is not None:
        stage.synthetic_inlet.solver = proxy(s)
    if stage.steady is not None:
        stage.steady.solver = proxy(s)
    if stage.bdf2 is not None:
        stage.bdf2.solver = proxy(s)
    stage.valid = True
    if s is not stage:
        s.__dict__ = vars(stage)
    return s


def _fresh(stage, groups, setup, *, restored_inlet=False):
    if stage.mode == "transient" and stage.time > stage.configuration.end_time:
        raise ValueError("Flow time exceeds end_time")
    if stage.synthetic_inlet is not None:
        stage.synthetic_inlet.update(stage.time)
    stage.refresh(stage.time, first=setup is not None)
    if setup is not None:
        stage._finish(setup, restored_inlet=restored_inlet)
    if stage.model is not None:
        stage.model.initialize(groups)
    # refresh 的最后一次物理属主发布已使共享 q 一致。
    stage.steady = stage.bdf2 = stage.stamp = stage.loaded_properties = None


def load_flow(s, path, *, time=None, step=None, startup=None, _setup=None):
    """由目标网格及边界重备。全局场支持变更块映射及精度。"""
    stage = _checkpoint_candidate(s, _setup)
    placement = s.assembly.placement
    groups = {}
    with Archive(path) as z:
        meta = json.loads(z.metadata(), object_pairs_hook=io_flow.unique)
        if meta.get("schema") != io_flow.FLOW or meta.get("history") != "fresh_on_load":
            raise ValueError("Invalid portable flow schema or history")
        clock = _clock(meta)
        if step is not None or time is not None:
            clock = _clock(
                {
                    "step": clock[0] if step is None else step,
                    "time": clock[1] if time is None else time,
                }
            )
        stage.step_count, stage.time = clock
        members = meta["members"]
        expected = {(g, n) for g in io_flow.group_names(s) for n in s.mesh.blocks}
        if (
            z.keys() != {*members, "__metadata__"}
            or len(members) != len(expected)
            or {tuple(v) for v in members.values()} != expected
        ):
            raise ValueError("Flow group or block layout differs")
        keys = {tuple(v): k for k, v in members.items()}
        for n, b in s.mesh.blocks.items():
            device = placement.device_for(n)
            q = z.get(keys["hydro", n], b.grid.conservative_shape, s.dtype, device, cast=True)
            if startup is not None and startup.startup and not stage.step_count:
                noise = placement.upload(n, startup.startup_field(n, b.grid.shape))
                q = inlets.perturb_conservative(
                    q, noise, s.params[placement.assignment.rank_of[n]].gas
                ).block_until_ready()
                del noise
            stage.q[n] = q
            if s.model is not None:
                shape = (len(s.model.variables), *b.grid.shape)
                groups[n] = z.get(keys[s.model.name, n], shape, s.dtype, device, cast=True)
    _fresh(stage, groups, _setup)
    return _commit(s, stage)


def save_checkpoint(s, directory, *, exact=False, prepare=True):
    with _staging(directory) as stage:
        _prepare(s, prepare)
        write(s, stage, exact)
    return Path(directory)


def restore_checkpoint(s, directory, *, scheduled=False, _setup=None):
    stage = _checkpoint_candidate(s, _setup)
    load(stage, Path(directory), scheduled, _setup)
    return _commit(s, stage)


def restore(s, path, *, scheduled=False, _setup=None):
    if Path(path).is_dir():
        return restore_checkpoint(s, path, scheduled=scheduled, _setup=_setup)
    return load_flow(s, path, startup=s.inflow_controller, _setup=_setup)
