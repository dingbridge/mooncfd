"""精度、运行时配置与 JAX 设备路径选择。"""

import os
import sys
from contextvars import ContextVar
from pathlib import Path


# 默认由 JAX 直接传包。host_relay 仅在当前运行上下文设置主机中转函数。
packet_transfer = ContextVar('packet_transfer', default=None)


# 命令行显式选择优先于 JAX_ENABLE_X64。
def precision_name(selected=None):
    if selected is not None:
        return selected
    # 进程首次导入时默认双精度。显式配置的解释交给 JAX。
    os.environ.setdefault('JAX_ENABLE_X64', '1')
    import jax

    return 'fp64' if jax.config.x64_enabled else 'fp32'


# 在任何设备访问和数组创建前调用一次。
def default_cache():
    if sys.platform == 'win32':
        root = Path(os.environ['LOCALAPPDATA'])
    elif sys.platform == 'darwin':
        root = Path.home() / 'Library/Caches'
    else:
        root = Path(os.environ.get('XDG_CACHE_HOME') or Path.home() / '.cache')
    return root / 'mooncfd/compile-cache'


def _retain_async_pool(device):
    # 默认分配器在大网格接近显存上限时可能申请不到连续整块。
    # 异步池同步时归还空闲页、下一步再申请，实测每步慢 14%–70%。
    # 仅 Linux CUDA 设备走这里，CPU 假卡和 Windows CPU 版不加载驱动。
    # 只取默认池句柄，将释放阈值写成 UINT64_MAX，不读显存、池属性或主机信息。
    import ctypes as ct

    driver = ct.CDLL('libcuda.so.1')
    pool, threshold = ct.c_void_p(), ct.c_uint64(-1)
    release_threshold = 4  # CU_MEMPOOL_ATTR_RELEASE_THRESHOLD
    status = driver.cuDeviceGetDefaultMemPool(ct.byref(pool), device.local_hardware_id)
    if not status:
        status = driver.cuMemPoolSetAttribute(pool, release_threshold, ct.byref(threshold))
    if status:
        raise RuntimeError(f'CUDA async pool setup failed: {status}')


def configure(config, precision=None, *, device_index=0, backend=None, device_indices=None):
    if not isinstance(device_index, int) or device_index < 0:
        raise ValueError('device must be a non-negative integer')
    os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE', 'false')
    if 'XLA_PYTHON_CLIENT_MEM_FRACTION' not in os.environ:
        os.environ.setdefault('XLA_CLIENT_MEM_FRACTION', '0.95')
    allocator = os.environ.setdefault('XLA_PYTHON_CLIENT_ALLOCATOR', 'cuda_async')
    precision = precision_name(precision)
    if sys.platform == 'linux':
        flags = os.environ.get('XLA_FLAGS', '')
        # 设备循环及其条件节点整体录入 CUDA Graph，避免每次判决回读到主机。
        if '--xla_gpu_enable_command_buffer=' not in flags:
            os.environ['XLA_FLAGS'] = (
                flags + ' --xla_gpu_enable_command_buffer=+WHILE,+CONDITIONAL'
            ).strip()
    import jax
    import jaxlib

    options = config.get('numerics', {})
    path = (
        Path(
            jax.config.jax_compilation_cache_dir
            or options.get('compile_cache_dir')
            or default_cache()
        )
        .expanduser()
        .resolve()
    )
    enabled = jax.config.jax_enable_compilation_cache and options.get('compile_cache', True)
    jax.config.update('jax_enable_x64', precision == 'fp64')
    jax.config.update('jax_enable_compilation_cache', enabled)
    limit = int(options.get('compile_cache_max_size', jax.config.jax_compilation_cache_max_size))
    if enabled:
        jax.config.update('jax_compilation_cache_max_size', limit)
        jax.config.update('jax_compilation_cache_dir', str(path))
        jax.config.update('jax_persistent_cache_min_compile_time_secs', 0.0)
        jax.config.update('jax_persistent_cache_min_entry_size_bytes', -1)
    devices = jax.devices() if backend is None else jax.local_devices(backend=backend)
    indices = (device_index,) if device_indices is None else device_indices
    device = devices[indices[0]]
    if sys.platform == 'linux' and device.platform == 'gpu' and allocator == 'cuda_async':
        for i in indices:
            _retain_async_pool(devices[i])
    if device_index or jax.config.jax_default_device is not None:
        jax.config.update('jax_default_device', device)
    return {
        'precision': 'fp64' if jax.config.x64_enabled else 'fp32',
        'cache_enabled': enabled,
        'cache_max_size': limit,
        'cache_dir': str(path),
        'device': device.device_kind,
        'backend': device.platform,
        'jax': jax.__version__,
        'jaxlib': jaxlib.__version__,
    }


def use_mosaic():
    """所有本地可见 GPU 的计算能力均达到 8.6 时启用 Mosaic。"""
    import jax

    return jax.default_backend() == 'gpu' and all(
        float(getattr(device, 'compute_capability', 0) or 0) >= 8.6 for device in jax.local_devices()
    )


# 索引用张量的真实维度。静态 shape 仍用于确定输出布局。
def extent(array, axis):
    from jax._src.export.shape_poly import dimension_size_p

    # XLA 在编译静态形状时能折叠维度和跨度，运行时无需上载额外的索引表。
    return dimension_size_p.bind(array, dimension=axis % array.ndim)
