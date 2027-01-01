"""Pallas Mosaic GPU 的逐点寻址，只在 GPU 路径导入。

每个线程组处理 128 个点。通用切片不能直接按向量索引，在 inline_mgpu
中把一维行的逐点访问降为 MLIR 向量读写。末组的读索引由调用方限幅，
写入前再判断原索引，保证每个输出位置只由一个线程写入。
"""

import jax.numpy as jnp
import numpy as np
from jax.experimental.mosaic import gpu
from jax.pallas import mosaic_gpu as mg
from jaxlib.mlir import ir
from jaxlib.mlir.dialects import arith, scf, vector

WIDTH = 128
LAYOUT = mg.Layout.WG_STRIDED((WIDTH,), vec_size=1)
PARAMS = mg.CompilerParams(lowering_semantics=mg.LoweringSemantics.Lane)


def lanes():
    return mg.layout_cast(jnp.arange(WIDTH, dtype=jnp.int32), LAYOUT)


def _index(x):
    return arith.index_cast(ir.IndexType.get(), vector.extract(x.registers.item(), [], [0]))


def read(ref, index):
    @mg.inline_mgpu(
        arg_types=(mg.RefType(write=False), LAYOUT),
        return_type=mg.ShapeDtypeStruct((WIDTH,), ref.dtype, layout=LAYOUT),
    )
    def gather(_, array, offset):
        element = ir.MemRefType(array.type).element_type
        lane = vector.load(ir.VectorType.get((1,), element), array, [_index(offset)])
        return gpu.FragmentedArray(
            _registers=np.array([lane], dtype=object),
            _layout=offset.layout,
            _is_signed=True if isinstance(element, ir.IntegerType) else None,
        )

    return gather(ref, index)


@mg.inline_mgpu(arg_types=(mg.RefType(read=False), LAYOUT, LAYOUT, LAYOUT))
def write(_, array, index, value, valid):
    active = scf.IfOp(vector.extract(valid.registers.item(), [], [0]))
    with ir.InsertionPoint(active.then_block):
        vector.store(value.registers.item(), array, [_index(index)])
        scf.YieldOp([])
