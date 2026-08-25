"""Peak-RAM ("arena") estimation for converted artifacts.

Method: tensor-liveness analysis over the TFLite main subgraph. A tensor is
"live" from the op that produces it until its last consumer; the peak sum of
concurrently live *activation* (non-constant) tensor bytes, times a 1.2
safety factor, is the estimated arena. Constants live in flash, not RAM.

Reuses the dependency-free flatbuffer reader from ``inspector`` — no
TensorFlow required.
"""

from __future__ import annotations

from pathlib import Path

from shrinkray.core.errors import ModelError
from shrinkray.core.inspector import _prod, _tflite_root

SAFETY_FACTOR = 1.2

# TFLite TensorType enum -> bytes per element.
_TENSOR_TYPE_BYTES = {
    0: 4,   # FLOAT32
    1: 2,   # FLOAT16
    2: 4,   # INT32
    3: 1,   # UINT8
    4: 8,   # INT64
    5: 1,   # STRING (rough)
    6: 1,   # BOOL
    7: 2,   # INT16
    8: 8,   # COMPLEX64
    9: 1,   # INT8
    10: 8,  # FLOAT64
    11: 16, # COMPLEX128
    12: 8,  # UINT64
    13: 4,  # RESOURCE
    14: 4,  # VARIANT
    15: 4,  # UINT32
    16: 2,  # UINT16
    18: 1,  # INT4 (round up)
}
_DEFAULT_TYPE_BYTES = 4


def estimate_peak_ram(tflite_path: Path) -> int:
    """Estimate peak activation RAM for a TFLite model, in bytes.

    Args:
        tflite_path: A .tflite file (typically one ShrinkRay just wrote).

    Returns:
        ``int(largest sum of concurrently live activation tensor bytes *
        1.2)``.

    Raises:
        ModelError: If the file is not a parseable TFLite model.
    """
    path = Path(tflite_path)
    data = path.read_bytes()
    root = _tflite_root(data)
    subgraphs = root.get_table_vector(2)  # Model.subgraphs
    buffers = root.get_table_vector(4)  # Model.buffers
    buffer_data_len = [b.get_ubyte_vector_len(0) for b in buffers]
    if not subgraphs:
        raise ModelError(
            f"{path.name} contains no subgraphs — cannot estimate RAM.",
            suggestion="Re-export the model with a concrete signature.",
        )
    subgraph = subgraphs[0]  # main subgraph; signature subgraphs duplicate it

    tensors = subgraph.get_table_vector(0)  # SubGraph.tensors
    operators = subgraph.get_table_vector(3)  # SubGraph.operators
    sub_inputs = set(subgraph.get_int_vector(1))
    sub_outputs = set(subgraph.get_int_vector(2))

    tensor_bytes: list[int] = []
    is_constant: list[bool] = []
    for t in tensors:
        elems = max(1, _prod(t.get_int_vector(0)))  # Tensor.shape
        width = _TENSOR_TYPE_BYTES.get(t.get_int(1, fmt="<b", default=0), _DEFAULT_TYPE_BYTES)
        tensor_bytes.append(elems * width)
        buf = t.get_int(2, fmt="<I", default=0)  # Tensor.buffer
        is_constant.append(buf != 0 and buf < len(buffer_data_len) and buffer_data_len[buf] > 0)

    n_ops = len(operators)
    # born[i]: op index producing tensor i (-1 = alive from the start).
    # last_use[i]: last op index consuming tensor i (n_ops = survives to output).
    born = [-1 if i in sub_inputs else None for i in range(len(tensors))]
    last_use = [-1] * len(tensors)
    for op_index, op in enumerate(operators):
        for out_t in op.get_int_vector(2):  # Operator.outputs
            if 0 <= out_t < len(tensors):
                born[out_t] = op_index
        for in_t in op.get_int_vector(1):  # Operator.inputs
            if 0 <= in_t < len(tensors):
                last_use[in_t] = max(last_use[in_t], op_index)
    for out_t in sub_outputs:
        if 0 <= out_t < len(tensors):
            last_use[out_t] = n_ops

    peak = 0
    for op_index in range(n_ops + 1):
        live = 0
        for i in range(len(tensors)):
            if is_constant[i] or born[i] is None:
                continue
            # Never-consumed tensors die right after the op that made them.
            death = last_use[i] if last_use[i] >= 0 else max(born[i], 0)
            if born[i] <= op_index <= death:
                live += tensor_bytes[i]
        peak = max(peak, live)

    return int(peak * SAFETY_FACTOR)
