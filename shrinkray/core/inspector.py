"""Model inspection: parse a model file into a :class:`ModelInfo`.

Supported formats: .keras, .h5, .tflite, .onnx, .pkl (scikit-learn).

Design note: TensorFlow is imported lazily inside the Keras/H5 path only.
TFLite files are parsed with a small dependency-free flatbuffers reader, so
``shrinkray inspect model.tflite`` works even on machines without TensorFlow.
"""

from __future__ import annotations

import contextlib
import os
import pickle
import struct
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from shrinkray.core.errors import MissingDependencyError, ModelError

_SUPPORTED_SUFFIXES = {".keras", ".h5", ".tflite", ".onnx", ".pkl"}


@dataclass
class ModelInfo:
    """Summary of an inspected model file.

    Args:
        path: Model file path (as a string, for JSON friendliness).
        format: Format label, e.g. ``keras``, ``tflite``, ``onnx``, ``sklearn-pickle``.
        size_bytes: Raw file size on disk.
        parameter_count: Total learned parameters, or None if not determinable.
        op_histogram: Operator/layer type -> count.
        estimated_flops: Rough per-inference FLOP estimate, or None if unknown.
        notes: Caveats worth surfacing to the user.
    """

    path: str
    format: str
    size_bytes: int
    parameter_count: int | None
    op_histogram: dict[str, int] = field(default_factory=dict)
    estimated_flops: int | None = None
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dict of this model summary."""
        return asdict(self)


def inspect_model(model_path: Path) -> ModelInfo:
    """Inspect a model file and return a :class:`ModelInfo`.

    Args:
        model_path: Path to a .keras/.h5/.tflite/.onnx/.pkl model.

    Raises:
        ModelError: If the file is missing, unsupported, or unreadable.
        MissingDependencyError: If a format needs a package that is absent.
    """
    path = Path(model_path)
    if not path.is_file():
        raise ModelError(
            f"Model file not found: {path}",
            suggestion="Check the path — tab-complete it rather than typing from memory.",
        )
    suffix = path.suffix.lower()
    if suffix not in _SUPPORTED_SUFFIXES:
        raise ModelError(
            f"Unsupported model format '{suffix or '(none)'}'.",
            suggestion="Supported: .keras, .h5, .tflite, .onnx, .pkl (scikit-learn).",
        )
    size = path.stat().st_size
    if suffix in (".keras", ".h5"):
        return _inspect_keras(path, size)
    if suffix == ".tflite":
        return _inspect_tflite(path, size)
    if suffix == ".onnx":
        return _inspect_onnx(path, size)
    return _inspect_pickle(path, size)


# ---------------------------------------------------------------------------
# Keras / H5 (TensorFlow, lazy import)
# ---------------------------------------------------------------------------


@contextlib.contextmanager
def _muted_c_streams():
    """Redirect OS-level stdout/stderr to devnull temporarily.

    TensorFlow's C++ layer (absl/oneDNN) writes import- and conversion-time
    noise straight to fds 1/2, bypassing Python logging — this is the only
    reliable way to silence it. Python-level exceptions still propagate.
    """
    sys.stdout.flush()
    sys.stderr.flush()
    try:
        saved_out, saved_err = os.dup(1), os.dup(2)
    except OSError:
        yield  # no real console fds (e.g. pythonw.exe) — nothing to mute
        return
    devnull = os.open(os.devnull, os.O_WRONLY)
    try:
        os.dup2(devnull, 1)
        os.dup2(devnull, 2)
        yield
    finally:
        os.dup2(saved_out, 1)
        os.dup2(saved_err, 2)
        os.close(saved_out)
        os.close(saved_err)
        os.close(devnull)


def _load_tf(purpose: str = "Working with .keras/.h5 models"):
    """Import TensorFlow lazily and quietly, with a friendly error if absent.

    Args:
        purpose: Plain-English operation name used in the error message.
    """
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    try:
        import absl.logging  # noqa: PLC0415

        absl.logging.set_verbosity(absl.logging.ERROR)
        absl.logging.set_stderrthreshold(absl.logging.ERROR)
    except ImportError:
        pass
    try:
        with _muted_c_streams():
            import tensorflow as tf  # noqa: PLC0415
    except ImportError as exc:
        raise MissingDependencyError(
            f"{purpose} needs TensorFlow, which is not installed.",
            suggestion="pip install tensorflow (CPU build is fine).",
        ) from exc
    tf.get_logger().setLevel("ERROR")
    return tf


def _inspect_keras(path: Path, size: int) -> ModelInfo:
    """Inspect a .keras or .h5 model via lazy TensorFlow/Keras.

    Args:
        path: Model file path.
        size: File size in bytes (already measured by the caller).
    """
    tf = _load_tf()
    try:
        model = tf.keras.models.load_model(path)
    except Exception as exc:  # Keras raises several error types; normalize them all.
        raise ModelError(
            f"Keras could not load {path.name}: {exc}",
            suggestion="Make sure it is a complete .keras/.h5 saved model, not raw weights.",
        ) from exc

    histogram: dict[str, int] = {}
    flops = 0
    flops_known = True
    for layer in model.layers:
        kind = type(layer).__name__
        histogram[kind] = histogram.get(kind, 0) + 1
        layer_flops = _keras_layer_flops(layer)
        if layer_flops is None:
            flops_known = False
        else:
            flops += layer_flops
    notes: list[str] = []
    if not flops_known:
        notes.append("FLOPs are a lower bound: some layers have no cost model yet.")
    return ModelInfo(
        path=str(path),
        format="keras" if path.suffix.lower() == ".keras" else "h5",
        size_bytes=size,
        parameter_count=int(model.count_params()),
        op_histogram=histogram,
        estimated_flops=flops,
        notes=notes,
    )


def _keras_layer_flops(layer: Any) -> int | None:
    """Estimate multiply+accumulate FLOPs for one Keras layer.

    Covers Dense exactly; Conv layers approximately when shapes are known.
    Returns None when the layer type has no cost model.
    """
    tf = _load_tf()
    if isinstance(layer, tf.keras.layers.Dense):
        in_dim, units = layer.kernel.shape  # (in_features, units)
        return 2 * int(in_dim) * int(units)
    if isinstance(layer, (tf.keras.layers.Conv1D, tf.keras.layers.Conv2D)):
        kernel_hw = int(tf.math.reduce_prod(layer.kernel.shape[:-2]))
        in_ch, out_ch = int(layer.kernel.shape[-2]), int(layer.kernel.shape[-1])
        out_shape = getattr(layer, "output_shape", None) or tuple(layer.output.shape)
        positions = 1
        for dim in out_shape[1:-1]:
            if dim is None:
                return None
            positions *= int(dim)
        return 2 * kernel_hw * in_ch * out_ch * positions
    # Elementwise / pooling / reshaping layers are cheap relative to matmuls.
    cheap = (
        tf.keras.layers.Activation,
        tf.keras.layers.ReLU,
        tf.keras.layers.Softmax,
        tf.keras.layers.Flatten,
        tf.keras.layers.Reshape,
        tf.keras.layers.Dropout,
        tf.keras.layers.InputLayer,
        tf.keras.layers.MaxPooling2D,
        tf.keras.layers.GlobalAveragePooling2D,
        tf.keras.layers.BatchNormalization,
    )
    if isinstance(layer, cheap):
        return 0
    return None


# ---------------------------------------------------------------------------
# TFLite (dependency-free flatbuffers reader — no TensorFlow required)
# ---------------------------------------------------------------------------

# Common TFLite builtin operator codes (schema: BuiltinOperator).
_TFLITE_OPS = {
    0: "ADD", 1: "AVERAGE_POOL_2D", 2: "CONCATENATION", 3: "CONV_2D",
    4: "DEPTHWISE_CONV_2D", 5: "DEPTH_TO_SPACE", 6: "DEQUANTIZE", 7: "EMBEDDING_LOOKUP",
    8: "FLOOR", 9: "FULLY_CONNECTED", 10: "HASHTABLE_LOOKUP", 11: "L2_NORMALIZATION",
    12: "L2_POOL_2D", 13: "LOCAL_RESPONSE_NORMALIZATION", 14: "LOGISTIC",
    15: "LSH_PROJECTION", 16: "LSTM", 17: "MAX_POOL_2D", 18: "MUL", 19: "RELU",
    20: "RELU_N1_TO_1", 21: "RELU6", 22: "RESHAPE", 23: "RESIZE_BILINEAR",
    24: "RNN", 25: "SOFTMAX", 26: "SPACE_TO_DEPTH", 27: "SVDF",
    28: "TANH", 29: "CONCAT_EMBEDDINGS", 30: "SKIP_GRAM", 31: "CALL",
    32: "CUSTOM", 33: "EMBEDDING_LOOKUP_SPARSE", 34: "PAD", 35: "UNIDIRECTIONAL_SEQUENCE_RNN",
    36: "GATHER", 37: "BATCH_TO_SPACE_ND", 38: "SPACE_TO_BATCH_ND", 39: "TRANSPOSE",
    40: "MEAN", 41: "SUB", 42: "DIV", 43: "SQUEEZE", 44: "UNIDIRECTIONAL_SEQUENCE_LSTM",
    45: "STRIDED_SLICE", 46: "BIDIRECTIONAL_SEQUENCE_RNN", 47: "EXP", 48: "TOPK_V2",
    49: "SPLIT", 50: "LOG_SOFTMAX", 51: "DELEGATE", 52: "BIDIRECTIONAL_SEQUENCE_LSTM",
    53: "CAST", 54: "PRELU", 55: "MAXIMUM", 56: "ARG_MAX", 57: "MINIMUM",
    58: "LESS", 59: "NEG", 60: "PADV2", 61: "GREATER", 62: "GREATER_EQUAL",
    63: "LESS_EQUAL", 64: "SELECT", 65: "SLICE", 66: "SIN", 67: "TRANSPOSE_CONV",
    68: "SPARSE_TO_DENSE", 69: "TILE", 70: "EXPAND_DIMS", 71: "EQUAL",
    72: "NOT_EQUAL", 73: "LOG", 74: "SUM", 75: "SQRT", 76: "RSQRT",
    77: "SHAPE", 78: "POW", 79: "ARG_MIN", 80: "FAKE_QUANT", 81: "REDUCE_PROD",
    82: "REDUCE_MAX", 83: "PACK", 84: "LOGICAL_OR", 85: "ONE_HOT", 86: "LOGICAL_AND",
    87: "LOGICAL_NOT", 88: "UNPACK", 89: "REDUCE_MIN", 90: "FLOOR_DIV",
    91: "REDUCE_ANY", 92: "SQUARE", 93: "ZEROS_LIKE", 94: "FILL", 95: "FLOOR_MOD",
    96: "RANGE", 97: "RESIZE_NEAREST_NEIGHBOR", 98: "LEAKY_RELU", 99: "SQUARED_DIFFERENCE",
    100: "MIRROR_PAD", 101: "ABS", 102: "SPLIT_V", 103: "UNIQUE", 104: "CEIL",
    105: "REVERSE_V2", 106: "ADD_N", 107: "GATHER_ND", 108: "COS", 109: "WHERE",
    110: "RANK", 111: "ELU", 112: "REVERSE_SEQUENCE", 113: "MATRIX_DIAG",
    114: "QUANTIZE", 115: "MATRIX_SET_DIAG", 116: "ROUND", 117: "HARD_SWISH",
    118: "IF", 119: "WHILE", 120: "NON_MAX_SUPPRESSION_V4", 121: "NON_MAX_SUPPRESSION_V5",
    122: "SCATTER_ND", 123: "SELECT_V2", 124: "DENSIFY", 125: "SEGMENT_SUM",
    126: "BATCH_MATMUL", 127: "PLACEHOLDER_FOR_GREATER_OP_CODES", 128: "CUMSUM",
    129: "CALL_ONCE", 130: "BROADCAST_TO", 131: "RFFT2D", 132: "CONV_3D",
    133: "IMAG", 134: "REAL", 135: "COMPLEX_ABS", 136: "HASHTABLE", 137: "HASHTABLE_FIND",
    138: "HASHTABLE_IMPORT", 139: "HASHTABLE_SIZE", 140: "REDUCE_ALL", 141: "CONV_3D_TRANSPOSE",
    142: "VAR_HANDLE", 143: "READ_VARIABLE", 144: "ASSIGN_VARIABLE", 145: "BROADCAST_ARGS",
    146: "RANDOM_STANDARD_NORMAL", 147: "BUCKETIZE", 148: "RANDOM_UNIFORM", 149: "MULTINOMIAL",
    150: "GELU", 151: "DYNAMIC_UPDATE_SLICE", 152: "RELU_0_TO_1", 153: "UNSORTED_SEGMENT_PROD",
    154: "UNSORTED_SEGMENT_MAX", 155: "UNSORTED_SEGMENT_SUM", 156: "ATAN2", 157: "SIGN",
    158: "BITCAST", 159: "BITWISE_XOR", 160: "RIGHT_SHIFT",
}


class _FlatTable:
    """Minimal random-access reader for one flatbuffers table.

    Only what the TFLite schema needs: scalar ints/enums, strings, and
    vectors of scalars or sub-tables. Not a general flatbuffers library.
    """

    def __init__(self, data: bytes, pos: int) -> None:
        self._data = data
        self._pos = pos
        vtable_start = pos - struct.unpack_from("<i", data, pos)[0]
        vtable_len, self._table_len = struct.unpack_from("<HH", data, vtable_start)
        self._fields = struct.unpack_from(f"<{(vtable_len - 4) // 2}H", data, vtable_start + 4)

    def _field_pos(self, index: int) -> int | None:
        if index >= len(self._fields) or self._fields[index] == 0:
            return None
        return self._pos + self._fields[index]

    def get_int(self, index: int, fmt: str = "<i", default: int = 0) -> int:
        """Read an integer/enum scalar field, or ``default`` if absent."""
        pos = self._field_pos(index)
        return default if pos is None else struct.unpack_from(fmt, self._data, pos)[0]

    def get_string(self, index: int) -> str | None:
        """Read a string field, or None if absent."""
        pos = self._field_pos(index)
        if pos is None:
            return None
        start = pos + struct.unpack_from("<I", self._data, pos)[0]
        length = struct.unpack_from("<I", self._data, start)[0]
        return self._data[start + 4 : start + 4 + length].decode("utf-8", errors="replace")

    def _vector_start(self, index: int) -> tuple[int, int] | None:
        pos = self._field_pos(index)
        if pos is None:
            return None
        start = pos + struct.unpack_from("<I", self._data, pos)[0]
        return start + 4, struct.unpack_from("<I", self._data, start)[0]

    def get_int_vector(self, index: int) -> list[int]:
        """Read a vector of int32 (shapes, tensor indices), or []."""
        vec = self._vector_start(index)
        if vec is None:
            return []
        start, length = vec
        return list(struct.unpack_from(f"<{length}i", self._data, start))

    def get_table_vector(self, index: int) -> list[_FlatTable]:
        """Read a vector of sub-tables, or []."""
        vec = self._vector_start(index)
        if vec is None:
            return []
        start, length = vec
        tables = []
        for i in range(length):
            elem_pos = start + 4 * i
            target = elem_pos + struct.unpack_from("<I", self._data, elem_pos)[0]
            tables.append(_FlatTable(self._data, target))
        return tables

    def get_ubyte_vector_len(self, index: int) -> int:
        """Return the length of a byte vector field (0 if absent)."""
        vec = self._vector_start(index)
        return 0 if vec is None else vec[1]


def _tflite_root(data: bytes) -> _FlatTable:
    """Return the root Model table of a TFLite buffer.

    Raises:
        ModelError: If the buffer does not look like a TFLite flatbuffer.
    """
    if len(data) < 12 or data[4:8] != b"TFL3":
        raise ModelError(
            "This file is not a valid TFLite flatbuffer (missing TFL3 identifier).",
            suggestion="Re-export with tf.lite.TFLiteConverter and try again.",
        )
    root = struct.unpack_from("<I", data, 0)[0]
    return _FlatTable(data, root)


def _inspect_tflite(path: Path, size: int) -> ModelInfo:
    """Inspect a .tflite file without TensorFlow.

    Reads operator codes (op histogram), constant tensor sizes (parameter
    count), and tensor shapes (rough FLOP estimate) straight from the
    flatbuffer.

    Args:
        path: Model file path.
        size: File size in bytes (already measured by the caller).
    """
    data = path.read_bytes()
    try:
        root = _tflite_root(data)
        op_codes = root.get_table_vector(1)  # Model.operator_codes
        subgraphs = root.get_table_vector(2)  # Model.subgraphs
        buffers = root.get_table_vector(4)  # Model.buffers
        buffer_data_len = [b.get_ubyte_vector_len(0) for b in buffers]
    except ModelError:
        raise
    except Exception as exc:
        raise ModelError(
            f"Could not parse {path.name} as TFLite: {exc}",
            suggestion="The file may be truncated — re-export it and try again.",
        ) from exc

    op_names: list[str] = []
    for code in op_codes:
        # builtin_code (field 3) replaced deprecated_builtin_code (field 0).
        builtin = code.get_int(3, default=0) or code.get_int(0, fmt="<b", default=0)
        op_names.append(_TFLITE_OPS.get(builtin, f"OP_{builtin}"))

    histogram: dict[str, int] = {}
    parameter_count = 0
    counted_buffers: set[int] = set()
    flops = 0
    flops_known = True
    for subgraph in subgraphs:
        tensors = subgraph.get_table_vector(0)  # SubGraph.tensors
        tensor_elems = [
            max(1, _prod(t.get_int_vector(0)))  # Tensor.shape
            for t in tensors
        ]
        for tensor in tensors:
            buf = tensor.get_int(2, fmt="<I", default=0)  # Tensor.buffer
            # Constant tensors hold real bytes; empty buffers are runtime slots.
            # Dedupe by buffer index: signature subgraphs can re-reference the
            # same constant buffer.
            if buf != 0 and buf < len(buffer_data_len) and buffer_data_len[buf] > 0 and buf not in counted_buffers:
                counted_buffers.add(buf)
                parameter_count += max(1, _prod(tensor.get_int_vector(0)))
        for op in subgraph.get_table_vector(3):  # SubGraph.operators
            opcode_index = op.get_int(0, fmt="<I", default=0)
            name = op_names[opcode_index] if opcode_index < len(op_names) else "UNKNOWN"
            histogram[name] = histogram.get(name, 0) + 1
            outputs = op.get_int_vector(2)
            op_flops = _tflite_op_flops(name, outputs, tensor_elems)
            if op_flops is None:
                flops_known = False
            else:
                flops += op_flops

    notes = [
        "FLOPs are a rough per-inference estimate (2 * MACs for matmul/conv ops)."
    ]
    if not flops_known:
        notes.append("FLOPs are a lower bound: some ops have no cost model yet.")
    return ModelInfo(
        path=str(path),
        format="tflite",
        size_bytes=size,
        parameter_count=parameter_count,
        op_histogram=histogram,
        estimated_flops=flops,
        notes=notes,
    )


def _tflite_op_flops(op_name: str, outputs: list[int], tensor_elems: list[int]) -> int | None:
    """Rough FLOPs for one TFLite op: 2*MACs for matmul/conv, 0 for cheap ops.

    MACs are approximated as (output elements) * (parameter count per output
    element is unknown at this level), so for matmul/conv we fall back to
    2 * output-elements as a floor and rely on the note in the report.
    Returns None for ops with no cost model.
    """
    out_elems = sum(tensor_elems[i] for i in outputs if 0 <= i < len(tensor_elems))
    if op_name in {"FULLY_CONNECTED", "CONV_2D", "DEPTHWISE_CONV_2D", "BATCH_MATMUL"}:
        return 2 * out_elems
    cheap = {
        "ADD", "MUL", "SUB", "DIV", "RELU", "RELU6", "SOFTMAX", "LOGISTIC",
        "TANH", "RESHAPE", "SQUEEZE", "EXPAND_DIMS", "QUANTIZE", "DEQUANTIZE",
        "MAX_POOL_2D", "AVERAGE_POOL_2D", "CONCATENATION", "PAD", "CAST",
        "TRANSPOSE", "MEAN", "SUM", "STRIDED_SLICE", "GATHER",
    }
    if op_name in cheap:
        return 0
    return None


def _prod(values: list[int]) -> int:
    """Product of a shape vector (empty shape = scalar = 1 element)."""
    result = 1
    for v in values:
        result *= v
    return result


# ---------------------------------------------------------------------------
# ONNX (lazy import — onnx is not a core dependency)
# ---------------------------------------------------------------------------


def _inspect_onnx(path: Path, size: int) -> ModelInfo:
    """Inspect an .onnx model (requires the optional ``onnx`` package).

    Args:
        path: Model file path.
        size: File size in bytes (already measured by the caller).
    """
    try:
        import onnx  # noqa: PLC0415
    except ImportError as exc:
        raise MissingDependencyError(
            "Inspecting .onnx models needs the 'onnx' package, which is not installed.",
            suggestion="pip install onnx",
        ) from exc
    try:
        model = onnx.load(path)
    except Exception as exc:
        raise ModelError(
            f"Could not parse {path.name} as ONNX: {exc}",
            suggestion="Make sure it is a valid ONNX file (try onnx.checker locally).",
        ) from exc

    histogram: dict[str, int] = {}
    for node in model.graph.node:
        histogram[node.op_type] = histogram.get(node.op_type, 0) + 1
    parameter_count = 0
    for initializer in model.graph.initializer:
        parameter_count += max(1, _prod(list(initializer.dims)))
    return ModelInfo(
        path=str(path),
        format="onnx",
        size_bytes=size,
        parameter_count=parameter_count,
        op_histogram=histogram,
        estimated_flops=2 * parameter_count if parameter_count else None,
        notes=["FLOPs estimated as 2 * parameter count (rough lower bound)."],
    )


# ---------------------------------------------------------------------------
# scikit-learn pickle
# ---------------------------------------------------------------------------


def _inspect_pickle(path: Path, size: int) -> ModelInfo:
    """Inspect a pickled scikit-learn model.

    Args:
        path: Model file path.
        size: File size in bytes (already measured by the caller).
    """
    try:
        with path.open("rb") as fh:
            model = pickle.load(fh)
    except Exception as exc:
        raise ModelError(
            f"Could not unpickle {path.name}: {exc}",
            suggestion="Only pickled scikit-learn estimators are supported for .pkl.",
        ) from exc

    kind = type(model).__name__
    module = type(model).__module__
    if not module.startswith(("sklearn", "xgboost", "lightgbm")):
        raise ModelError(
            f"Pickle contains a '{module}.{kind}', not a scikit-learn model.",
            suggestion="ShrinkRay .pkl support covers scikit-learn estimators only.",
        )

    parameter_count = _sklearn_param_count(model)
    notes = ["FLOPs for tree/MLP models depend on input depth; not estimated."]
    return ModelInfo(
        path=str(path),
        format="sklearn-pickle",
        size_bytes=size,
        parameter_count=parameter_count,
        op_histogram={kind: 1},
        estimated_flops=None,
        notes=notes,
    )


def _sklearn_param_count(model: Any) -> int | None:
    """Count learned values in a scikit-learn model (trees, MLP, linear).

    Returns None when the estimator shape is not recognized.
    """
    if hasattr(model, "estimators_"):  # forests, gradient boosting
        total = 0
        for est in getattr(model, "estimators_").ravel() if hasattr(model.estimators_, "ravel") else model.estimators_:
            tree = getattr(est, "tree_", None)
            total += tree.node_count * 2 if tree is not None else 0  # threshold + value
        return total
    if hasattr(model, "tree_"):  # single decision tree
        return model.tree_.node_count * 2
    if hasattr(model, "coefs_"):  # MLP
        return int(sum(c.size for c in model.coefs_) + sum(b.size for b in model.intercepts_))
    if hasattr(model, "coef_"):  # linear models
        coef = model.coef_
        return int(coef.size + getattr(getattr(model, "intercept_", 0), "size", 1))
    return None
