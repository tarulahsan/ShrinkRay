"""Tests for model inspection across all supported formats."""

from __future__ import annotations

from pathlib import Path

import pytest

from shrinkray.core.errors import ModelError
from shrinkray.core.inspector import inspect_model


def test_inspect_keras(tiny_keras_model: Path) -> None:
    info = inspect_model(tiny_keras_model)
    assert info.format == "keras"
    # Dense(10->8) + Dense(8->3): (80+8) + (24+3) = 115 parameters.
    assert info.parameter_count == 115
    assert info.size_bytes > 0
    assert info.op_histogram.get("Dense") == 2
    assert info.estimated_flops == 2 * 10 * 8 + 2 * 8 * 3
    # to_dict must be JSON-safe.
    import json

    json.dumps(info.to_dict())


def test_inspect_h5(tiny_keras_model: Path) -> None:
    h5 = tiny_keras_model.with_suffix(".h5")
    info = inspect_model(h5)
    assert info.format == "h5"
    assert info.parameter_count == 115


def test_inspect_tflite_without_tensorflow_path(tiny_tflite_model: Path) -> None:
    """TFLite inspection uses the built-in flatbuffer reader (no TF needed)."""
    info = inspect_model(tiny_tflite_model)
    assert info.format == "tflite"
    assert info.parameter_count == 115
    assert info.op_histogram.get("FULLY_CONNECTED", 0) >= 1
    assert info.size_bytes == tiny_tflite_model.stat().st_size
    import json

    json.dumps(info.to_dict())


def test_inspect_sklearn_pickle(tiny_sklearn_forest: Path) -> None:
    info = inspect_model(tiny_sklearn_forest)
    assert info.format == "sklearn-pickle"
    assert info.parameter_count is not None and info.parameter_count > 0
    assert "RandomForestClassifier" in info.op_histogram


def test_inspect_onnx(tiny_onnx_model: Path) -> None:
    info = inspect_model(tiny_onnx_model)
    assert info.format == "onnx"
    assert info.parameter_count == 30  # 10x3 weight initializer
    assert info.op_histogram.get("Gemm") == 1


def test_inspect_missing_file(tmp_path: Path) -> None:
    with pytest.raises(ModelError) as excinfo:
        inspect_model(tmp_path / "ghost.keras")
    assert excinfo.value.exit_code == 1


def test_inspect_unsupported_extension(tmp_path: Path) -> None:
    weird = tmp_path / "model.weird"
    weird.write_bytes(b"nope")
    with pytest.raises(ModelError) as excinfo:
        inspect_model(weird)
    assert "Supported" in excinfo.value.suggestion


def test_inspect_corrupt_tflite(tmp_path: Path) -> None:
    bad = tmp_path / "corrupt.tflite"
    bad.write_bytes(b"this is not a flatbuffer at all")
    with pytest.raises(ModelError):
        inspect_model(bad)


def test_inspect_path_with_spaces_and_unicode(tiny_tflite_model: Path, tmp_path: Path) -> None:
    """Cross-platform trap: non-ASCII directory names and spaces must work."""
    nested = tmp_path / "my models démo"
    nested.mkdir()
    moved = nested / "tiny model.tflite"
    moved.write_bytes(tiny_tflite_model.read_bytes())
    info = inspect_model(moved)
    assert info.format == "tflite"
    assert info.parameter_count == 115
