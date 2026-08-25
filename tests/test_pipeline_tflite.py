"""Tests for Pipeline A: Keras/TFLite -> quantized TFLite + C array."""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pytest

from shrinkray.core.errors import MissingDependencyError, ModelError
from shrinkray.pipelines import get_pipelines
from shrinkray.pipelines.tflite_c import TfliteCPipeline


@pytest.fixture()
def cal_data(tmp_path: Path) -> Path:
    """Calibration samples matching the Keras fixture's input shape (N, 10)."""
    rng = np.random.default_rng(7)
    path = tmp_path / "cal.npy"
    np.save(path, rng.random((8, 10), dtype=np.float32))
    return path


@pytest.fixture()
def pipeline() -> TfliteCPipeline:
    return TfliteCPipeline()


def test_registry_finds_pipeline_for_keras(tiny_keras_model: Path) -> None:
    chosen = next((p for p in get_pipelines() if p.can_handle(tiny_keras_model)), None)
    assert isinstance(chosen, TfliteCPipeline)


def test_can_handle_suffixes(pipeline: TfliteCPipeline) -> None:
    for name in ("m.keras", "m.h5", "m.tflite", "M.KERAS"):
        assert pipeline.can_handle(Path(name))
    assert not pipeline.can_handle(Path("m.pkl"))
    assert not pipeline.can_handle(Path("m.onnx"))


def test_convert_int8_dynamic_range(tiny_keras_model: Path, pipeline: TfliteCPipeline, tmp_path: Path) -> None:
    artifact = pipeline.convert(tiny_keras_model, method="int8", data=None, out_dir=tmp_path)
    tflite = Path(artifact.path)
    assert tflite.exists() and tflite.stat().st_size > 0
    assert artifact.size_bytes == tflite.stat().st_size
    assert artifact.est_peak_ram_bytes is not None and artifact.est_peak_ram_bytes > 0
    assert artifact.accuracy is None  # no calibration data given
    json.dumps(artifact.to_dict())

    # Note: no size-shrink assertion here — converters skip quantizing very
    # small layers, so tiny fixtures may not shrink under dynamic-range quant.

    # Golden check: C array syntax.
    cc = Path(artifact.extra_files[0]).read_text(encoding="utf-8")
    assert "const unsigned char g_model[]" in cc
    assert f"const unsigned int g_model_len = {artifact.size_bytes};" in cc
    hex_lines = [ln for ln in cc.splitlines() if ln.strip().startswith("0x")]
    assert all(len(re.findall(r"0x[0-9a-f]{2}", ln)) <= 12 for ln in hex_lines)
    header = Path(artifact.extra_files[1]).read_text(encoding="utf-8")
    assert "#ifndef" in header and "extern const unsigned char g_model[]" in header


def test_convert_int8_full_integer_with_data(
    tiny_keras_model: Path, cal_data: Path, pipeline: TfliteCPipeline, tmp_path: Path
) -> None:
    artifact = pipeline.convert(tiny_keras_model, method="int8", data=cal_data, out_dir=tmp_path)
    assert artifact.accuracy is not None
    assert artifact.accuracy["max_abs_error"] >= 0.0
    assert 0.0 <= artifact.accuracy["top1_agreement_pct"] <= 100.0


def test_convert_float_method(tiny_keras_model: Path, pipeline: TfliteCPipeline, tmp_path: Path) -> None:
    artifact = pipeline.convert(tiny_keras_model, method="float", data=None, out_dir=tmp_path)
    assert Path(artifact.path).exists()
    assert artifact.method == "float"


def test_convert_int16_requires_data(tiny_keras_model: Path, pipeline: TfliteCPipeline, tmp_path: Path) -> None:
    with pytest.raises(ModelError) as excinfo:
        pipeline.convert(tiny_keras_model, method="int16", data=None, out_dir=tmp_path)
    assert "--data" in excinfo.value.suggestion


def test_convert_int16_with_data(
    tiny_keras_model: Path, cal_data: Path, pipeline: TfliteCPipeline, tmp_path: Path
) -> None:
    artifact = pipeline.convert(tiny_keras_model, method="int16", data=cal_data, out_dir=tmp_path)
    assert Path(artifact.path).exists() and artifact.size_bytes > 0


def test_tflite_input_float_repackages(tiny_tflite_model: Path, pipeline: TfliteCPipeline, tmp_path: Path) -> None:
    artifact = pipeline.convert(tiny_tflite_model, method="float", data=None, out_dir=tmp_path)
    assert Path(artifact.path).read_bytes() == tiny_tflite_model.read_bytes()


def test_tflite_input_rejects_quantization(tiny_tflite_model: Path, pipeline: TfliteCPipeline, tmp_path: Path) -> None:
    with pytest.raises(ModelError) as excinfo:
        pipeline.convert(tiny_tflite_model, method="int8", data=None, out_dir=tmp_path)
    assert "original .keras/.h5" in excinfo.value.suggestion


def test_bad_method_message(pipeline: TfliteCPipeline, tmp_path: Path) -> None:
    with pytest.raises(ModelError) as excinfo:
        pipeline.convert(tmp_path / "x.keras", method="inline", data=None, out_dir=tmp_path)
    assert "inline" in excinfo.value.message
    assert "scikit-learn" in excinfo.value.suggestion


def test_missing_calibration_file(tiny_keras_model: Path, pipeline: TfliteCPipeline, tmp_path: Path) -> None:
    with pytest.raises(ModelError):
        pipeline.convert(tiny_keras_model, method="int8", data=tmp_path / "nope.npy", out_dir=tmp_path)


def test_output_dir_with_spaces(tiny_keras_model: Path, pipeline: TfliteCPipeline, tmp_path: Path) -> None:
    """Cross-platform trap: output paths with spaces must work."""
    out = tmp_path / "my out puts"
    artifact = pipeline.convert(tiny_keras_model, method="int8", data=None, out_dir=out)
    assert Path(artifact.path).exists()


def test_missing_tensorflow_raises_exit_2(
    tiny_keras_model: Path, pipeline: TfliteCPipeline, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(__import__("sys").modules, "tensorflow", None)
    with pytest.raises(MissingDependencyError) as excinfo:
        pipeline.convert(tiny_keras_model, method="int8", data=None, out_dir=tmp_path)
    assert excinfo.value.exit_code == 2
