"""Tests for Pipeline C: ONNX -> .espdl via ESP-PPQ (optional, guarded).

ESP-PPQ is not installed in CI/dev environments, so these tests verify the
graceful-degradation contract: friendly message, exit code 2, and everything
else still working.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from shrinkray.core.errors import MissingDependencyError, ModelError
from shrinkray.pipelines import get_pipelines
from shrinkray.pipelines.espdl import EspdlPipeline


@pytest.fixture()
def pipeline() -> EspdlPipeline:
    return EspdlPipeline()


def test_registry_routes_onnx_to_pipeline_c(tiny_onnx_model: Path) -> None:
    """Pipeline C registers without importing ESP-PPQ."""
    chosen = next((p for p in get_pipelines() if p.can_handle(tiny_onnx_model)), None)
    assert isinstance(chosen, EspdlPipeline)


def test_can_handle_onnx_only(pipeline: EspdlPipeline) -> None:
    assert pipeline.can_handle(Path("m.onnx"))
    assert pipeline.can_handle(Path("M.ONNX"))
    assert not pipeline.can_handle(Path("m.keras"))
    assert not pipeline.can_handle(Path("m.pkl"))


def test_missing_esp_ppq_exit_2(
    tiny_onnx_model: Path, pipeline: EspdlPipeline, tmp_path: Path
) -> None:
    """Without ESP-PPQ: MissingDependencyError, exit code 2, install hint."""
    try:
        import esp_ppq  # noqa: F401, PLC0415

        pytest.skip("ESP-PPQ installed; missing-dependency path not testable here")
    except ImportError:
        pass
    with pytest.raises(MissingDependencyError) as excinfo:
        pipeline.convert(tiny_onnx_model, method="int8", data=None, out_dir=tmp_path)
    assert excinfo.value.exit_code == 2
    assert "pip install shrinkray-cli[espdl]" in excinfo.value.suggestion


def test_wrong_method_friendly(pipeline: EspdlPipeline, tmp_path: Path) -> None:
    with pytest.raises(ModelError) as excinfo:
        pipeline.convert(tmp_path / "m.onnx", method="float", data=None, out_dir=tmp_path)
    assert "--method int8" in excinfo.value.suggestion
