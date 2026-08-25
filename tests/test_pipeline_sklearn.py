"""Tests for Pipeline B: scikit-learn pickle -> C99 header via emlearn."""

from __future__ import annotations

import json
import pickle
from pathlib import Path

import pytest

from shrinkray.core.errors import ModelError
from shrinkray.pipelines import get_pipelines
from shrinkray.pipelines.sklearn_c import SklearnCPipeline


@pytest.fixture()
def pipeline() -> SklearnCPipeline:
    return SklearnCPipeline()


def test_registry_routes_pkl_to_pipeline_b(tiny_sklearn_forest: Path) -> None:
    chosen = next((p for p in get_pipelines() if p.can_handle(tiny_sklearn_forest)), None)
    assert isinstance(chosen, SklearnCPipeline)


def test_can_handle_pkl_only(pipeline: SklearnCPipeline) -> None:
    assert pipeline.can_handle(Path("m.pkl"))
    assert not pipeline.can_handle(Path("m.keras"))
    assert not pipeline.can_handle(Path("m.tflite"))


def test_convert_inline_produces_c99_header(
    tiny_sklearn_forest: Path, pipeline: SklearnCPipeline, tmp_path: Path
) -> None:
    artifact = pipeline.convert(tiny_sklearn_forest, method="inline", data=None, out_dir=tmp_path)
    header = Path(artifact.path)
    assert header.exists() and header.stat().st_size > 0
    assert header.suffix == ".h"
    assert artifact.format == "c99-header"
    assert artifact.est_peak_ram_bytes is None  # no tensor arena for tree code
    text = header.read_text(encoding="utf-8")
    assert "#include <stdint.h>" in text  # C99 fixed-width types
    assert "model_predict" in text or "static inline" in text
    json.dumps(artifact.to_dict())


def test_convert_rejects_other_methods(
    tiny_sklearn_forest: Path, pipeline: SklearnCPipeline, tmp_path: Path
) -> None:
    with pytest.raises(ModelError) as excinfo:
        pipeline.convert(tiny_sklearn_forest, method="int8", data=None, out_dir=tmp_path)
    assert "inline" in excinfo.value.suggestion


def test_convert_rejects_non_sklearn_pickle(pipeline: SklearnCPipeline, tmp_path: Path) -> None:
    junk = tmp_path / "junk.pkl"
    with junk.open("wb") as fh:
        pickle.dump({"not": "a model"}, fh)
    with pytest.raises(ModelError) as excinfo:
        pipeline.convert(junk, method="inline", data=None, out_dir=tmp_path)
    assert "scikit-learn" in excinfo.value.suggestion


def test_convert_corrupt_pickle(pipeline: SklearnCPipeline, tmp_path: Path) -> None:
    bad = tmp_path / "bad.pkl"
    bad.write_bytes(b"not a pickle at all")
    with pytest.raises(ModelError):
        pipeline.convert(bad, method="inline", data=None, out_dir=tmp_path)


def test_output_dir_with_spaces(tiny_sklearn_forest: Path, pipeline: SklearnCPipeline, tmp_path: Path) -> None:
    out = tmp_path / "öut dir"
    artifact = pipeline.convert(tiny_sklearn_forest, method="inline", data=None, out_dir=out)
    assert Path(artifact.path).exists()
