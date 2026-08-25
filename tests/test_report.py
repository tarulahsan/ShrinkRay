"""Tests for report.md / report.html generation."""

from __future__ import annotations

from pathlib import Path

from shrinkray import __version__
from shrinkray.core.chips import check_fit, load_chips
from shrinkray.core.inspector import inspect_model
from shrinkray.core.report import write_reports
from shrinkray.pipelines.tflite_c import TfliteCPipeline


def _make_artifact(tiny_keras_model: Path, out_dir: Path):
    return TfliteCPipeline().convert(tiny_keras_model, method="int8", data=None, out_dir=out_dir)


def test_reports_written_and_complete(tiny_keras_model: Path, tmp_path: Path) -> None:
    out = tmp_path / "out"
    artifact = _make_artifact(tiny_keras_model, out)
    chips = load_chips()
    chip = chips["esp32s3"]
    verdicts = [check_fit(chip, artifact.size_bytes, artifact.est_peak_ram_bytes or 0)]
    info = inspect_model(tiny_keras_model)

    md_path, html_path = write_reports(
        model_info=info,
        artifact=artifact,
        verdicts=verdicts,
        primary_chip=chip,
        out_dir=out,
        version=__version__,
    )
    assert md_path.exists() and html_path.exists()

    md = md_path.read_text(encoding="utf-8")
    assert "# ShrinkRay report" in md
    assert "esp32s3" in md and "FITS" in md
    assert "## Next steps" in md
    assert "g_model" in md  # litert-m instructions reference the C array

    html = html_path.read_text(encoding="utf-8")
    assert "<svg" in html  # inline SVG chart survived unescaped
    assert "esp32s3" in html
    assert "http" not in html.replace("http://www.w3.org/2000/svg", "")  # no external assets
    assert "<pre>" in html


def test_html_escapes_model_paths(tmp_path: Path, tiny_keras_model: Path) -> None:
    """A hostile filename must not inject HTML into the report."""
    out = tmp_path / "out"
    artifact = _make_artifact(tiny_keras_model, out)
    chip = load_chips()["rp2040"]
    info = inspect_model(tiny_keras_model)
    info.path = "evil<script>alert(1)</script>.keras"
    _, html_path = write_reports(
        model_info=info,
        artifact=artifact,
        verdicts=[check_fit(chip, artifact.size_bytes, 0)],
        primary_chip=chip,
        out_dir=out,
        version="0.0.0-test",
    )
    html = html_path.read_text(encoding="utf-8")
    assert "<script>alert" not in html
    assert "&lt;script&gt;" in html


def test_report_without_ram_estimate(tmp_path: Path, tiny_sklearn_forest: Path) -> None:
    """Pipeline B artifacts have no RAM estimate; report must still render."""
    from shrinkray.pipelines.sklearn_c import SklearnCPipeline

    artifact = SklearnCPipeline().convert(tiny_sklearn_forest, method="inline", data=None, out_dir=tmp_path)
    chip = load_chips()["atmega328p"]
    info = inspect_model(tiny_sklearn_forest)
    md_path, html_path = write_reports(
        model_info=info,
        artifact=artifact,
        verdicts=[check_fit(chip, artifact.size_bytes, 0)],
        primary_chip=chip,
        out_dir=tmp_path,
        version=__version__,
    )
    assert "n/a" in md_path.read_text(encoding="utf-8")
    assert "model_predict" in md_path.read_text(encoding="utf-8")  # emlearn next steps
