"""End-to-end CLI tests via typer.testing.CliRunner."""

from __future__ import annotations

import json
from pathlib import Path

from typer.testing import CliRunner

from shrinkray.cli import app

runner = CliRunner()


def test_help_lists_commands() -> None:
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    assert "inspect" in result.output
    assert "chips" in result.output


def test_chips_command_lists_database() -> None:
    result = runner.invoke(app, ["chips"])
    assert result.exit_code == 0
    assert "esp32s3" in result.output
    assert "atmega328p" in result.output
    assert "12 chips" in result.output


def test_chips_command_with_extra_file(tmp_path: Path) -> None:
    extra = tmp_path / "extra.json"
    extra.write_text(
        json.dumps(
            {"chips": [{"name": "testchip", "flash_kb": 64, "sram_kb": 16, "clock_mhz": 48}]}
        ),
        encoding="utf-8",
    )
    result = runner.invoke(app, ["chips", "--chips", str(extra)])
    assert result.exit_code == 0
    assert "testchip" in result.output
    assert "13 chips" in result.output


def test_chips_command_bad_extra_file_exit_1(tmp_path: Path) -> None:
    result = runner.invoke(app, ["chips", "--chips", str(tmp_path / "nope.json")])
    assert result.exit_code == 1
    assert "Error" in result.output


def test_inspect_tflite_cli(tiny_tflite_model: Path) -> None:
    result = runner.invoke(app, ["inspect", str(tiny_tflite_model)])
    assert result.exit_code == 0
    assert "tflite" in result.output
    assert "115" in result.output
    assert "FULLY_CONNECTED" in result.output


def test_inspect_sklearn_cli(tiny_sklearn_forest: Path) -> None:
    result = runner.invoke(app, ["inspect", str(tiny_sklearn_forest)])
    assert result.exit_code == 0
    assert "sklearn-pickle" in result.output


def test_inspect_missing_file_exit_1(tmp_path: Path) -> None:
    result = runner.invoke(app, ["inspect", str(tmp_path / "missing.keras")])
    assert result.exit_code == 1
    assert "not found" in result.output


def test_inspect_from_other_cwd(tiny_tflite_model: Path, tmp_path: Path, monkeypatch) -> None:
    """Cross-platform trap: running from a directory other than the model's."""
    monkeypatch.chdir(tmp_path)
    result = runner.invoke(app, ["inspect", str(tiny_tflite_model)])
    assert result.exit_code == 0


# --- convert (Pipeline A) ----------------------------------------------------


def test_convert_end_to_end_fits(tiny_keras_model: Path, tmp_path: Path) -> None:
    out = tmp_path / "outputs"
    result = runner.invoke(
        app, ["convert", str(tiny_keras_model), "--target", "esp32s3", "--method", "int8", "--out", str(out)]
    )
    assert result.exit_code == 0, result.output
    assert "FITS" in result.output
    assert (out / "tiny_int8.tflite").exists()
    cc = (out / "tiny_int8.cc").read_text(encoding="utf-8")
    assert "const unsigned char g_model[]" in cc
    assert (out / "tiny_int8.h").exists()


def test_convert_with_calibration_reports_accuracy(tiny_keras_model: Path, tmp_path: Path) -> None:
    import numpy as np

    cal = tmp_path / "cal.npy"
    np.save(cal, np.random.default_rng(1).random((8, 10), dtype=np.float32))
    result = runner.invoke(
        app,
        ["convert", str(tiny_keras_model), "--target", "esp32s3", "--method", "int8",
         "--data", str(cal), "--out", str(tmp_path / "o")],
    )
    assert result.exit_code == 0, result.output
    assert "max-abs-error" in result.output
    assert "top-1 agreement" in result.output


def test_convert_too_big_exit_3(tiny_keras_model: Path, tmp_path: Path) -> None:
    """A user chip with 1 KiB flash makes even the tiny float model TOO_BIG."""
    extra = tmp_path / "tiny_chip.json"
    extra.write_text(
        json.dumps({"chips": [{"name": "pinhead", "flash_kb": 1, "sram_kb": 1, "clock_mhz": 1}]}),
        encoding="utf-8",
    )
    result = runner.invoke(
        app,
        ["convert", str(tiny_keras_model), "--target", "pinhead", "--method", "float",
         "--chips", str(extra), "--out", str(tmp_path / "o")],
    )
    assert result.exit_code == 3
    assert "TOO_BIG" in result.output


def test_convert_all_chips_exit_0(tiny_keras_model: Path, tmp_path: Path) -> None:
    result = runner.invoke(
        app, ["convert", str(tiny_keras_model), "--all-chips", "--method", "int8", "--out", str(tmp_path / "o")]
    )
    assert result.exit_code == 0, result.output
    assert "esp32s3" in result.output
    assert "atmega328p" in result.output


def test_convert_no_target_errors(tiny_keras_model: Path, tmp_path: Path) -> None:
    result = runner.invoke(app, ["convert", str(tiny_keras_model), "--out", str(tmp_path / "o")])
    assert result.exit_code == 1
    assert "--target" in result.output


def test_convert_unknown_target_exit_1(tiny_keras_model: Path, tmp_path: Path) -> None:
    result = runner.invoke(
        app, ["convert", str(tiny_keras_model), "--target", "z80", "--out", str(tmp_path / "o")]
    )
    assert result.exit_code == 1
    assert "Unknown chip" in result.output


def test_convert_unsupported_format_exit_1(tmp_path: Path) -> None:
    weird = tmp_path / "model.xyz"
    weird.write_bytes(b"x")
    result = runner.invoke(app, ["convert", str(weird), "--target", "esp32s3", "--out", str(tmp_path / "o")])
    assert result.exit_code == 1
    assert "No pipeline" in result.output


def test_convert_sklearn_end_to_end(tiny_sklearn_forest: Path, tmp_path: Path) -> None:
    out = tmp_path / "outputs"
    result = runner.invoke(
        app, ["convert", str(tiny_sklearn_forest), "--target", "atmega328p", "--method", "inline", "--out", str(out)]
    )
    assert result.exit_code == 0, result.output
    assert (out / "tiny_forest_inline.h").exists()
    assert (out / "report.md").exists()
    assert (out / "report.html").exists()
    assert "atmega328p" in result.output


def test_cli_survives_cp1252_console(tmp_path: Path) -> None:
    """CP1252 regression: emoji/arrows must not crash a legacy Windows console.

    Runs the real CLI in a subprocess with PYTHONIOENCODING=cp1252; before the
    fix this raised UnicodeEncodeError on the '→' and emoji characters.
    """
    import os
    import subprocess
    import sys

    env = dict(os.environ, PYTHONIOENCODING="cp1252")
    result = subprocess.run(
        [sys.executable, "-m", "shrinkray.cli", "chips"],
        capture_output=True,
        env=env,
        check=False,
    )
    assert result.returncode == 0, result.stderr.decode("utf-8", errors="replace")
