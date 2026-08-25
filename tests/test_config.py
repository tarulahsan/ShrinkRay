"""Tests for shrinkray.toml [defaults] config support."""

from __future__ import annotations

from pathlib import Path

import pytest
from typer.testing import CliRunner

from shrinkray.cli import _load_config, app
from shrinkray.core.errors import ModelError

runner = CliRunner()


def test_no_config_file_returns_empty(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    assert _load_config() == {}


def test_valid_config_parsed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "shrinkray.toml").write_text(
        '[defaults]\ntarget = "esp32s3"\ndata = "cal.npy"\nout = "build"\n', encoding="utf-8"
    )
    assert _load_config() == {"target": "esp32s3", "data": "cal.npy", "out": "build"}


def test_invalid_toml_friendly_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "shrinkray.toml").write_text("[defaults\ntarget =", encoding="utf-8")
    with pytest.raises(ModelError) as excinfo:
        _load_config()
    assert "not valid TOML" in excinfo.value.message


def test_unknown_key_rejected(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "shrinkray.toml").write_text('[defaults]\nchip = "esp32"\n', encoding="utf-8")
    with pytest.raises(ModelError) as excinfo:
        _load_config()
    assert "unknown" in excinfo.value.message


def test_wrong_type_rejected(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "shrinkray.toml").write_text("[defaults]\ntarget = 42\n", encoding="utf-8")
    with pytest.raises(ModelError):
        _load_config()


def test_config_supplies_target_and_out(
    tiny_sklearn_forest: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """convert with no flags uses shrinkray.toml for target and out."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "shrinkray.toml").write_text(
        '[defaults]\ntarget = "atmega328p"\nout = "build dir"\n', encoding="utf-8"
    )
    result = runner.invoke(app, ["convert", str(tiny_sklearn_forest), "--method", "inline"])
    assert result.exit_code == 0, result.output
    assert "atmega328p" in result.output
    assert (tmp_path / "build dir" / "tiny_forest_inline.h").exists()
    assert (tmp_path / "build dir" / "report.md").exists()


def test_cli_flag_overrides_config(
    tiny_sklearn_forest: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "shrinkray.toml").write_text('[defaults]\ntarget = "atmega328p"\n', encoding="utf-8")
    out = tmp_path / "explicit"
    result = runner.invoke(
        app, ["convert", str(tiny_sklearn_forest), "--method", "inline", "--target", "rp2040", "--out", str(out)]
    )
    assert result.exit_code == 0, result.output
    assert "rp2040" in result.output
    assert (out / "tiny_forest_inline.h").exists()


def test_convert_onnx_exit_2_and_others_still_work(tiny_onnx_model: Path, tmp_path: Path) -> None:
    """Acceptance: without ESP-PPQ, pipeline C exits 2; other commands fine."""
    try:
        import esp_ppq  # noqa: F401, PLC0415

        pytest.skip("ESP-PPQ installed; missing-dependency path not testable here")
    except ImportError:
        pass
    result = runner.invoke(app, ["convert", str(tiny_onnx_model), "--target", "esp32p4", "--out", str(tmp_path / "o")])
    assert result.exit_code == 2
    # Rich-markup regression: the extra name must render literally, not be
    # eaten as a [tag].
    assert "pip install shrinkray-cli[espdl]" in result.output
    # All other commands still work:
    assert runner.invoke(app, ["chips"]).exit_code == 0
    assert runner.invoke(app, ["inspect", str(tiny_onnx_model)]).exit_code == 0


def test_espdl_exit_code_2_in_real_subprocess(tiny_onnx_model: Path, tmp_path: Path) -> None:
    """Real-process regression: the OS-level exit code must be exactly 2.

    CliRunner exercises the in-process path; this runs the actual console
    entry like a user's shell does.
    """
    import subprocess
    import sys

    try:
        import esp_ppq  # noqa: F401, PLC0415

        pytest.skip("ESP-PPQ installed; missing-dependency path not testable here")
    except ImportError:
        pass
    result = subprocess.run(
        [sys.executable, "-m", "shrinkray.cli", "convert", str(tiny_onnx_model),
         "--target", "esp32p4", "--out", str(tmp_path / "o")],
        capture_output=True,
        check=False,
    )
    assert result.returncode == 2, (
        f"expected 2, got {result.returncode}\n"
        + result.stderr.decode("utf-8", errors="replace")
    )
    assert "shrinkray-cli[espdl]" in result.stderr.decode("utf-8", errors="replace")


def test_convert_is_quiet_in_subprocess(tiny_keras_model: Path, tmp_path: Path) -> None:
    """TF C++ noise (oneDNN/absl/SavedModel chatter) must not reach the console."""
    import subprocess
    import sys

    result = subprocess.run(
        [sys.executable, "-m", "shrinkray.cli", "convert", str(tiny_keras_model),
         "--target", "esp32s3", "--method", "int8", "--out", str(tmp_path / "o")],
        capture_output=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr.decode("utf-8", errors="replace")
    stderr = result.stderr.decode("utf-8", errors="replace")
    stdout = result.stdout.decode("utf-8", errors="replace")
    for noise in ("oneDNN", "absl::InitializeLog", "Saved artifact", "cuda_platform"):
        assert noise not in stderr, f"stderr noise: {noise}"
        assert noise not in stdout, f"stdout noise: {noise}"
