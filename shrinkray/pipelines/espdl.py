"""Pipeline C: ONNX -> quantized .espdl via ESP-PPQ (optional extra).

ESP-PPQ is NOT a core dependency. It is imported lazily inside ``convert()``
behind try/except; when absent, the user gets a friendly message with install
instructions and exit code 2 — every other command keeps working.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from shrinkray.core.errors import MissingDependencyError, ModelError
from shrinkray.pipelines.base import Artifact, Pipeline


class EspdlPipeline(Pipeline):
    """Convert .onnx models to quantized .espdl for ESP32-S3/P4 (ESP-DL)."""

    name = "espdl"
    methods = ("int8",)

    def can_handle(self, model_path: Path) -> bool:
        """Handle ONNX model files."""
        return Path(model_path).suffix.lower() == ".onnx"

    def convert(
        self,
        model_path: Path,
        *,
        method: str,
        data: Path | None,
        out_dir: Path,
    ) -> Artifact:
        """Quantize an ONNX model to .espdl via ESP-PPQ.

        Raises:
            MissingDependencyError: If ESP-PPQ (the ``espdl`` extra) is not
                installed — exit code 2 with install instructions.
            ModelError: On any ESP-PPQ conversion failure.
        """
        if method not in self.methods:
            raise ModelError(
                f"Pipeline C can't do method '{method}'.",
                suggestion="ESP-DL quantization uses --method int8.",
            )
        esp_ppq = self._load_esp_ppq()
        return self._run_esp_ppq(esp_ppq, Path(model_path), Path(out_dir))

    @staticmethod
    def _load_esp_ppq() -> Any:
        """Import ESP-PPQ lazily, with friendly install instructions."""
        try:
            import esp_ppq  # noqa: PLC0415
        except ImportError as exc:
            raise MissingDependencyError(
                "Pipeline C (ONNX -> .espdl) needs ESP-PPQ, which is not installed.",
                suggestion="pip install shrinkray-cli[espdl]  (heavier deps; everything else works without it)",
            ) from exc
        return esp_ppq

    def _run_esp_ppq(self, esp_ppq: Any, path: Path, out_dir: Path) -> Artifact:
        """Run the actual ESP-PPQ quantization and write the .espdl artifact."""
        if not path.is_file():
            raise ModelError(
                f"Model file not found: {path}",
                suggestion="Check the path — tab-complete it rather than typing from memory.",
            )
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"{path.stem}_int8.espdl"
        try:
            from esp_ppq.api import espdl_quantize_onnx  # noqa: PLC0415

            espdl_quantize_onnx(
                onnx_import_file=str(path),
                espdl_export_path=str(out_path),
                target="esp32p4",
                num_of_bits=8,
            )
        except Exception as exc:
            raise ModelError(
                f"ESP-PPQ quantization failed for {path.name}: {exc}",
                suggestion="Check the ONNX model is valid (onnx.checker) and ops are ESP-DL supported.",
            ) from exc
        return Artifact(
            name=f"{path.stem}_int8",
            path=str(out_path),
            size_bytes=out_path.stat().st_size,
            method="int8",
            format="espdl",
            extra_files=[],
            est_peak_ram_bytes=None,
            accuracy=None,
        )
