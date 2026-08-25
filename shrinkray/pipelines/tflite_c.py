"""Pipeline A: Keras/TFLite -> quantized TFLite + C byte-array (.cc/.h).

TensorFlow is imported lazily inside ``convert()`` only, so importing this
module (and the whole pipeline registry) works without TensorFlow installed.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

import numpy as np

from shrinkray.core.errors import MissingDependencyError, ModelError
from shrinkray.core.estimator import estimate_peak_ram
from shrinkray.core.inspector import _load_tf, _muted_c_streams
from shrinkray.pipelines.base import Artifact, Pipeline

_C_BYTES_PER_LINE = 12


class TfliteCPipeline(Pipeline):
    """Convert .keras/.h5/.tflite models to MCU-ready TFLite + C arrays."""

    name = "tflite_c"
    methods = ("int8", "int16", "float")

    def can_handle(self, model_path: Path) -> bool:
        """Handle Keras and TFLite file extensions."""
        return Path(model_path).suffix.lower() in (".keras", ".h5", ".tflite")

    def convert(
        self,
        model_path: Path,
        *,
        method: str,
        data: Path | None,
        out_dir: Path,
    ) -> Artifact:
        """Convert a Keras/TFLite model and write .tflite + .cc/.h files.

        Quantization behaviour:
            - ``int8`` with ``--data``: full-integer quantization using the
              calibration samples as the representative dataset.
            - ``int8`` without ``--data``: dynamic-range quantization.
            - ``int16``: int16 activations / int8 weights; requires ``--data``.
            - ``float``: no quantization (also the only mode that accepts an
              already-TFLite input — it is repackaged, not re-quantized).
        """
        if method not in self.methods:
            raise ModelError(
                f"Pipeline A can't do method '{method}'.",
                suggestion="Use int8, int16, or float. ('inline' is for scikit-learn .pkl models.)",
            )
        path = Path(model_path)
        # Repackaging an existing .tflite needs no TensorFlow at all.
        tf = (
            None
            if (path.suffix.lower() == ".tflite" and method == "float")
            else _load_tf("Pipeline A (tflite_c)")
        )
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        stem = f"{path.stem}_{method}"

        # Mute C++/absl/print chatter for the whole TF-touching section;
        # exceptions (converted to ModelError) still propagate normally.
        with _muted_c_streams():
            tflite_bytes, original_runner = self._to_tflite(tf, path, method, data)
            accuracy = None
            if data is not None and original_runner is not None:
                accuracy = _measure_accuracy(tf, original_runner, tflite_bytes, Path(data))

        tflite_path = out / f"{stem}.tflite"
        tflite_path.write_bytes(tflite_bytes)

        cc_path = out / f"{stem}.cc"
        h_path = out / f"{stem}.h"
        _write_c_array(tflite_bytes, cc_path, h_path)

        return Artifact(
            name=stem,
            path=str(tflite_path),
            size_bytes=len(tflite_bytes),
            method=method,
            format="tflite+c-array",
            extra_files=[str(cc_path), str(h_path)],
            est_peak_ram_bytes=estimate_peak_ram(tflite_path),
            accuracy=accuracy,
        )

    def _to_tflite(
        self, tf: Any, path: Path, method: str, data: Path | None
    ) -> tuple[bytes, Callable[[np.ndarray], np.ndarray] | None]:
        """Produce TFLite bytes plus a runner for the original model.

        The runner (used for accuracy comparison) is None when the input was
        already TFLite.
        """
        suffix = path.suffix.lower()
        if suffix == ".tflite":
            if method != "float":
                raise ModelError(
                    "Can't quantize an already-TFLite model.",
                    suggestion="Pass the original .keras/.h5 instead, or use --method float to repackage it.",
                )
            return path.read_bytes(), None

        try:
            keras_model = tf.keras.models.load_model(path)
        except Exception as exc:
            raise ModelError(
                f"Keras could not load {path.name}: {exc}",
                suggestion="Provide a complete saved model (.keras/.h5), not raw weights.",
            ) from exc

        try:
            converter = tf.lite.TFLiteConverter.from_keras_model(keras_model)
            if method == "int8":
                converter.optimizations = [tf.lite.Optimize.DEFAULT]
                if data is not None:
                    converter.representative_dataset = _representative_dataset(data)
                    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
            elif method == "int16":
                if data is None:
                    raise ModelError(
                        "Method 'int16' needs calibration data.",
                        suggestion="Pass --data calibration.npy (a small float32 sample array).",
                    )
                converter.optimizations = [tf.lite.Optimize.DEFAULT]
                converter.representative_dataset = _representative_dataset(data)
                converter.target_spec.supported_ops = [
                    tf.lite.OpsSet.EXPERIMENTAL_TFLITE_BUILTINS_ACTIVATIONS_INT16_WEIGHTS_INT8
                ]
            tflite_bytes = converter.convert()
        except ModelError:
            raise
        except Exception as exc:
            raise ModelError(
                f"TFLite conversion failed: {exc}",
                suggestion="If an op is unsupported, try --method float to isolate the problem.",
            ) from exc

        def run_original(samples: np.ndarray) -> np.ndarray:
            """Run the original Keras model on calibration samples."""
            return np.asarray(keras_model.predict(samples, verbose=0))

        return tflite_bytes, run_original


def _representative_dataset(data_path: Path) -> Callable[[], Any]:
    """Build a TFLite representative-dataset generator from a .npy file."""
    samples = _load_calibration(data_path)

    def gen() -> Any:
        for row in samples:
            yield [row[None, :].astype(np.float32)]

    return gen


def _load_calibration(data_path: Path) -> np.ndarray:
    """Load calibration samples from .npy with shape sanity checks."""
    path = Path(data_path)
    if not path.is_file():
        raise ModelError(
            f"Calibration data not found: {path}",
            suggestion="Save a small sample array with np.save('cal.npy', x.astype('float32')).",
        )
    try:
        samples = np.load(path)
    except Exception as exc:
        raise ModelError(
            f"Could not load calibration data {path.name}: {exc}",
            suggestion="Expected a .npy file written by numpy.save.",
        ) from exc
    if samples.ndim < 2 or samples.shape[0] == 0:
        raise ModelError(
            f"Calibration data must be a 2D+ array with at least one sample, got shape {samples.shape}.",
            suggestion="Shape should be (num_samples, ...features).",
        )
    return np.asarray(samples, dtype=np.float32)


def _measure_accuracy(
    tf: Any,
    run_original: Callable[[np.ndarray], np.ndarray],
    tflite_bytes: bytes,
    data_path: Path,
) -> dict[str, float]:
    """Compare original vs. converted model on the calibration samples.

    Returns max-abs-error across all outputs, plus top-1 agreement % when
    the output looks like class scores (last dim > 1).
    """
    samples = _load_calibration(data_path)
    try:
        reference = run_original(samples)

        interpreter = tf.lite.Interpreter(model_content=tflite_bytes)
        interpreter.allocate_tensors()
        input_index = interpreter.get_input_details()[0]["index"]
        output_index = interpreter.get_output_details()[0]["index"]
        outputs = []
        for row in samples:
            interpreter.set_tensor(input_index, row[None, :].astype(np.float32))
            interpreter.invoke()
            outputs.append(interpreter.get_tensor(output_index)[0])
        quantized = np.asarray(outputs)
    except Exception as exc:
        raise ModelError(
            f"Accuracy check failed while running the models: {exc}",
            suggestion="Check that the calibration data shape matches the model input.",
        ) from exc

    result = {"max_abs_error": float(np.max(np.abs(reference - quantized)))}
    if reference.ndim >= 2 and reference.shape[-1] > 1:
        agreement = np.mean(np.argmax(reference, axis=-1) == np.argmax(quantized, axis=-1))
        result["top1_agreement_pct"] = round(float(agreement) * 100.0, 1)
    return result


def _write_c_array(tflite_bytes: bytes, cc_path: Path, h_path: Path) -> None:
    """Write the model as ``const unsigned char g_model[]`` .cc/.h pair.

    Formatted 12 bytes per line, C99-compatible, include-guarded header.
    """
    guard = f"{cc_path.stem.upper().replace('-', '_')}_H"
    header = (
        f"// Generated by ShrinkRay — do not edit.\n"
        f"#ifndef {guard}\n#define {guard}\n\n"
        f"extern const unsigned char g_model[];\n"
        f"extern const unsigned int g_model_len;\n\n"
        f"#endif  // {guard}\n"
    )
    h_path.write_text(header, encoding="utf-8", newline="\n")

    lines = [
        "// Generated by ShrinkRay — do not edit.",
        f'#include "{h_path.name}"',
        "",
        "const unsigned char g_model[] = {",
    ]
    for offset in range(0, len(tflite_bytes), _C_BYTES_PER_LINE):
        chunk = tflite_bytes[offset : offset + _C_BYTES_PER_LINE]
        lines.append("  " + ", ".join(f"0x{b:02x}" for b in chunk) + ",")
    lines.append("};")
    lines.append(f"const unsigned int g_model_len = {len(tflite_bytes)};")
    lines.append("")
    cc_path.write_text("\n".join(lines), encoding="utf-8", newline="\n")
