"""Pipeline B: scikit-learn pickle -> single C99 header via emlearn.

emlearn is a core dependency, so this pipeline always works. ``inline``
method produces a portable, dependency-free C99 header that compiles even on
8-bit AVR toolchains (e.g. ATmega328P).
"""

from __future__ import annotations

import pickle
from pathlib import Path

from shrinkray.core.errors import ModelError
from shrinkray.pipelines.base import Artifact, Pipeline


class SklearnCPipeline(Pipeline):
    """Convert pickled scikit-learn models to a single C99 header."""

    name = "sklearn_c"
    methods = ("inline",)

    def can_handle(self, model_path: Path) -> bool:
        """Handle pickled scikit-learn models (.pkl)."""
        return Path(model_path).suffix.lower() == ".pkl"

    def convert(
        self,
        model_path: Path,
        *,
        method: str,
        data: Path | None,
        out_dir: Path,
    ) -> Artifact:
        """Convert a .pkl model to ``<stem>_inline.h`` (C99, emlearn inline).

        RAM is not arena-estimable for tree/MLP C code (no tensor graph), so
        ``est_peak_ram_bytes`` is None and fit checks use flash only.
        """
        if method not in self.methods:
            raise ModelError(
                f"Pipeline B can't do method '{method}'.",
                suggestion="scikit-learn models support only --method inline. (int8/float are for Keras/TFLite.)",
            )
        path = Path(model_path)
        try:
            with path.open("rb") as fh:
                model = pickle.load(fh)
        except Exception as exc:
            raise ModelError(
                f"Could not unpickle {path.name}: {exc}",
                suggestion="Only pickled scikit-learn estimators are supported for .pkl.",
            ) from exc
        if not type(model).__module__.startswith("sklearn"):
            raise ModelError(
                f"Pickle contains a '{type(model).__module__}.{type(model).__name__}', not a scikit-learn model.",
                suggestion="Pipeline B covers scikit-learn estimators (trees, forests, MLP, ...).",
            )

        try:
            import emlearn  # noqa: PLC0415

            code = emlearn.convert(model, method="inline", dtype="float").save(name="model")
        except Exception as exc:
            raise ModelError(
                f"emlearn could not convert this {type(model).__name__}: {exc}",
                suggestion="Supported: tree/forest/gradient-boosting classifiers & regressors, MLP. "
                "Check the estimator type is on emlearn's supported list.",
            ) from exc

        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        stem = f"{path.stem}_{method}"
        h_path = out / f"{stem}.h"
        h_path.write_text(code, encoding="utf-8", newline="\n")

        return Artifact(
            name=stem,
            path=str(h_path),
            size_bytes=h_path.stat().st_size,
            method=method,
            format="c99-header",
            extra_files=[],
            est_peak_ram_bytes=None,
            accuracy=None,
        )
