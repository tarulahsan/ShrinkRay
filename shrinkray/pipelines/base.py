"""Pipeline plugin contract.

Every converter is a :class:`Pipeline`: the CLI discovers pipelines from the
registry (:func:`shrinkray.pipelines.get_pipelines`) and never imports a
concrete pipeline directly. Adding a new pipeline means: write the class,
append it to the registry — the CLI does not change.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class Artifact:
    """One converted output variant.

    Args:
        name: Variant label, e.g. ``model_int8``.
        path: Primary artifact file (what gets flashed / compiled).
        size_bytes: Primary artifact size on disk — this is the flash cost.
        method: Conversion method used (int8 / int16 / float / inline).
        format: Artifact kind, e.g. ``tflite+c-array`` or ``c99-header``.
        extra_files: Secondary generated files (C array, headers, ...).
        est_peak_ram_bytes: Estimated peak RAM, or None if not estimable.
        accuracy: Accuracy-delta metrics vs. the original model
            (``max_abs_error``, ``top1_agreement_pct``), or None if no
            calibration data was given.
    """

    name: str
    path: str
    size_bytes: int
    method: str
    format: str
    extra_files: list[str] = field(default_factory=list)
    est_peak_ram_bytes: int | None = None
    accuracy: dict[str, float] | None = None

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dict of this artifact."""
        return asdict(self)


class Pipeline(ABC):
    """Abstract conversion pipeline.

    Attributes:
        name: Human-readable pipeline name for logs and errors.
        methods: Conversion methods this pipeline accepts.
    """

    name: str = "abstract"
    methods: tuple[str, ...] = ()

    @abstractmethod
    def can_handle(self, model_path: Path) -> bool:
        """Return True if this pipeline knows how to convert ``model_path``."""

    @abstractmethod
    def convert(
        self,
        model_path: Path,
        *,
        method: str,
        data: Path | None,
        out_dir: Path,
    ) -> Artifact:
        """Convert ``model_path`` and return the resulting :class:`Artifact`.

        Args:
            model_path: Input model file.
            method: One of ``self.methods``.
            data: Optional calibration data (.npy) for quantization/accuracy.
            out_dir: Directory for generated files (created if needed).

        Raises:
            shrinkray.core.errors.ShrinkRayError: On any conversion failure,
                re-raised with a friendly message and suggested fix.
        """
