"""Chip database: loading, merging user chips, and fit verdicts.

The built-in database ships as ``shrinkray/data/chips.json``. Users can merge
extra chips from their own JSON file (same schema) via ``--chips extra.json``.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from shrinkray.core.errors import ModelError

_BUILTIN_CHIPS_PATH = Path(__file__).resolve().parent.parent / "data" / "chips.json"

# Fit thresholds (fraction of chip capacity).
_FITS_FLASH, _FITS_RAM = 0.90, 0.70
_TIGHT_FLASH, _TIGHT_RAM = 1.00, 0.90


@dataclass
class Chip:
    """A target microcontroller.

    Args:
        name: Short identifier used with ``--target`` (e.g. ``esp32s3``).
        flash_kb: Usable flash for the model artifact, in KiB.
        sram_kb: Usable SRAM for tensors/arena, in KiB.
        clock_mhz: CPU clock in MHz.
        features: Hardware capability flags (e.g. ``dsp``, ``simd``).
        runtime: Preferred inference runtime (litert-m / cmsis-nn / esp-dl / emlearn).
    """

    name: str
    flash_kb: int
    sram_kb: int
    clock_mhz: int
    features: list[str] = field(default_factory=list)
    runtime: str = "litert-m"

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dict of this chip."""
        return asdict(self)


@dataclass
class FitVerdict:
    """Result of checking an artifact against a chip.

    ``verdict`` is one of ``FITS``, ``TIGHT``, or ``TOO_BIG``:
    FITS if flash <= 90% and RAM <= 70% of the chip, TIGHT if flash <= 100%
    and RAM <= 90%, otherwise TOO_BIG.
    """

    chip: str
    flash_bytes: int
    flash_capacity_bytes: int
    ram_bytes: int
    ram_capacity_bytes: int
    flash_pct: float
    ram_pct: float
    verdict: str

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dict of this verdict."""
        return asdict(self)


def _parse_chip(raw: dict[str, Any], source: Path) -> Chip:
    """Validate one chip entry from JSON and build a :class:`Chip`.

    Args:
        raw: Decoded JSON object for a single chip.
        source: File it came from (for error messages).

    Raises:
        ModelError: If required fields are missing or have the wrong types.
    """
    required = {"name": str, "flash_kb": int, "sram_kb": int, "clock_mhz": int}
    for key, kind in required.items():
        if key not in raw:
            raise ModelError(
                f"Chip entry in {source.name} is missing '{key}'.",
                suggestion="Each chip needs name, flash_kb, sram_kb, and clock_mhz.",
            )
        if not isinstance(raw[key], kind) or isinstance(raw[key], bool):
            raise ModelError(
                f"Chip '{raw.get('name', '?')}' in {source.name}: '{key}' must be a {kind.__name__}.",
                suggestion="Fix the JSON and try again.",
            )
    features = raw.get("features", [])
    if not isinstance(features, list) or not all(isinstance(f, str) for f in features):
        raise ModelError(
            f"Chip '{raw['name']}' in {source.name}: 'features' must be a list of strings.",
            suggestion='Example: "features": ["dsp"].',
        )
    return Chip(
        name=raw["name"],
        flash_kb=raw["flash_kb"],
        sram_kb=raw["sram_kb"],
        clock_mhz=raw["clock_mhz"],
        features=list(features),
        runtime=str(raw.get("runtime", "litert-m")),
    )


def _read_chip_file(path: Path) -> dict[str, Chip]:
    """Read one chips JSON file into a name -> Chip mapping.

    Args:
        path: Path to a JSON file shaped like ``{"chips": [...]}``.

    Raises:
        ModelError: If the file is missing or not valid chip JSON.
    """
    if not path.is_file():
        raise ModelError(
            f"Chip file not found: {path}",
            suggestion="Check the path you passed to --chips.",
        )
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ModelError(
            f"Could not read chip file {path.name}: {exc}",
            suggestion='Expected JSON shaped like {"chips": [{"name": ..., ...}]}.',
        ) from exc
    entries = data.get("chips") if isinstance(data, dict) else None
    if not isinstance(entries, list):
        raise ModelError(
            f"Chip file {path.name} has no 'chips' list.",
            suggestion='Expected JSON shaped like {"chips": [{"name": ..., ...}]}.',
        )
    return {chip.name: chip for chip in (_parse_chip(e, path) for e in entries)}


def load_chips(extra: Path | None = None) -> dict[str, Chip]:
    """Load the built-in chip database, optionally merged with a user file.

    User chips override built-ins on name collision.

    Args:
        extra: Optional path to a user chips JSON file.

    Returns:
        Mapping of chip name to :class:`Chip`, sorted by name.
    """
    chips = _read_chip_file(_BUILTIN_CHIPS_PATH)
    if extra is not None:
        chips.update(_read_chip_file(Path(extra)))
    return dict(sorted(chips.items()))


def get_chip(name: str, chips: dict[str, Chip]) -> Chip:
    """Look up a chip by name with a friendly error listing valid names.

    Args:
        name: Chip identifier (case-insensitive).
        chips: Database as returned by :func:`load_chips`.

    Raises:
        ModelError: If the name is unknown.
    """
    chip = chips.get(name.lower())
    if chip is None:
        raise ModelError(
            f"Unknown chip: '{name}'.",
            suggestion="Run `shrinkray chips` to see valid names, or pass --chips your_chips.json.",
        )
    return chip


def check_fit(chip: Chip, flash_bytes: int, ram_bytes: int) -> FitVerdict:
    """Check whether an artifact fits a chip and classify the verdict.

    Args:
        chip: Target chip.
        flash_bytes: Actual artifact size in bytes.
        ram_bytes: Estimated peak RAM in bytes.

    Returns:
        A :class:`FitVerdict` with usage percentages and FITS/TIGHT/TOO_BIG.
    """
    flash_cap = chip.flash_kb * 1024
    ram_cap = chip.sram_kb * 1024
    flash_pct = 100.0 * flash_bytes / flash_cap if flash_cap else float("inf")
    ram_pct = 100.0 * ram_bytes / ram_cap if ram_cap else float("inf")
    if flash_bytes <= _FITS_FLASH * flash_cap and ram_bytes <= _FITS_RAM * ram_cap:
        verdict = "FITS"
    elif flash_bytes <= _TIGHT_FLASH * flash_cap and ram_bytes <= _TIGHT_RAM * ram_cap:
        verdict = "TIGHT"
    else:
        verdict = "TOO_BIG"
    return FitVerdict(
        chip=chip.name,
        flash_bytes=flash_bytes,
        flash_capacity_bytes=flash_cap,
        ram_bytes=ram_bytes,
        ram_capacity_bytes=ram_cap,
        flash_pct=round(flash_pct, 1),
        ram_pct=round(ram_pct, 1),
        verdict=verdict,
    )
