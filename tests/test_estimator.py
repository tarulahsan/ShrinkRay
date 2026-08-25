"""Tests for the RAM arena estimator (tensor liveness over TFLite graphs)."""

from __future__ import annotations

from pathlib import Path

import pytest

from shrinkray.core.errors import ModelError
from shrinkray.core.estimator import SAFETY_FACTOR, estimate_peak_ram


def test_peak_ram_matches_hand_computed(tiny_tflite_model: Path) -> None:
    """Fixture net: input[1,10]f32 -> Dense8 -> Dense3 (+softmax).

    Liveness over the main subgraph: the peak occurs at the first
    FULLY_CONNECTED, where input (10*4 B) and hidden (8*4 B) are both live:
    72 bytes. Everything after that is smaller. Expected: int(72 * 1.2) = 86.
    """
    assert estimate_peak_ram(tiny_tflite_model) == int(72 * SAFETY_FACTOR)


def test_estimator_result_is_json_safe_int(tiny_tflite_model: Path) -> None:
    import json

    json.dumps({"est_peak_ram_bytes": estimate_peak_ram(tiny_tflite_model)})


def test_estimator_rejects_non_tflite(tmp_path: Path) -> None:
    junk = tmp_path / "junk.tflite"
    junk.write_bytes(b"definitely not a flatbuffer")
    with pytest.raises(ModelError):
        estimate_peak_ram(junk)
