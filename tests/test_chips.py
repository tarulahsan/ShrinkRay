"""Tests for the chip database and fit verdicts."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from shrinkray.core.chips import Chip, check_fit, get_chip, load_chips
from shrinkray.core.errors import ModelError


def test_builtin_database_has_12_chips() -> None:
    chips = load_chips()
    assert len(chips) == 12


def test_expected_chip_names_present() -> None:
    chips = load_chips()
    for name in (
        "esp32", "esp32s3", "esp32p4", "stm32f407", "stm32h743", "stm32u575",
        "nrf52840", "nrf5340", "rp2040", "rp2350", "nano33ble", "atmega328p",
    ):
        assert name in chips


def test_chip_specs_match_spec() -> None:
    chips = load_chips()
    assert chips["esp32s3"].flash_kb == 8192
    assert chips["esp32s3"].sram_kb == 512
    assert "simd" in chips["esp32s3"].features
    assert chips["atmega328p"].flash_kb == 32
    assert chips["atmega328p"].sram_kb == 2
    assert chips["esp32p4"].clock_mhz == 400


def test_chip_to_dict_roundtrip() -> None:
    chip = load_chips()["rp2040"]
    assert Chip(**chip.to_dict()) == chip


def test_merge_user_chips(tmp_path: Path) -> None:
    extra = tmp_path / "my chips.json"  # path with a space on purpose
    extra.write_text(
        json.dumps(
            {
                "chips": [
                    {"name": "myboard", "flash_kb": 512, "sram_kb": 128, "clock_mhz": 100},
                    {"name": "esp32", "flash_kb": 1, "sram_kb": 1, "clock_mhz": 1},
                ]
            }
        ),
        encoding="utf-8",
    )
    chips = load_chips(extra)
    assert len(chips) == 13
    assert chips["myboard"].flash_kb == 512
    assert chips["esp32"].flash_kb == 1  # user file overrides the built-in


def test_missing_extra_chips_file(tmp_path: Path) -> None:
    with pytest.raises(ModelError):
        load_chips(tmp_path / "nope.json")


def test_malformed_extra_chips_file(tmp_path: Path) -> None:
    bad = tmp_path / "bad.json"
    bad.write_text('{"chips": [{"name": "x"}]}', encoding="utf-8")
    with pytest.raises(ModelError):
        load_chips(bad)


def test_get_chip_case_insensitive() -> None:
    chips = load_chips()
    assert get_chip("ESP32S3", chips).name == "esp32s3"


def test_get_chip_unknown_lists_fix() -> None:
    with pytest.raises(ModelError) as excinfo:
        get_chip("pic16f877", load_chips())
    assert "shrinkray chips" in excinfo.value.suggestion


def test_fit_verdict_thresholds() -> None:
    chip = Chip(name="t", flash_kb=1000, sram_kb=100, clock_mhz=100)
    kb = 1024
    assert check_fit(chip, 900 * kb, 70 * kb).verdict == "FITS"
    assert check_fit(chip, 950 * kb, 70 * kb).verdict == "TIGHT"  # flash 95%
    assert check_fit(chip, 100 * kb, 80 * kb).verdict == "TIGHT"  # ram 80%
    assert check_fit(chip, 1100 * kb, 10 * kb).verdict == "TOO_BIG"  # flash overflow
    assert check_fit(chip, 100 * kb, 95 * kb).verdict == "TOO_BIG"  # ram overflow
    fits = check_fit(chip, 500 * kb, 50 * kb)
    assert fits.flash_pct == pytest.approx(50.0)
    assert fits.ram_pct == pytest.approx(50.0)
    assert fits.to_dict()["verdict"] == "FITS"
