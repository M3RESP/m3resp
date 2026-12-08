"""The functional lung space and the functional impedance of the EIT preprocessing."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from m3resp.core.session import M3Session
from m3resp.data import PixelMask, Signal
from m3resp.eit.processing import functional_impedance, preprocess_eit_recording
from m3resp.eit.roi import amplitude_lungspace, tiv_lungspace, watershed_lungspace

DRAEGER_FILE = Path(__file__).parent / "data" / "draeger_synthetic_draeger_20Hz.bin"
OPTIONS = {"filter_mode": "lowpass", "compute_pixel_tiv": False}


@pytest.fixture(scope="module")
def recording():
    session = M3Session()
    session.load_eit(DRAEGER_FILE, vendor="draeger")
    return session.eit


def _expected_mask(method: str, result: dict, threshold: float) -> PixelMask:
    pixels = result["filtered_eit"]
    breaths = result["breath_intervals"].intervals
    signal = result["filtered_global_impedance"]
    if method == "tiv":
        return tiv_lungspace(pixels, breaths=breaths, threshold=threshold)
    if method == "amplitude":
        return amplitude_lungspace(
            pixels, breaths=breaths, signal=signal, threshold=threshold
        )
    return watershed_lungspace(
        pixels, breaths=breaths, signal=signal, threshold_fraction=threshold
    )


@pytest.mark.parametrize("method", ["tiv", "amplitude", "watershed"])
@pytest.mark.parametrize("threshold", [0.15, 0.3])
def test_the_mask_and_the_functional_impedance_equal_the_functions(
    recording, method, threshold
):
    result = preprocess_eit_recording(
        recording, lung_space=method, lung_space_threshold=threshold, **OPTIONS
    )

    mask = result["lung_space_mask"]
    expected = _expected_mask(method, result, threshold)
    assert isinstance(mask, PixelMask)
    assert mask == expected
    assert mask.name == expected.name
    functional = result["functional_impedance"]
    assert isinstance(functional, Signal)
    expected_signal = functional_impedance(result["filtered_eit"], lung_space=mask)
    np.testing.assert_array_equal(functional.values, expected_signal.values)
    np.testing.assert_array_equal(functional.time, expected_signal.time)


def test_the_method_name_is_read_in_upper_case(recording):
    result = preprocess_eit_recording(recording, lung_space="TIV", **OPTIONS)

    assert result["lung_space_mask"] == _expected_mask("tiv", result, 0.15)


def test_none_gives_no_mask_and_no_functional_impedance(recording):
    result = preprocess_eit_recording(recording, **OPTIONS)

    assert result["lung_space_mask"] is None
    assert result["functional_impedance"] is None


def test_an_unknown_method_raises(recording):
    with pytest.raises(ValueError, match="lung_space must be one of"):
        preprocess_eit_recording(recording, lung_space="geometric", **OPTIONS)


def test_a_lung_space_without_the_breaths_raises(recording):
    with pytest.raises(ValueError, match="the lung space need the breaths"):
        preprocess_eit_recording(
            recording,
            detect_breaths=False,
            compute_continuous_tiv=False,
            compute_eeli=False,
            compute_pixel_tiv=False,
            lung_space="tiv",
        )


def test_the_session_stores_the_mask_and_the_functional_impedance():
    session = M3Session()
    session.load_eit(DRAEGER_FILE, vendor="draeger")

    result = session.preprocess_eit(lung_space="amplitude", **OPTIONS)

    assert list(session.pixel_masks) == [result["lung_space_mask"]]
    assert any(signal is result["functional_impedance"] for signal in session.signals)


def test_the_session_without_a_lung_space_stores_no_mask():
    session = M3Session()
    session.load_eit(DRAEGER_FILE, vendor="draeger")

    session.preprocess_eit(**OPTIONS)

    assert len(session.pixel_masks) == 0
    assert not any(
        signal.channel == "functional_impedance" for signal in session.signals
    )
