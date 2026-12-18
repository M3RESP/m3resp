"""Breathing and heart rates given to the EIT preprocessing.

A short part of a recording gives unreliable rates, so the preprocessing
takes the rates of the whole recording as ``respiratory_rate_hz`` and
``heart_rate_hz``.
"""

from __future__ import annotations

import warnings
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from m3resp import M3Session, RecordingSequence
from m3resp.core.exceptions import ShortDataWarning
from m3resp.data import Signal
from m3resp.eit.processing import preprocess_eit_recording
from m3resp.eit.processing.mdn_filter import mdn_filter

SENTEC_FILE = Path(__file__).parent / "data" / "sentec_healthy_volunteer_1b.zri"

#: Settings that switch off everything after the filter.
_RATES_ONLY = {
    "detect_breaths": False,
    "compute_continuous_tiv": False,
    "compute_eeli": False,
    "compute_pixel_tiv": False,
    "include_global_impedance": False,
}


def _pixels(seconds: float = 60.0) -> Signal:
    """Images of 8 x 8 pixels at 20 Hz: breathing at 0.25 Hz, heart at 1.2 Hz."""

    fs = 20.0
    time = np.arange(int(seconds * fs)) / fs
    weights = np.ones((8, 8))
    weights[:2] = 0.05
    rng = np.random.default_rng(3)
    values = (
        np.sin(2 * np.pi * 0.25 * time)[:, None, None] * weights
        + 0.2 * np.sin(2 * np.pi * 1.2 * time)[:, None, None]
        + 0.01 * rng.standard_normal((len(time), 8, 8))
        + 5.0
    )
    return Signal(
        values=values,
        time=time,
        sample_frequency=fs,
        name="synthetic_pixels",
        modality="eit",
        source="draeger",
    )


def _recording(seconds: float = 60.0) -> SimpleNamespace:
    return SimpleNamespace(pixel_impedance=_pixels(seconds), raw_global_impedance=None)


def test_two_given_rates_are_used_and_no_rate_is_measured() -> None:
    # 15 s is shorter than the 30 s Welch window: a measurement would warn.
    with warnings.catch_warnings():
        warnings.simplefilter("error", ShortDataWarning)
        result = preprocess_eit_recording(
            _recording(seconds=15.0),
            respiratory_rate_hz=0.25,
            heart_rate_hz=1.2,
            filter_mode="mdn",
            **_RATES_ONLY,
        )
    assert result["respiratory_rate_hz"] == 0.25
    assert result["heart_rate_hz"] == 1.2
    assert result["rate_sources"] == {
        "respiratory_rate_hz": "given",
        "heart_rate_hz": "given",
    }
    assert result["rate_detector"] is None
    assert result["rate_captures"] == {}


def test_the_mdn_filter_uses_the_given_rates() -> None:
    recording = _recording()
    result = preprocess_eit_recording(
        recording,
        respiratory_rate_hz=0.3,
        heart_rate_hz=1.1,
        filter_mode="mdn",
        **_RATES_ONLY,
    )
    expected = mdn_filter(
        recording.pixel_impedance, respiratory_rate=0.3, heart_rate=1.1
    )
    np.testing.assert_array_equal(result["filtered_eit"].values, expected.values)


def test_a_rate_that_is_not_given_is_measured() -> None:
    result = preprocess_eit_recording(
        _recording(), heart_rate_hz=1.0, filter_mode="none", **_RATES_ONLY
    )
    assert result["heart_rate_hz"] == 1.0
    assert result["respiratory_rate_hz"] == pytest.approx(0.25, abs=1 / 60)
    assert result["rate_sources"] == {
        "respiratory_rate_hz": "measured",
        "heart_rate_hz": "given",
    }
    assert result["rate_detector"] is not None


def test_without_given_rates_both_are_measured() -> None:
    result = preprocess_eit_recording(_recording(), filter_mode="none", **_RATES_ONLY)
    assert result["rate_sources"] == {
        "respiratory_rate_hz": "measured",
        "heart_rate_hz": "measured",
    }


def test_without_rates_and_without_mdn_no_source_is_stored() -> None:
    result = preprocess_eit_recording(
        _recording(), filter_mode="none", compute_rates=False, **_RATES_ONLY
    )
    assert result["rate_sources"] == {
        "respiratory_rate_hz": None,
        "heart_rate_hz": None,
    }
    assert result["respiratory_rate_hz"] is None


@pytest.mark.parametrize("value", [0.0, -1.0, float("nan"), float("inf")])
@pytest.mark.parametrize("name", ["respiratory_rate_hz", "heart_rate_hz"])
def test_a_given_rate_must_be_a_finite_number_above_zero(
    name: str, value: float
) -> None:
    with pytest.raises(ValueError, match=f"{name} must be a finite number above 0"):
        preprocess_eit_recording(
            _recording(), filter_mode="none", **{name: value}, **_RATES_ONLY
        )


def test_a_short_part_takes_the_rates_of_the_whole_recording() -> None:
    session = M3Session()
    session.load_eit(SENTEC_FILE, vendor="sentec")
    session.skip_synchronization()
    whole = session.preprocess_eit()
    start = float(session.eit.pixel_impedance.time[0]) + 20.0
    sequence = RecordingSequence(
        name="20 s",
        windows=((start, start + 20.0),),
        modalities=("eit",),
        clock="own",
        start_times=dict(session.clock.start_times),
        sync_methods=dict(session.clock.sync_methods),
    )
    part = session.cut_sequence(sequence)
    result = part.preprocess_eit(
        respiratory_rate_hz=whole["respiratory_rate_hz"],
        heart_rate_hz=whole["heart_rate_hz"],
    )
    assert result["heart_rate_hz"] == whole["heart_rate_hz"]
    assert result["respiratory_rate_hz"] == whole["respiratory_rate_hz"]
    record = part.provenance[-1]
    assert record.action == "preprocess_eit"
    assert record.parameters["heart_rate_hz"] == whole["heart_rate_hz"]
