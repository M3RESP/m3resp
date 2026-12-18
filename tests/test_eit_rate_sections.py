"""MDN filter of each section of an EIT recording with its own rates.

The heart rate can change during a recording. ``rate_sections`` gives each
section its own breathing and heart rate; the filtered sections form one
filtered signal of the whole recording.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from m3resp import M3Session
from m3resp.data import Signal
from m3resp.eit.processing import RateSection, preprocess_eit_recording
from m3resp.eit.processing.mdn_filter import mdn_filter
from m3resp.export.session_export import _jsonable

SENTEC_FILE = Path(__file__).parent / "data" / "sentec_healthy_volunteer_1b.zri"

FS = 20.0
BREATHING_HZ = 0.25
#: Heart rate in the first and in the second half of the synthetic recording.
HEART_HZ = (1.0, 1.5)

#: Settings that switch off everything after the filter.
_FILTER_ONLY = {
    "detect_breaths": False,
    "compute_continuous_tiv": False,
    "compute_eeli": False,
    "compute_pixel_tiv": False,
    "include_global_impedance": False,
}


def _recording(seconds: float = 120.0) -> tuple[SimpleNamespace, np.ndarray]:
    """Images of 4 x 4 pixels at 20 Hz; the heart rate steps at half time.

    Returns:
        tuple[SimpleNamespace, numpy.ndarray]: The recording and the breathing
            part of one pixel (the signal without the heart).
    """

    time = np.arange(int(seconds * FS)) / FS
    heart_hz = np.where(time < seconds / 2, *HEART_HZ)
    heart_phase = 2 * np.pi * np.cumsum(heart_hz) / FS
    breathing = np.sin(2 * np.pi * BREATHING_HZ * time)
    values = (breathing + 0.3 * np.sin(heart_phase))[:, None, None] * np.ones((4, 4))
    pixels = Signal(
        values=values + 5.0,
        time=time,
        sample_frequency=FS,
        name="synthetic_pixels",
        modality="eit",
        source="draeger",
    )
    return SimpleNamespace(pixel_impedance=pixels, raw_global_impedance=None), breathing


def _error(filtered: Signal, breathing: np.ndarray, start: float, end: float) -> float:
    """RMS difference of one pixel from the breathing part, from start to end."""

    keep = (filtered.time >= start) & (filtered.time < end)
    difference = filtered.values[keep, 0, 0] - 5.0 - breathing[keep]
    return float(np.sqrt(np.mean(difference**2)))


def test_each_section_is_filtered_with_its_own_heart_rate() -> None:
    recording, breathing = _recording()
    sections = [
        RateSection(0.0, 60.0, heart_rate_hz=HEART_HZ[0]),
        RateSection(60.0, 120.0, heart_rate_hz=HEART_HZ[1]),
    ]
    result = preprocess_eit_recording(
        recording,
        respiratory_rate_hz=BREATHING_HZ,
        heart_rate_hz=HEART_HZ[0],
        rate_sections=sections,
        **_FILTER_ONLY,
    )
    one_rate = preprocess_eit_recording(
        recording,
        respiratory_rate_hz=BREATHING_HZ,
        heart_rate_hz=HEART_HZ[0],
        **_FILTER_ONLY,
    )
    filtered = result["filtered_eit"]
    assert filtered.values.shape == recording.pixel_impedance.values.shape
    np.testing.assert_array_equal(filtered.time, recording.pixel_impedance.time)
    assert filtered.metadata["label"] == "mdn_filtered"
    # Away from the edges, the heart is removed in both halves. With the one
    # rate of the first half, the heart of the second half stays.
    assert _error(filtered, breathing, 10.0, 50.0) < 0.02
    assert _error(filtered, breathing, 70.0, 110.0) < 0.02
    assert _error(one_rate["filtered_eit"], breathing, 70.0, 110.0) > 0.15


def test_the_filter_of_a_section_equals_the_filter_of_its_samples() -> None:
    recording, _ = _recording()
    result = preprocess_eit_recording(
        recording,
        respiratory_rate_hz=BREATHING_HZ,
        heart_rate_hz=HEART_HZ[0],
        rate_sections=[RateSection(60.0, 120.0, heart_rate_hz=HEART_HZ[1])],
        **_FILTER_ONLY,
    )
    pixels = recording.pixel_impedance
    for first, stop, heart in ((0, 1200, HEART_HZ[0]), (1200, 2400, HEART_HZ[1])):
        part = Signal(
            values=pixels.values[first:stop],
            time=pixels.time[first:stop],
            sample_frequency=FS,
        )
        expected = mdn_filter(part, respiratory_rate=BREATHING_HZ, heart_rate=heart)
        np.testing.assert_array_equal(
            result["filtered_eit"].values[first:stop], expected.values
        )


def test_one_section_over_the_whole_recording_equals_no_section() -> None:
    recording, _ = _recording()
    rates = {"respiratory_rate_hz": BREATHING_HZ, "heart_rate_hz": HEART_HZ[0]}
    with_section = preprocess_eit_recording(
        recording,
        rate_sections=[RateSection(0.0, 120.0, **rates)],
        compute_rates=False,
        **_FILTER_ONLY,
    )
    without = preprocess_eit_recording(recording, **rates, **_FILTER_ONLY)
    np.testing.assert_array_equal(
        with_section["filtered_eit"].values, without["filtered_eit"].values
    )
    # Both rates of the only section are given, so no rate is measured.
    assert with_section["rate_detector"] is None
    assert with_section["heart_rate_hz"] is None


def test_the_result_lists_every_filtered_part_with_its_rates() -> None:
    recording, _ = _recording()
    result = preprocess_eit_recording(
        recording,
        respiratory_rate_hz=BREATHING_HZ,
        rate_sections=[{"start": 30.0, "end": 60.0, "heart_rate_hz": 1.0}],
        **_FILTER_ONLY,
    )
    parts = result["rate_sections"]
    assert [(part["start"], part["end"]) for part in parts] == [
        (0.0, 30.0),
        (30.0, 60.0),
        (60.0, 120.0),
    ]
    assert parts[1]["heart_rate_hz"] == 1.0
    assert parts[1]["rate_sources"] == {
        "respiratory_rate_hz": "given",
        "heart_rate_hz": "section",
    }
    # Outside the section, the heart rate is that of the whole recording.
    assert parts[0]["heart_rate_hz"] == result["heart_rate_hz"]
    assert parts[0]["rate_sources"]["heart_rate_hz"] == "measured"
    assert len(result["filter_captures"]["sections"]) == 3


def test_without_sections_the_result_has_no_sections() -> None:
    recording, _ = _recording()
    result = preprocess_eit_recording(recording, filter_mode="none", **_FILTER_ONLY)
    assert result["rate_sections"] is None


@pytest.mark.parametrize(
    ("sections", "message"),
    [
        ([], "rate_sections is empty"),
        (
            [RateSection(0.0, 60.0), RateSection(50.0, 120.0)],
            "must be in time order and must not overlap",
        ),
        (
            [RateSection(60.0, 120.0), RateSection(0.0, 60.0)],
            "must be in time order and must not overlap",
        ),
        ([RateSection(500.0, 600.0)], "holds no sample of the recording"),
        ([{"start": 0.0, "end": 60.0, "heart": 1.0}], "unknown \\['heart'\\]"),
        ([{"end": 60.0}], "missing \\['start'\\]"),
        ([RateSection(0.0, 0.5, heart_rate_hz=1.0)], "The MDN filter of the part"),
    ],
)
def test_wrong_sections_are_refused(sections: list, message: str) -> None:
    recording, _ = _recording()
    with pytest.raises(ValueError, match=message):
        preprocess_eit_recording(
            recording,
            respiratory_rate_hz=BREATHING_HZ,
            heart_rate_hz=HEART_HZ[0],
            rate_sections=sections,
            **_FILTER_ONLY,
        )


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        ({"start": 10.0, "end": 10.0}, "must be before its end"),
        ({"start": float("nan"), "end": 10.0}, "must be a finite time"),
        ({"start": 0.0, "end": 10.0, "heart_rate_hz": 0.0}, "above 0"),
    ],
)
def test_a_wrong_section_is_refused(arguments: dict, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        RateSection(**arguments)


def test_sections_need_the_mdn_filter() -> None:
    recording, _ = _recording()
    with pytest.raises(ValueError, match="use it with filter_mode='mdn'"):
        preprocess_eit_recording(
            recording,
            filter_mode="lowpass",
            rate_sections=[RateSection(0.0, 60.0, heart_rate_hz=1.0)],
            **_FILTER_ONLY,
        )


def test_the_session_finds_the_breaths_over_the_joined_sections() -> None:
    session = M3Session()
    session.load_eit(SENTEC_FILE, vendor="sentec")
    session.skip_synchronization()
    whole = session.preprocess_eit(variant="whole")
    time = session.eit.pixel_impedance.time
    middle = float(time[0]) + 40.0
    sections = [
        RateSection(float(time[0]), middle, heart_rate_hz=whole["heart_rate_hz"]),
        RateSection(
            middle, float(time[-1]) + 1.0, heart_rate_hz=whole["heart_rate_hz"]
        ),
    ]
    result = session.preprocess_eit(rate_sections=sections)
    assert len(result["filtered_eit"].time) == len(time)
    assert len(result["breath_intervals"]) == len(whole["breath_intervals"])
    record = session.provenance[-1]
    assert record.action == "preprocess_eit"
    assert record.parameters["rate_sections"] == sections
    # The export writes each section as a dict of its fields.
    assert _jsonable(record.parameters["rate_sections"])[1] == {
        "start": middle,
        "end": float(time[-1]) + 1.0,
        "respiratory_rate_hz": None,
        "heart_rate_hz": whole["heart_rate_hz"],
    }


def test_a_section_without_a_rate_of_its_own_needs_the_measured_rate() -> None:
    recording, _ = _recording()
    result = preprocess_eit_recording(
        recording,
        rate_sections=[
            RateSection(0.0, 60.0, BREATHING_HZ, HEART_HZ[0]),
            RateSection(60.0, 120.0, heart_rate_hz=HEART_HZ[1]),
        ],
        compute_rates=False,
        **_FILTER_ONLY,
    )
    assert result["rate_detector"] is not None
    second = result["rate_sections"][1]
    assert second["respiratory_rate_hz"] == result["respiratory_rate_hz"]
    assert second["rate_sources"] == {
        "respiratory_rate_hz": "measured",
        "heart_rate_hz": "section",
    }


def test_a_short_time_range_between_two_sections_is_refused() -> None:
    recording, _ = _recording()
    with pytest.raises(ValueError, match="from 60.0 s to 60.5 s \\(10 samples\\)"):
        preprocess_eit_recording(
            recording,
            respiratory_rate_hz=BREATHING_HZ,
            heart_rate_hz=HEART_HZ[0],
            rate_sections=[RateSection(0.0, 60.0), RateSection(60.5, 120.0)],
            **_FILTER_ONLY,
        )


def test_an_empty_recording_is_refused() -> None:
    recording, _ = _recording(seconds=0.0)
    with pytest.raises(ValueError, match="one or more samples"):
        preprocess_eit_recording(
            recording,
            respiratory_rate_hz=BREATHING_HZ,
            heart_rate_hz=HEART_HZ[0],
            rate_sections=[RateSection(0.0, 60.0)],
            **_FILTER_ONLY,
        )
