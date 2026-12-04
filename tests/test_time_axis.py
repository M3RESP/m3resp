"""Checks of a time axis: increasing times, even steps, gaps, sample frequency."""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from m3resp.data import Signal
from m3resp.data.time_axis import (
    check_loaded_time_axis,
    describe_time_axis,
    estimate_sample_frequency,
    warn_for_uneven_time_axis,
)
from m3resp.eit.processing import butterworth_filter_pixels

FS = 20.0


def _time(n: int = 100) -> np.ndarray:
    return np.arange(n) / FS


def _with_gap(time: np.ndarray, at: int, seconds: float) -> np.ndarray:
    shifted = time.copy()
    shifted[at:] += seconds
    return shifted


def test_an_even_time_axis_passes_without_a_warning() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        report = check_loaded_time_axis(_time(), FS, name="file.bin")

    assert report.is_even
    assert report.median_step == pytest.approx(1 / FS)


def test_times_that_do_not_increase_raise() -> None:
    time = _time()
    time[10] = time[9]

    with pytest.raises(ValueError, match="does not increase from sample to sample"):
        check_loaded_time_axis(time, FS, name="file.bin")


@pytest.mark.parametrize(("error", "warns"), [(0.0005, False), (0.002, True)])
def test_a_step_is_uneven_above_one_in_a_thousand(error: float, warns: bool) -> None:
    time = _time()
    time[50:] += error / FS

    if warns:
        with pytest.warns(UserWarning, match="is not even: 1 uneven steps"):
            report = check_loaded_time_axis(time, FS, name="file.bin")
        assert report.uneven_steps == 1
    else:
        assert check_loaded_time_axis(time, FS, name="file.bin").is_even


@pytest.mark.parametrize(
    ("sample_frequency", "raises"), [(20.01, False), (20.05, True)]
)
def test_the_sample_frequency_must_match_the_time_within_one_in_a_thousand(
    sample_frequency: float, raises: bool
) -> None:
    if raises:
        with pytest.raises(ValueError, match="does not match its time axis"):
            check_loaded_time_axis(_time(), sample_frequency, name="file.bin")
    else:
        check_loaded_time_axis(_time(), sample_frequency, name="file.bin")


def test_many_late_frames_load_with_the_estimated_sample_frequency() -> None:
    # One step in 20 is 30 % long: the mean step is 1.5 % longer than the
    # median step.
    steps = np.full(400, 1 / FS)
    steps[::20] *= 1.3
    time = np.concatenate([[0.0], np.cumsum(steps)])
    sample_frequency = estimate_sample_frequency(time, name="file.bin")

    for frequency in (sample_frequency, FS):
        with pytest.warns(UserWarning, match="20 uneven steps"):
            check_loaded_time_axis(time, frequency, name="file.bin")
    assert sample_frequency == 19.7044
    with pytest.raises(ValueError, match="differs from both"):
        check_loaded_time_axis(time, 19.5, name="file.bin")


def test_a_gap_at_load_gives_a_warning_with_its_place_and_length() -> None:
    time = _with_gap(_time(), at=40, seconds=3.0)

    with pytest.warns(UserWarning) as record:
        report = check_loaded_time_axis(time, FS, name="file.bin")

    expected = (
        "The time axis of file.bin has a gap of 3.000 s after 1.950 s. Filters "
        "and rate estimates treat the samples as evenly spaced; cut the "
        "recording around the gaps with slice_eit or eit.slice_recording."
    )
    assert [str(w.message) for w in record] == [expected]
    assert report.gaps == [(pytest.approx(1.95), pytest.approx(3.0))]


def test_one_lost_frame_is_a_gap() -> None:
    time = np.delete(_time(), 30)

    report = describe_time_axis(time)

    assert report.gaps == [(pytest.approx(1.45), pytest.approx(0.05))]
    assert report.uneven_steps == 0


def test_several_gaps_name_the_first_one() -> None:
    time = _with_gap(_with_gap(_time(), at=20, seconds=1.0), at=60, seconds=2.0)

    with pytest.warns(
        UserWarning, match=r"2 gaps \(the first: 1\.000 s after 0\.950 s\)"
    ):
        check_loaded_time_axis(time, FS, name="file.bin")


def test_fewer_than_two_samples_are_not_checked() -> None:
    assert np.isnan(check_loaded_time_axis([1.0], FS, name="file.bin").median_step)


@pytest.mark.parametrize(
    ("time", "expected"),
    [
        (_time(), 20.0),
        # Whole microseconds of a 50.8626272 Hz clock: steps of 19,660 and
        # 19,661 microseconds.
        (np.floor(np.arange(5000) * 1e6 / 50.8626272) / 1e6, 50.8626),
    ],
)
def test_the_sample_frequency_is_one_over_the_mean_step(
    time: np.ndarray, expected: float
) -> None:
    assert estimate_sample_frequency(time, name="file.bin") == expected


def test_a_gap_does_not_change_the_estimated_sample_frequency() -> None:
    time = _with_gap(_time(), at=40, seconds=3.0)

    assert estimate_sample_frequency(time, name="file.bin") == FS


def test_one_sample_gives_no_estimated_sample_frequency() -> None:
    with pytest.raises(ValueError, match="file.bin has 1 sample"):
        estimate_sample_frequency([1.0], name="file.bin")


def test_a_step_before_a_filter_warns_once_for_gaps_and_uneven_steps() -> None:
    time = _with_gap(_time(), at=40, seconds=3.0)
    time[70:] += 0.01 / FS

    with pytest.warns(UserWarning) as record:
        warn_for_uneven_time_axis(time, function="my_filter")

    expected = (
        "my_filter: the time axis has a gap of 3.000 s after 1.950 s and 1 "
        "uneven steps (up to 1.00% from the median step). This step treats the "
        "samples as evenly spaced, so the result near these places can be wrong."
    )
    assert [str(w.message) for w in record] == [expected]


def test_an_even_time_axis_gives_no_warning_before_a_filter() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        warn_for_uneven_time_axis(_time(), function="my_filter")


def test_the_eit_butterworth_filter_warns_for_a_gap() -> None:
    time = _with_gap(_time(200), at=100, seconds=5.0)
    pixels = Signal(
        values=np.random.default_rng(0).normal(size=(200, 2, 2)),
        time=time,
        sample_frequency=FS,
        name="pixels",
        modality="eit",
        category="impedance",
    )

    with pytest.warns(UserWarning, match="butterworth_filter_pixels: the time axis"):
        butterworth_filter_pixels(
            pixels, mode="lowpass", cutoff_frequency=1.0, order=4, operation="test"
        )
