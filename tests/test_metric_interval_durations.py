"""The statistics of interval durations of ``metric.interval_durations``."""

import math
from types import SimpleNamespace

import numpy as np
import pytest

from m3resp.data.events import BreathEvent, Interval
from m3resp.workflows.steps.metrics import interval_durations

# Durations 2 s, 4 s and 6 s: mean 4 s, population std sqrt(8/3) s.
DURATIONS = (2.0, 4.0, 6.0)
STARTS = (0.0, 10.0, 20.0)
EXPECTED_MEAN = 4.0
EXPECTED_STD = float(np.sqrt(8.0 / 3.0))
# Linear interpolation between the sorted durations 2, 4 and 6 s.
EXPECTED_PERCENTILES = {"p05": 2.2, "q1": 3.0, "median": 4.0, "q3": 5.0, "p95": 5.8}


def _check(result: dict) -> None:
    assert result["n"] == len(DURATIONS)
    assert result["mean"] == pytest.approx(EXPECTED_MEAN, abs=1e-12)
    assert result["std"] == pytest.approx(EXPECTED_STD, abs=1e-12)
    assert result["cv"] == pytest.approx(EXPECTED_STD / EXPECTED_MEAN, abs=1e-12)
    for name, expected in EXPECTED_PERCENTILES.items():
        assert result[name] == pytest.approx(expected, abs=1e-12), name


def test_durations_of_m3resp_intervals():
    intervals = [
        Interval("ventilator", start, start + duration, name="breath")
        for start, duration in zip(STARTS, DURATIONS, strict=True)
    ]
    _check(interval_durations(SimpleNamespace(intervals=intervals)))


def test_durations_of_breath_events():
    breaths = [
        BreathEvent(
            "eit",
            start,
            start + duration,
            extremum_time=start + duration / 2,
        )
        for start, duration in zip(STARTS, DURATIONS, strict=True)
    ]
    _check(interval_durations(SimpleNamespace(intervals=breaths)))


def test_durations_of_start_end_pairs():
    pairs = [
        (start, start + duration)
        for start, duration in zip(STARTS, DURATIONS, strict=True)
    ]
    _check(interval_durations(SimpleNamespace(intervals=pairs)))


def test_three_times_per_interval_raise_an_error():
    # (start, middle, end) is no (start, end) pair: middle - start would be
    # the inspiration time, not the breath duration.
    triples = [(0.0, 1.0, 2.0), (10.0, 12.0, 14.0)]
    with pytest.raises(ValueError, match=r"\(start, end\) pair"):
        interval_durations(SimpleNamespace(intervals=triples))


def test_a_single_number_raises_an_error():
    with pytest.raises(ValueError, match=r"\(start, end\) pair"):
        interval_durations(SimpleNamespace(intervals=[3.0, 4.0]))


def test_a_pair_that_ends_before_it_starts_raises_an_error():
    with pytest.raises(ValueError, match="must not be before start"):
        interval_durations(SimpleNamespace(intervals=[(0.0, 2.0), (5.0, 4.0)]))


def test_the_median_and_percentiles_of_skewed_durations():
    # Nine breaths of 3 s and one of 13 s: the mean moves, the median does not.
    durations = [3.0] * 9 + [13.0]
    pairs = [(10.0 * index, 10.0 * index + d) for index, d in enumerate(durations)]

    result = interval_durations(SimpleNamespace(intervals=pairs))

    assert result["mean"] == pytest.approx(4.0)
    assert result["median"] == pytest.approx(3.0)
    assert result["q3"] == pytest.approx(3.0)
    assert result["p95"] == pytest.approx(8.5)
    assert result["n"] == 10


def test_no_intervals_give_nan_and_zero():
    result = interval_durations(SimpleNamespace(intervals=[]))

    assert result["n"] == 0
    for name in ("cv", "mean", "std", "median", "p05", "q1", "q3", "p95"):
        assert math.isnan(result[name]), name


def test_breaths_without_duration_give_a_cv_of_nan():
    breaths = [
        BreathEvent("emg", start, start, extremum_time=start) for start in STARTS
    ]

    result = interval_durations(SimpleNamespace(intervals=breaths))

    assert math.isnan(result["cv"])
    assert result["mean"] == 0.0
    assert result["std"] == 0.0
    assert result["n"] == len(STARTS)
