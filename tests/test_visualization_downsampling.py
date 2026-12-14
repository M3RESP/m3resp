"""Tests of the min-max downsampling for signal plots."""

from __future__ import annotations

import numpy as np
import pytest

from m3resp.visualization import downsample_min_max


def test_short_range_returns_all_samples():
    time = np.arange(10) / 10.0
    values = np.arange(10, dtype=float)

    points = downsample_min_max(time, values, width=5)

    assert points.downsampled is False
    np.testing.assert_array_equal(points.time, time)
    np.testing.assert_array_equal(points.values, values)


def test_each_group_keeps_its_smallest_and_largest_value_in_time_order():
    time = np.arange(12, dtype=float)
    values = np.array([3, 9, 1, 5, 0, 2, 7, 4, 8, 6, 11, 10], dtype=float)

    # 12 samples, width 2 -> 2 groups of 6 samples.
    points = downsample_min_max(time, values, width=2)

    assert points.downsampled is True
    np.testing.assert_array_equal(points.time, [1.0, 4.0, 7.0, 10.0])
    np.testing.assert_array_equal(points.values, [9.0, 0.0, 4.0, 11.0])


def test_a_single_spike_stays_visible():
    sample_frequency = 2048.0
    time = np.arange(60 * 2048) / sample_frequency
    values = np.zeros_like(time)
    values[54_321] = 250.0
    values[98_765] = -125.0

    points = downsample_min_max(time, values, width=800)

    assert points.time.size <= 1600
    assert points.values.max() == 250.0
    assert points.values.min() == -125.0
    assert time[54_321] in points.time
    assert time[98_765] in points.time


def test_last_group_can_be_shorter():
    time = np.arange(11, dtype=float)
    values = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, -1], dtype=float)

    # 11 samples, width 2 -> groups of 6 and 5 samples.
    points = downsample_min_max(time, values, width=2)

    np.testing.assert_array_equal(points.time, [0.0, 5.0, 9.0, 10.0])
    np.testing.assert_array_equal(points.values, [0.0, 5.0, 9.0, -1.0])


def test_time_range_selects_the_samples_inside_it():
    time = np.arange(100) / 10.0
    values = time * 2.0

    points = downsample_min_max(time, values, width=50, start=2.0, end=3.0)

    assert points.downsampled is False
    np.testing.assert_allclose(points.time, np.arange(20, 31) / 10.0)
    np.testing.assert_allclose(points.values, points.time * 2.0)


def test_range_without_samples_gives_empty_arrays():
    time = np.arange(10, dtype=float)

    points = downsample_min_max(time, time, width=5, start=20.0, end=30.0)

    assert points.time.size == 0
    assert points.values.size == 0


def test_nan_values_are_skipped_and_a_nan_group_gives_a_gap():
    time = np.arange(12, dtype=float)
    values = np.array([np.nan, 4, 1, np.nan, 2, 3] + [np.nan] * 6, dtype=float)

    points = downsample_min_max(time, values, width=2)

    np.testing.assert_array_equal(points.time, [1.0, 2.0, 6.0, 6.0])
    np.testing.assert_array_equal(points.values[:2], [4.0, 1.0])
    assert np.isnan(points.values[2:]).all()


def test_input_arrays_stay_the_same():
    time = np.arange(1000, dtype=float)
    values = np.where(np.arange(1000) % 7 == 0, np.nan, 1.0)
    values_before = values.copy()

    downsample_min_max(time, values, width=10)

    np.testing.assert_array_equal(values, values_before)


def test_thirty_minutes_of_emg_reduce_to_two_points_per_column():
    sample_frequency = 2048.0
    time = np.arange(int(30 * 60 * sample_frequency)) / sample_frequency
    values = np.random.default_rng(7).normal(0.0, 5.0, time.size)

    points = downsample_min_max(time, values, width=1500)

    assert points.time.size == 3000
    assert np.all(np.diff(points.time) >= 0)
    assert points.values.max() == values.max()
    assert points.values.min() == values.min()


@pytest.mark.parametrize(
    ("time", "values", "width", "start", "end", "message"),
    [
        (np.zeros((2, 2)), np.zeros((2, 2)), 10, None, None, "one-dimensional"),
        (np.arange(5.0), np.arange(4.0), 10, None, None, "same length"),
        (np.arange(5.0), np.arange(5.0), 0, None, None, "at least 1"),
        (np.arange(5.0), np.arange(5.0), 10, 3.0, 1.0, "before it starts"),
        (np.array([0.0, 2.0, 1.0]), np.zeros(3), 10, None, None, "increasing"),
    ],
)
def test_invalid_input_raises(time, values, width, start, end, message):
    with pytest.raises(ValueError, match=message):
        downsample_min_max(time, values, width=width, start=start, end=end)
