"""Per-breath EMG features (`m3resp.processing.metrics`)."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.signal import square

from m3resp.processing.metrics import (
    amplitude_at_peaks,
    area_under_baseline,
    pseudo_slope,
    respiratory_rate_from_indices,
    time_to_peak,
    window_integral,
)

pytestmark = pytest.mark.emg

FS = 2048
#: Peaks, starts and ends of three 2.5-second blocks, one every 5 seconds.
PEAK_INDICES = [(5 // 2 + x * 5) * FS for x in range(3)]
START_INDICES = [(5 + x * 5 * 4) * FS // 4 for x in range(3)]
END_INDICES = [(15 + x * 5 * 4) * FS // 4 - 1 for x in range(3)]


@pytest.fixture(scope="module")
def block_signal() -> np.ndarray:
    """Fifteen seconds of 3-high blocks: 2.5 s on, 2.5 s off."""
    t = np.arange(15 * FS) / FS
    return np.clip(3 * square((t - 1.25) / 5 * 2 * np.pi, duty=0.5), 0, None)


@pytest.fixture(scope="module")
def unit_baseline(block_signal) -> np.ndarray:
    """A constant baseline of 1."""
    return np.ones(block_signal.shape)


class TestBreathShape:
    """Time-to-peak and pseudo-slope of a single breath."""

    def test_time_to_peak(self):
        """The peak lies 10 samples, half the window, after the start."""
        values = np.array(
            [0, 1, 2, 3, 1, 5, 6, -5, 8, 9, 20, 11, 12, 13, 4, 5, 6, 1, 1, 1, 0]
        )

        absolute, relative = time_to_peak(values, [0], [20])

        np.testing.assert_array_equal(absolute, [10])
        np.testing.assert_array_equal(relative, [0.5])

    def test_pseudo_slope(self):
        """The peak height divided by the samples to the peak is 1.5."""
        values = np.array(
            [0, 9, 8, 7, 10, 11, 13, 15, 12, 16, 13, 17, 18, 6, 5, 4, 3, 2, 1] + [0] * 5
        )

        slope = pseudo_slope(values, [0], [17])

        np.testing.assert_array_equal(slope, [1.5])


class TestAreas:
    """Areas above and below the baseline of the block signal."""

    def test_window_integral(self, block_signal, unit_baseline):
        """Each 2.5 s block of height 2 above the baseline has an area of 5."""
        integrals = window_integral(
            block_signal, FS, START_INDICES, END_INDICES, unit_baseline
        )

        assert np.median(integrals) == pytest.approx(5.0, abs=5e-3)

    def test_area_under_baseline(self, block_signal, unit_baseline):
        """The area between the baseline and the zero nadir is 2.5 per block."""
        areas, _ = area_under_baseline(
            block_signal,
            FS,
            PEAK_INDICES,
            START_INDICES,
            END_INDICES,
            window=FS * 5,
            baseline=unit_baseline,
            reference_values=block_signal,
        )

        assert np.median(areas) == pytest.approx(2.5, abs=5e-3)


def test_amplitude_at_peaks(block_signal, unit_baseline):
    """Each block peak is 2 above the baseline."""
    amplitudes = amplitude_at_peaks(block_signal, PEAK_INDICES, unit_baseline)

    np.testing.assert_array_almost_equal(amplitudes, [2.0, 2.0, 2.0], 6)


def test_respiratory_rate_from_indices():
    """Peaks every 5 seconds give a rate of 12 breaths/min."""
    median_rate, _ = respiratory_rate_from_indices(PEAK_INDICES, FS)

    assert median_rate == pytest.approx(12, abs=5e-3)
