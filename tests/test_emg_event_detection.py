"""Breath on/offset and peak detection (`m3resp.processing.intervals`,
`m3resp.processing.peaks`)."""

from __future__ import annotations

import numpy as np
import pytest
from emg_array_api import EMGArrayAPI
from scipy.signal import find_peaks

from m3resp.processing.intervals import (
    onoff_from_baseline_crossings,
    onoff_from_slope,
)
from m3resp.processing.peaks import (
    closest_event_indices,
    detect_emg_breath_peaks,
    detect_occluded_breath_peaks,
    detect_ventilator_breath_peaks,
)
from m3resp.processing.windows import rolling_rms

BREATHING_FS = 1000
EMG_FS = 2048
VENT_FS = 100

#: The array form of `moving_baseline`, which takes a Signal.
moving_baseline = EMGArrayAPI().moving_baseline


@pytest.fixture(scope="module")
def breathing_signal() -> np.ndarray:
    """Ten seconds of a rectified slow-plus-fast sinusoid at 1000 Hz."""
    t = np.arange(0, 10, 1 / BREATHING_FS)
    slow_component = np.sin(2 * np.pi * 0.1 * t)
    fast_component = 0.5 * np.sin(2 * np.pi * 0.5 * t)
    return np.abs(slow_component + fast_component)


@pytest.fixture(scope="module")
def breathing_peaks(breathing_signal) -> tuple[np.ndarray, np.ndarray]:
    """A constant 0.5 baseline and the peaks of the breathing signal above it."""
    baseline = np.full(breathing_signal.shape, 0.5)
    delta = breathing_signal - baseline
    prominence = 0.5 * (np.nanpercentile(delta, 75) + np.nanpercentile(delta, 50))
    peaks, _ = find_peaks(
        breathing_signal,
        height=0,
        prominence=prominence,
        width=BREATHING_FS // 2,
    )
    return baseline, peaks


@pytest.fixture(scope="module")
def emg_envelope() -> tuple[np.ndarray, np.ndarray]:
    """RMS envelope of ten seconds of synthetic EMG and its moving baseline."""
    rng = np.random.default_rng(0)
    t = np.arange(10 * EMG_FS) / EMG_FS
    bursts = np.clip(np.cos((0.5 * t - 0.5) * 2 * np.pi), 0, None)
    emg = bursts * rng.normal(0, 1, t.size) + rng.normal(0, 0.1, t.size)
    envelope = rolling_rms(emg, window_length=EMG_FS // 5)
    baseline = moving_baseline(
        envelope, window_samples=5 * EMG_FS, step_samples=EMG_FS // 2
    )
    return envelope, baseline


@pytest.mark.emg
class TestOnOffDetection:
    """On- and offsets of the breathing-signal peaks."""

    def test_baseline_crossings_give_one_onoff_per_peak(
        self, breathing_signal, breathing_peaks
    ):
        """`onoff_from_baseline_crossings` returns one start and end per peak."""
        baseline, peaks = breathing_peaks

        starts, ends, *_ = onoff_from_baseline_crossings(
            breathing_signal, baseline, peaks
        )

        assert len(starts) == len(peaks)
        assert len(ends) == len(peaks)

    def test_slope_extrapolation_gives_one_onoff_per_peak(
        self, breathing_signal, breathing_peaks
    ):
        """`onoff_from_slope` returns one start and end per peak."""
        _, peaks = breathing_peaks

        starts, ends, *_ = onoff_from_slope(
            breathing_signal,
            sample_frequency=BREATHING_FS,
            peak_indices=peaks,
            slope_window=BREATHING_FS // 4,
        )

        assert len(starts) == len(peaks)
        assert len(ends) == len(peaks)


class TestPeakDetection:
    """Breath peak detection in ventilator, pressure and EMG signals."""

    @pytest.mark.ventilator
    def test_ventilator_breaths(self, breathing_signal):
        """Both slow breaths of the breathing signal are detected."""
        peaks = detect_ventilator_breath_peaks(
            breathing_signal, start_index=1, end_index=10000, width_samples=1
        )

        assert len(peaks) == 2

    @pytest.mark.ventilator
    def test_occluded_breaths(self):
        """Every negative pressure dip of a 12 /min occlusion signal is found."""
        t = (np.arange(10 * VENT_FS) + 1) / VENT_FS
        pressure = 5 * np.clip(np.sin((12 / 60) * t * 2 * np.pi), None, 0)
        expected, _ = find_peaks(-pressure, prominence=0.1)

        peaks = detect_occluded_breath_peaks(pressure, sample_frequency=VENT_FS, peep=0)

        np.testing.assert_array_equal(peaks, expected)

    @pytest.mark.emg
    def test_emg_breaths(self, emg_envelope):
        """EMG breath peaks match the prominent envelope peaks."""
        envelope, baseline = emg_envelope
        expected, _ = find_peaks(envelope, prominence=0.1)

        peaks = detect_emg_breath_peaks(envelope, baseline=baseline)

        np.testing.assert_array_equal(peaks, expected)


@pytest.mark.emg
class TestClosestEventIndices:
    """`closest_event_indices`."""

    def test_links_each_reference_to_its_nearest_candidate(self):
        """Each reference time maps to the index of the nearest candidate time."""
        reference_times = [10.0, 15.0, 20.0]
        candidate_times = [x + 0.2 for x in range(30)]

        linked = closest_event_indices(reference_times, candidate_times)

        np.testing.assert_array_equal(linked, [10, 15, 20])
