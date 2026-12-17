"""Options added so a workflow can reproduce the multidomain results chain:
median envelope, merging close peaks, notch before band-pass, and the wavelet
step removing the envelope of the uncleaned signal."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from m3resp import M3Session
from m3resp.processing.peaks import merge_close_peaks
from m3resp.processing.windows import rolling_envelope, rolling_rms

FS = 2000.0


def _noise(seconds=2.0, seed=0):
    return np.random.default_rng(seed).normal(0.0, 1.0, int(seconds * FS))


class TestMedianEnvelope:
    def test_matches_a_centred_rolling_median_of_the_absolute_signal(self):
        values = _noise()

        envelope = rolling_envelope(values, window_length=1700, method="median")

        expected = (
            pd.Series(np.abs(values))
            .rolling(1700, min_periods=1, center=True)
            .median()
            .to_numpy()
        )
        np.testing.assert_array_equal(envelope, expected)

    def test_a_short_spike_barely_moves_it(self):
        """A heartbeat leftover is a short spike; the median ignores it where
        RMS does not."""

        values = _noise() * 0.01
        spiked = values.copy()
        spiked[2000:2020] = 5.0
        centre = 2010

        median_change = (
            rolling_envelope(spiked, window_length=1000, method="median")[centre]
            - rolling_envelope(values, window_length=1000, method="median")[centre]
        )
        rms_change = (
            rolling_rms(spiked, window_length=1000)[centre]
            - rolling_rms(values, window_length=1000)[centre]
        )
        assert median_change < 0.01 * rms_change


class TestMergeClosePeaks:
    def test_close_peaks_keep_the_higher_one(self):
        values = np.zeros(100)
        values[[10, 12, 50, 53]] = [1.0, 2.0, 3.0, 1.0]

        kept = merge_close_peaks([10, 12, 50, 53], values, min_distance_samples=5)

        assert kept.tolist() == [12, 50]

    def test_a_tie_keeps_the_earlier_peak(self):
        values = np.zeros(20)
        values[[4, 6]] = 1.0

        assert merge_close_peaks([6, 4], values, min_distance_samples=5).tolist() == [4]

    def test_peaks_far_enough_apart_are_all_kept(self):
        values = np.ones(100)

        kept = merge_close_peaks([10, 20, 30], values, min_distance_samples=10)

        assert kept.tolist() == [10, 20, 30]


@pytest.mark.emg
def test_wavelet_step_removes_the_envelope_of_the_uncleaned_signal():
    from emg_array_api import events, signal

    from m3resp.workflows.steps.emg.ecg_wavelet import ecg_wavelet_denoising

    session = M3Session()
    # Long enough for the 7.5 s background window around each heartbeat.
    filtered = signal(_noise(20.0), FS, name="EMGdi_bandpass_filtered")
    session.processed["emg"] = {
        "raw": None,
        "filtered": filtered,
        "ecg_cleaned": None,
        "envelope": signal(np.abs(filtered.values), FS, name="EMGdi_envelope"),
        "ecg_peaks": None,
    }
    peaks = events(np.arange(1000, len(filtered.values) - 1000, 1600), FS)

    result = ecg_wavelet_denoising(filtered, peaks, session=session)

    after = session.processed["emg"]
    assert after["envelope"] is None
    assert after["ecg_cleaned"] is result["ecg_cleaned_emg"]
