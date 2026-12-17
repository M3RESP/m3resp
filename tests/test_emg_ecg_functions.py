"""ECG peak detection and removal functions (`m3resp.emg.processing.ecg`)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from emg_array_api import events, signal
from scipy.signal import find_peaks

from m3resp.core.session import M3Session
from m3resp.emg.processing import ecg
from m3resp.processing.filters import bandpass_filter

pytestmark = pytest.mark.emg

REPO_ROOT = Path(__file__).resolve().parents[1]
EMG_PATH = REPO_ROOT / "tests" / "data" / "emg_data_synth_quiet_breathing.Poly5"
GATE_WIDTH_SAMPLES = 205


@pytest.fixture(scope="module")
def emg_recording() -> tuple[np.ndarray, int]:
    """Raw channels and sampling rate of the committed synthetic Poly5 sample."""
    session = M3Session()
    session.load_emg(EMG_PATH, verbose=False)
    raw = np.vstack([signal.values for signal in session.emg.signals.values()])
    return np.asarray(raw, dtype=float), int(session.emg.sample_frequency)


@pytest.fixture(scope="module")
def filtered_channel(emg_recording) -> tuple[np.ndarray, int]:
    """First 30 seconds of channel 0, band-passed between 1 and 500 Hz."""
    raw, fs = emg_recording
    filtered = -bandpass_filter(
        raw, cutoff_frequency=(1, 500), sample_frequency=fs, axis=-1
    )
    return filtered[0, : 30 * fs], fs


@pytest.fixture(scope="module")
def local_maxima(filtered_channel) -> np.ndarray:
    """Every local maximum of the filtered channel, used as gate centres."""
    values, _ = filtered_channel
    peaks, _ = find_peaks(values)
    return peaks


class TestDetectEcgPeaks:
    """`ecg.detect_ecg_peaks`."""

    def test_detects_every_heartbeat_in_the_sample(self, emg_recording):
        """All 449 heartbeats of the synthetic sample are detected."""
        raw, fs = emg_recording

        peaks = ecg.detect_ecg_peaks(signal(raw[0], fs), apply_bandpass_filter=True)

        assert len(peaks) == 449


class TestGateEcg:
    """`ecg.gate_ecg`."""

    @pytest.mark.parametrize("fill_method", [0, 1, 2])
    def test_keeps_signal_length(self, filtered_channel, local_maxima, fill_method):
        """Gating returns one value per input sample for each fill method."""
        values, fs = filtered_channel

        gated = ecg.gate_ecg(
            signal(values, fs),
            events(local_maxima, fs),
            gate_width_samples=GATE_WIDTH_SAMPLES,
            fill_method=fill_method,
        )

        assert gated.values.shape == values.shape

    def test_prior_mean_fill_without_prior_segment_has_no_nans(self, filtered_channel):
        """Fill method 2 falls back to the next segment for a gate at the start."""
        values, fs = filtered_channel

        gated = ecg.gate_ecg(
            signal(values, fs),
            events([100], fs),
            gate_width_samples=GATE_WIDTH_SAMPLES,
            fill_method=2,
        )

        assert not np.isnan(gated.values).any()

    def test_rms_fill_keeps_signal_length(self, filtered_channel):
        """Fill method 3 (running RMS) keeps the length on high ECG peaks."""
        values, fs = filtered_channel
        segment = values[: 10 * fs]
        peaks, _ = find_peaks(segment[:-1], height=np.max(values) / 2)

        gated = ecg.gate_ecg(
            signal(segment, fs),
            events(peaks, fs),
            gate_width_samples=GATE_WIDTH_SAMPLES,
            fill_method=3,
        )

        assert gated.values.shape == segment.shape


class TestWaveletDenoiseEcg:
    """`ecg.wavelet_denoise_ecg`."""

    def test_keeps_signal_length(self, filtered_channel, local_maxima):
        """The cleaned signal has one value per input sample."""
        values, fs = filtered_channel

        cleaned = ecg.wavelet_denoise_ecg(
            signal(values, fs),
            events(local_maxima, fs),
            hard_thresholding=True,
            levels=4,
            wavelet_type="db2",
            fixed_threshold=4.5,
        )

        assert cleaned.values.shape == values.shape
