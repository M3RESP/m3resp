"""Butterworth and notch filters on multichannel EMG
(`m3resp.processing.filters`)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from m3resp.core.session import M3Session
from m3resp.processing.filters import bandpass_filter, lowpass_filter, notch_filter

pytestmark = pytest.mark.emg

REPO_ROOT = Path(__file__).resolve().parents[1]
EMG_PATH = REPO_ROOT / "tests" / "data" / "emg_data_synth_quiet_breathing.Poly5"


@pytest.fixture(scope="module")
def emg_recording() -> tuple[np.ndarray, int]:
    """Raw channels and sampling rate of the committed synthetic Poly5 sample."""
    session = M3Session()
    session.load_emg(EMG_PATH, verbose=False)
    raw = np.vstack([signal.values for signal in session.emg.signals.values()])
    return np.asarray(raw, dtype=float), int(session.emg.sample_frequency)


class TestFiltersKeepShape:
    """Filtering along the sample axis keeps the (channels, samples) shape."""

    def test_bandpass_filter(self, emg_recording):
        """A 1-10 Hz band-pass keeps every channel's length."""
        raw, fs = emg_recording

        filtered = bandpass_filter(
            raw, cutoff_frequency=(1, 10), sample_frequency=fs, axis=-1
        )

        assert filtered.shape == raw.shape

    def test_lowpass_filter(self, emg_recording):
        """A 5 Hz low-pass keeps every channel's length."""
        raw, fs = emg_recording

        filtered = lowpass_filter(
            raw, cutoff_frequency=5.0, sample_frequency=fs, axis=-1
        )

        assert filtered.shape == raw.shape

    def test_notch_filter(self, emg_recording):
        """An 80 Hz notch keeps every channel's length."""
        raw, fs = emg_recording

        filtered = notch_filter(
            raw, frequency=80, sample_frequency=fs, quality_factor=2, axis=-1
        )

        assert filtered.shape == raw.shape
