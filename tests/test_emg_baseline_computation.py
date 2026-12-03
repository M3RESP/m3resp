"""EMG envelope baselines (`m3resp.emg.processing.baseline`)."""

from __future__ import annotations

import numpy as np
import pytest

from m3resp.emg.processing import baseline
from m3resp.processing.windows import rolling_rms

BREATHING_FS = 1000
EMG_FS = 2048


@pytest.fixture
def breathing_signal() -> np.ndarray:
    """Ten seconds of a rectified slow-plus-fast sinusoid at 1000 Hz."""
    t = np.arange(0, 10, 1 / BREATHING_FS)
    slow_component = np.sin(2 * np.pi * 0.1 * t)
    fast_component = 0.5 * np.sin(2 * np.pi * 0.5 * t)
    return np.abs(slow_component + fast_component)


@pytest.fixture
def emg_envelope() -> np.ndarray:
    """RMS envelope of ten seconds of synthetic EMG with 2-second bursts."""
    rng = np.random.default_rng(0)
    t = np.arange(10 * EMG_FS) / EMG_FS
    bursts = np.clip(np.cos((0.5 * t - 0.5) * 2 * np.pi), 0, None)
    emg = bursts * rng.normal(0, 1, t.size) + rng.normal(0, 0.1, t.size)
    return rolling_rms(emg, window_length=EMG_FS // 5)


class TestMovingBaseline:
    """`baseline.moving_baseline`."""

    def test_matches_signal_length(self, breathing_signal):
        """One baseline value is returned per envelope sample."""
        result = baseline.moving_baseline(
            breathing_signal,
            window_samples=BREATHING_FS // 5,
            step_samples=33,
        )

        assert result.shape == breathing_signal.shape

    def test_stays_below_emg_bursts(self, emg_envelope):
        """The baseline tracks the quiet level, below the envelope's peaks."""
        result = baseline.moving_baseline(
            emg_envelope,
            window_samples=5 * EMG_FS,
            step_samples=EMG_FS // 2,
        )

        assert result.shape == emg_envelope.shape
        assert np.all(np.isfinite(result))
        assert result.max() < emg_envelope.max()


class TestSlopesumBaseline:
    """`baseline.slopesum_baseline`."""

    def test_matches_signal_length(self, breathing_signal):
        """The baseline and its running mean and std match the envelope length."""
        result, running_mean, running_std, _ = baseline.slopesum_baseline(
            breathing_signal,
            window_samples=BREATHING_FS,
            step_samples=BREATHING_FS // 5,
            sample_frequency=BREATHING_FS,
            percentile=33,
            augmented_percentile=25,
        )

        assert result.shape == breathing_signal.shape
        assert running_mean.shape == breathing_signal.shape
        assert running_std.shape == breathing_signal.shape
