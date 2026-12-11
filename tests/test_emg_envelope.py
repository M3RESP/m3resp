"""Rolling EMG envelopes and their confidence intervals
(`m3resp.processing.windows`)."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.signal import find_peaks

from m3resp.processing.windows import (
    rolling_arv,
    rolling_arv_ci,
    rolling_rms,
    rolling_rms_ci,
)

pytestmark = pytest.mark.emg

FS = 2048
WINDOW_LENGTH = FS // 5


@pytest.fixture(scope="module")
def time() -> np.ndarray:
    """Three seconds of sample times at 2048 Hz."""
    return np.arange(3 * FS) / FS


@pytest.fixture(scope="module")
def bursts(time) -> np.ndarray:
    """A rectified 1 Hz sine: one burst per second."""
    return np.clip(np.sin(2 * np.pi * time), 0, None)


@pytest.fixture(scope="module")
def emg(bursts) -> np.ndarray:
    """Gaussian noise modulated by the bursts."""
    rng = np.random.default_rng(0)
    return bursts * rng.normal(0, 1, bursts.size)


@pytest.mark.parametrize("envelope", [rolling_rms, rolling_arv])
class TestRollingEnvelope:
    """`rolling_rms` and `rolling_arv`."""

    def test_matches_signal_length(self, emg, envelope):
        """One envelope value is returned per sample."""
        result = envelope(emg, window_length=WINDOW_LENGTH)

        assert result.shape == emg.shape

    def test_peaks_are_not_shifted(self, emg, bursts, time, envelope):
        """The envelope peaks within 50 ms of the burst peaks."""
        source_peaks, _ = find_peaks(bursts, prominence=0.1)

        result = envelope(emg, window_length=WINDOW_LENGTH)
        envelope_peaks, _ = find_peaks(result, prominence=0.1)

        assert len(envelope_peaks) == len(source_peaks)
        np.testing.assert_array_less(
            np.abs(time[envelope_peaks] - time[source_peaks]), 0.05
        )


@pytest.mark.parametrize("envelope_ci", [rolling_rms_ci, rolling_arv_ci])
class TestRollingEnvelopeConfidenceInterval:
    """`rolling_rms_ci` and `rolling_arv_ci`."""

    def test_bounds_match_signal_length(self, emg, envelope_ci):
        """Both bounds have one value per sample."""
        lower, upper = envelope_ci(emg, window_length=WINDOW_LENGTH)

        assert lower.shape == emg.shape
        assert upper.shape == emg.shape

    def test_lower_bound_does_not_exceed_upper(self, emg, envelope_ci):
        """The lower bound never lies above the upper bound."""
        lower, upper = envelope_ci(emg, window_length=WINDOW_LENGTH)

        assert np.all(lower <= upper)

    def test_bounds_have_no_nans(self, emg, envelope_ci):
        """Constant (here all-zero) windows give a zero-width interval, not NaN."""
        lower, upper = envelope_ci(emg, window_length=WINDOW_LENGTH)

        assert not np.isnan(lower).any()
        assert not np.isnan(upper).any()

    def test_lower_bound_is_not_negative(self, emg, envelope_ci):
        """An envelope cannot be negative, so neither can its lower bound."""
        lower, _ = envelope_ci(emg, window_length=WINDOW_LENGTH)

        assert np.all(lower >= 0)
