"""Default EMG preprocessing and postprocessing functions for the ReSurfEMG workflow.

The original copyright and license notices are retained per Apache-2.0 §4.
Full attribution notice: see top-level NOTICE.md.
---------------------------------------------------------------------------
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np

from m3resp.data.signals import Signal
from m3resp.processing.captures import capture_value
from m3resp.processing.filters import (
    bandpass_filter,
    harmonic_notch_filter,
)

from .shared import _require_integer_valued_sample_frequency


def _default_low_pass_hz(sample_frequency: float) -> float:
    """Default EMG low-pass cutoff in Hz: 500 Hz, or 95 % of Nyquist if lower."""
    return min(sample_frequency / 2 * 0.95, 500)


def notch_filter_emg(
    signal: Signal,
    *,
    base_frequency: float,
    max_frequency: float | None = None,
    quality_factor: float = 30.0,
    name: str | None = None,
    captures: dict[str, Any] | None = None,
) -> Signal:
    """Notch-filter an EMG trace at a base frequency and its harmonics.

    Removes mains hum (e.g. 50 Hz) or the harmonic comb a co-recorded EIT
    device adds at its frame rate and multiples of it.

    Args:
        signal: The EMG signal to filter.
        sample_frequency: Sampling rate in Hz.
        base_frequency: Lowest frequency to remove, in Hz.
        max_frequency: Highest harmonic to remove, in Hz. None or zero
            uses the Nyquist frequency, so a harmonic near the low-pass
            cutoff (which the low-pass filter only partly removes) is
            still notched.
        quality_factor: Quality factor of each notch; higher is narrower.
        captures: dict[str, Any] | None = None
            Optional dictionary to capture the filtered signal for later inspection.
            If provided, the following keys are added:
            - "max_frequency": The maximum frequency used for filtering.
        name: str | None = None: Name for the filtered signal.
            If None, uses the original signal's name.

    Returns:
        Signal: The filtered EMG signal.
    """
    sample_frequency = _require_integer_valued_sample_frequency(signal.sample_frequency)
    max_frequency = max_frequency or (sample_frequency / 2)
    capture_value(captures, "max_frequency", max_frequency)
    filtered = harmonic_notch_filter(
        np.asarray(signal.values),
        base_frequency=base_frequency,
        sample_frequency=sample_frequency,
        max_frequency=max_frequency,
        quality_factor=quality_factor,
    )

    return replace(
        signal,
        values=filtered,
        time=np.copy(signal.time),
        name=signal.name if name is None else name,
        metadata=dict(signal.metadata),
        processing_state="intermediate",
        method="m3resp.emg.processing.filters.notch_filter_emg",
    )


def bandpass_filter_emg(
    signal: Signal,
    *,
    high_pass_hz: float = 20.0,
    low_pass_hz: float | None = None,
    name: str | None = None,
    captures: dict[str, Any] | None = None,
) -> Signal:
    """Band-pass filter an EMG trace with ReSurfEMG's Butterworth filter.

    The 20-500 Hz band is the range used in respiratory-sEMG literature.

    Args:
        signal: The EMG signal to filter.
        sample_frequency: Sampling rate in Hz.
        high_pass_hz: Lower cutoff in Hz.
        low_pass_hz: Upper cutoff in Hz. None uses the smaller of 500 Hz
            and 95 percent of the Nyquist frequency.
        name: str | None = None: Name for the filtered signal.
            If None, uses the original signal's name.
        captures: dict[str, Any] | None = None
            Optional dictionary to capture the filtered signal for later inspection.
            If provided, the following keys are added:
            - "low_pass_hz": The low-pass cutoff frequency used for filtering.

    Returns:
        Signal: The filtered signal.

    Raises:
        OptionalDependencyError: If ReSurfEMG is unavailable.
    """
    sample_frequency = _require_integer_valued_sample_frequency(signal.sample_frequency)
    if low_pass_hz is None:
        low_pass_hz = _default_low_pass_hz(sample_frequency)
    capture_value(captures, "low_pass_hz", low_pass_hz)
    filtered = bandpass_filter(
        values=np.asarray(signal.values),
        cutoff_frequency=(high_pass_hz, low_pass_hz),
        sample_frequency=sample_frequency,
    )
    return replace(
        signal,
        values=filtered,
        time=np.copy(signal.time),
        name=signal.name if name is None else name,
        metadata=dict(signal.metadata),
        processing_state="intermediate",
        method="m3resp.emg.processing.filters.bandpass_filter_emg",
    )
