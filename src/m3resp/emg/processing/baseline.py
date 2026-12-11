"""Baseline-estimation  methods of `M3Resp.processing.emg`.

---------------------------------------------------------------------------
Provenance
----------
Portions of this module are derived from ReSurfEMG.

    Source:     https://github.com/resurfemg-org/ReSurfEMG
    Revision:   m3resp-integration (c63668689030e4581d5f985e7d09d3a8c01e7a77)
    Original:   resurfemg/portprocessing/baseline.py::moving_baseline, slopesum_baseline
    Copyright:  Copyright (c) 2022 Netherlands eScience Center and
                University of Twente
    License:    Apache License, Version 2.0

Modified for M3RESP:
    - Parameters renamed and reorganized as keyword-only arguments.

The original copyright and license notices are retained per Apache-2.0 §4.
Full attribution notice: see top-level NOTICE.md.
---------------------------------------------------------------------------
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np
import pandas as pd

from m3resp.data.signals import Signal
from m3resp.emg.processing.shared import (
    _input_signal_array,
    _require_integer_valued_sample_frequency,
    _require_percentile,
    _require_positive_int,
)
from m3resp.processing.captures import capture_value
from m3resp.processing.windows import compute_derivative

_MIN_SAMPLES_FOR_LAST_COPY = 2


def moving_baseline(
    envelope: Signal,
    *,
    window_samples: int,
    step_samples: int,
    percentile: float = 33.0,
    name: str | None = None,
) -> Signal:
    """Compute a moving baseline over `envelope` (Grasshoff et al. 2021).

    Args:
        envelope: Envelope of the EMG signal.
        window_samples (int): Number of samples in the moving window.
        step_samples (int): Number of consecutive samples with the same
            baseline value.
        percentile (float): Percentile to use for baseline estimation.

    Returns:
        Signal: Moving baseline of the envelope.
    """
    array = _input_signal_array(envelope)
    _require_positive_int("window_samples", window_samples)
    _require_positive_int("step_samples", step_samples)
    _require_percentile("percentile", percentile)

    n_samples = len(array)
    moving_baseline = np.zeros(array.shape, dtype=np.float64)

    for index in range(0, n_samples, step_samples):
        start_index = max([0, index - window_samples // 2])
        end_index = min([n_samples, index + window_samples // 2])
        moving_baseline[index : min([index + step_samples, n_samples])] = np.percentile(
            array[start_index:end_index], percentile
        )
    return replace(
        envelope,
        values=moving_baseline,
        name=name if name is not None else f"{envelope.name}_moving_baseline",
        method="m3resp.emg.processing.baseline.moving_baseline",
        processing_state="derived",
        derived_from="processed",
    )


def slopesum_baseline(
    envelope: Signal,
    *,
    window_samples: int,
    step_samples: int,
    percentile: float = 33.0,
    augmented_percentile: float = 25.0,
    moving_average_samples: int | None = None,
    percentile_window_samples: int | None = None,
    captures: dict[str, Any] | None = None,
) -> Signal:
    """Compute the slope-sum (augmented) baseline over `envelope`.

    Args:
        envelope: Envelope of the EMG signal.
        window_samples (int): Number of samples in the moving window.
        step_samples (int): Number of consecutive samples with the same
            baseline value.
        sample_frequency (float): Sampling frequency of the signal.
        percentile (float): Percentile to use for baseline estimation.
        augmented_percentile (float): Percentile to use for augmented
            baseline estimation.
        moving_average_samples (int, optional): Number of samples for
            the moving average.
        percentile_window_samples (int, optional): Number of samples
            for the percentile window.
        captures (dict[str, Any], optional): Additional metadata to include in the output.
            If provided, it will be updated with the following keys:
            - "sample_frequency": The sampling frequency of the signal.
            - "moving_average_samples": The number of samples for the moving average.
            - "percentile_window_samples": The number of samples for the percentile window.
            - "moving_baseline": The moving baseline computed from the envelope.
            - "running_mean": The running mean of the moving baseline.
            - "running_std": The running standard deviation of the moving baseline.



    Returns:
        Signal: The slope-sum baseline of the envelope.
    """
    envelope_array = _input_signal_array(envelope)
    _require_positive_int("window_samples", window_samples)
    _require_positive_int("step_samples", step_samples)
    _require_percentile("percentile", percentile)
    _require_percentile("augmented_percentile", augmented_percentile)
    fs = _require_integer_valued_sample_frequency(envelope.sample_frequency)

    n_samples = len(envelope_array)

    if moving_average_samples is None:
        moving_average_samples = fs // 2
    if percentile_window_samples is None:
        percentile_window_samples = fs

    capture_value(captures, "sample_frequency", fs)
    capture_value(captures, "moving_average_samples", moving_average_samples)
    capture_value(captures, "percentile_window_samples", percentile_window_samples)

    running_moving_baseline = moving_baseline(
        envelope=envelope,
        window_samples=window_samples,
        step_samples=step_samples,
        percentile=percentile,
    )
    capture_value(captures, "moving_baseline", running_moving_baseline)
    running_moving_baseline_array = _input_signal_array(running_moving_baseline)
    running_series = pd.Series(running_moving_baseline_array)

    running_baseline = running_series.rolling(
        window=window_samples,
        min_periods=1,
        center=True,
    )

    running_std = np.asarray(running_baseline.std(), dtype=np.float64)
    running_mean = np.asarray(running_baseline.mean(), dtype=np.float64)
    capture_value(captures, "running_mean", running_mean)
    capture_value(captures, "running_std", running_std)
    array_derivative = compute_derivative(
        envelope_array - running_moving_baseline_array, fs, moving_average_samples
    )

    augmented_array = envelope_array[:-1] + np.abs(array_derivative)

    baseline = np.zeros(envelope_array.shape, dtype=np.float64)

    for index in range(0, n_samples, percentile_window_samples):
        start_index = max([0, index - window_samples])
        end_index = min([n_samples - 1, index + window_samples])
        baseline[index : min([index + percentile_window_samples, n_samples - 1])] = (
            1.2
            * np.nanpercentile(
                augmented_array[start_index:end_index], augmented_percentile
            )
        )

    if len(baseline) >= _MIN_SAMPLES_FOR_LAST_COPY:
        baseline[-1] = baseline[-2]

    return replace(
        envelope,
        values=baseline,
        name=f"{envelope.name}_slopesum_baseline",
        method="m3resp.emg.processing.baseline.slopesum_baseline",
        processing_state="derived",
        derived_from="processed",
    )
