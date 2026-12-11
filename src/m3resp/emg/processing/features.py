"""Per-breath EMG features.

Each function takes the EMG envelope as a `Signal` and the breaths as
`BreathEvent`s, computes one value per breath with the shared primitives in
`m3resp.processing.metrics`, and returns an `IntervalData` holding each value
with its breath. Extra outputs are stored in the optional `captures` dict.

---------------------------------------------------------------------------
Provenance
----------
Portions of this module are derived from ReSurfEMG.

    Source:     https://github.com/resurfemg-org/ReSurfEMG
    Revision:   m3resp-integration (c63668689030e4581d5f985e7d09d3a8c01e7a77)
    Original:   resurfemg/postprocessing/features.py::time_to_peak, pseudo_slope,
                amplitude, time_product, area_under_baseline, respiratory_rate
    Copyright:  Copyright (c) 2022 Netherlands eScience Center and
                University of Twente
    License:    Apache License, Version 2.0

Modified for M3RESP:
    - The computations live in `m3resp.processing.metrics`; this module wraps
        them for EMG `Signal`s and `BreathEvent`s and returns `IntervalData`.
    - `time_to_peak` is given in seconds (the fraction of the breath is
        captured), and `pseudo_slope` in signal units per second (the
        per-sample value is captured), instead of in samples.
    - `respiratory_rate` returns the median rate as one `ParameterResult` in
        Hz, as the EIT rate; the breath-to-breath rates are captured.

The original copyright and license notices are retained per Apache-2.0 §4.
Full attribution notice: see top-level NOTICE.md.
---------------------------------------------------------------------------
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from m3resp.data.event_data import IntervalData
from m3resp.data.events import BreathEvent, Interval
from m3resp.data.parameters import ParameterResult
from m3resp.data.signals import Signal
from m3resp.processing import metrics
from m3resp.processing.captures import capture_value

from .shared import (
    _breaths_to_indices_arrays,
    _input_signal_array,
    _require_integer_valued_sample_frequency,
)

DEFAULT_AUB_WINDOW_SECONDS = 5.0
DEFAULT_RR_OUTLIER_PERCENTILE = 33.0
DEFAULT_RR_OUTLIER_FACTOR = 3.0

_METHOD_PREFIX = "m3resp.emg.processing.features"


def _sample_frequency(signal: Signal) -> int:
    """Integer sample frequency of `signal`, with a clear error if missing."""
    if signal.sample_frequency is None:
        msg = f"Signal {signal.name!r} needs a sample_frequency for this operation."
        raise ValueError(msg)
    return _require_integer_valued_sample_frequency(signal.sample_frequency)


def _bounded_breath_indices(
    function: str, breaths: Sequence[BreathEvent]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Start, extremum and end indices of `breaths`, all of which must be set."""
    for breath in breaths:
        if (
            breath.start_index is None
            or breath.end_index is None
            or breath.extremum_index is None
        ):
            msg = (
                f"{function} needs breaths with start, extremum and end indices; "
                "run onset/offset detection first."
            )
            raise ValueError(msg)
    return _breaths_to_indices_arrays(list(breaths))


def _unit_times_seconds(unit: str | None) -> str | None:
    return None if unit is None else f"{unit}*s"


def _unit_per_second(unit: str | None) -> str | None:
    return None if unit is None else f"{unit}/s"


def _feature(
    name: str,
    envelope: Signal,
    breaths: Sequence[Interval],
    values: np.ndarray,
    *,
    unit: str | None,
    metadata: dict[str, Any] | None = None,
) -> IntervalData:
    return IntervalData(
        name=name,
        modality="emg",
        intervals=list(breaths),
        values=np.asarray(values, dtype=float),
        category="electrical_potential",
        unit=unit,
        method=f"{_METHOD_PREFIX}.{name}",
        metadata={"signal_name": envelope.name, **(metadata or {})},
    )


def amplitude(
    envelope: Signal,
    breaths: Sequence[BreathEvent],
    baseline: Signal | None = None,
) -> IntervalData:
    """Peak amplitude of each breath above the baseline.

    Args:
        envelope: EMG envelope.
        breaths: Breaths; their `extremum_index` is used.
        baseline: Running baseline of the envelope. None measures from zero.

    Returns:
        IntervalData: Amplitude per breath, in the unit of the envelope.
    """
    breath_events = list(breaths)
    _, extrema, _ = _breaths_to_indices_arrays(breath_events)
    values = metrics.amplitude_at_peaks(
        values=_input_signal_array(envelope),
        peak_indices=extrema,
        baseline=None if baseline is None else _input_signal_array(baseline),
    )
    return _feature(
        "amplitude",
        envelope,
        breath_events,
        values,
        unit=envelope.unit,
        metadata={"baseline_signal_name": None if baseline is None else baseline.name},
    )


def time_to_peak(
    envelope: Signal,
    breaths: Sequence[BreathEvent],
    *,
    smooth: bool = True,
    captures: dict[str, Any] | None = None,
) -> IntervalData:
    """Time from the start of each breath to its peak.

    Args:
        envelope: EMG envelope.
        breaths: Breaths with start and end indices.
        smooth: Smooth the breath before finding its peak.
        captures (dict, optional): If given, filled with
            `time_to_peak_samples` and `time_to_peak_fraction` (0-1 of the
            breath length).

    Returns:
        IntervalData: Time to peak per breath, in seconds.
    """
    breath_events = list(breaths)
    starts, _, ends = _bounded_breath_indices("time_to_peak", breath_events)
    fs = _sample_frequency(envelope)
    samples, fraction = metrics.time_to_peak(
        values=_input_signal_array(envelope),
        start_indices=starts,
        end_indices=ends,
        smooth=smooth,
    )
    capture_value(captures, "time_to_peak_samples", samples)
    capture_value(captures, "time_to_peak_fraction", fraction)
    return _feature(
        "time_to_peak",
        envelope,
        breath_events,
        samples / fs,
        unit="s",
        metadata={"smooth": smooth},
    )


def pseudo_slope(
    envelope: Signal,
    breaths: Sequence[BreathEvent],
    *,
    smooth: bool = True,
    captures: dict[str, Any] | None = None,
) -> IntervalData:
    """Approximate rise rate of each breath: peak height over time to peak.

    Args:
        envelope: EMG envelope.
        breaths: Breaths with start and end indices.
        smooth: Smooth the breath before finding its peak.
        captures (dict, optional): If given, filled with
            `pseudo_slope_per_sample`, the value in signal units per sample.

    Returns:
        IntervalData: Pseudo-slope per breath, in envelope units per second.
    """
    breath_events = list(breaths)
    starts, _, ends = _bounded_breath_indices("pseudo_slope", breath_events)
    fs = _sample_frequency(envelope)
    per_sample = metrics.pseudo_slope(
        values=_input_signal_array(envelope),
        start_indices=starts,
        end_indices=ends,
        smooth=smooth,
    )
    capture_value(captures, "pseudo_slope_per_sample", per_sample)
    return _feature(
        "pseudo_slope",
        envelope,
        breath_events,
        per_sample * fs,
        unit=_unit_per_second(envelope.unit),
        metadata={"smooth": smooth},
    )


def time_product(
    envelope: Signal,
    breaths: Sequence[BreathEvent],
    baseline: Signal | None = None,
) -> IntervalData:
    """Area between the envelope and the baseline over each breath.

    Args:
        envelope: EMG envelope.
        breaths: Breaths with start and end indices.
        baseline: Running baseline of the envelope. None integrates from zero.

    Returns:
        IntervalData: Time product per breath, in envelope units times seconds.
    """
    breath_events = list(breaths)
    starts, _, ends = _bounded_breath_indices("time_product", breath_events)
    values = metrics.window_integral(
        values=_input_signal_array(envelope),
        sample_frequency=_sample_frequency(envelope),
        start_indices=starts,
        end_indices=ends,
        baseline=None if baseline is None else _input_signal_array(baseline),
    )
    return _feature(
        "time_product",
        envelope,
        breath_events,
        values,
        unit=_unit_times_seconds(envelope.unit),
        metadata={"baseline_signal_name": None if baseline is None else baseline.name},
    )


def area_under_baseline(
    envelope: Signal,
    breaths: Sequence[BreathEvent],
    baseline: Signal,
    *,
    aub_window_seconds: float = DEFAULT_AUB_WINDOW_SECONDS,
    reference_signal: Signal | None = None,
    captures: dict[str, Any] | None = None,
) -> IntervalData:
    """Area between the baseline and the nadir around each breath.

    Args:
        envelope: EMG envelope.
        breaths: Breaths with start, extremum and end indices.
        baseline: Running baseline of the envelope.
        aub_window_seconds: Time before and after each peak to search for
            the nadir, in seconds.
        reference_signal: Signal in which the nadir is searched. Defaults to
            the envelope.
        captures (dict, optional): If given, filled with `aub_window_samples`
            and `reference_values` (the nadir per breath).

    Returns:
        IntervalData: Area under the baseline per breath, in envelope units
            times seconds.
    """
    breath_events = list(breaths)
    starts, extrema, ends = _bounded_breath_indices(
        "area_under_baseline", breath_events
    )
    fs = _sample_frequency(envelope)
    window = max(1, int(aub_window_seconds * fs))
    areas, references = metrics.area_under_baseline(
        values=_input_signal_array(envelope),
        sample_frequency=fs,
        peak_indices=extrema,
        start_indices=starts,
        end_indices=ends,
        window=window,
        baseline=_input_signal_array(baseline),
        reference_values=(
            None if reference_signal is None else _input_signal_array(reference_signal)
        ),
    )
    capture_value(captures, "aub_window_samples", window)
    capture_value(captures, "reference_values", references)
    return _feature(
        "area_under_baseline",
        envelope,
        breath_events,
        areas,
        unit=_unit_times_seconds(envelope.unit),
        metadata={
            "baseline_signal_name": baseline.name,
            "reference_signal_name": (
                envelope.name if reference_signal is None else reference_signal.name
            ),
            "aub_window_seconds": aub_window_seconds,
        },
    )


def respiratory_rate(
    envelope: Signal,
    breaths: Sequence[BreathEvent],
    *,
    outlier_percentile: float = DEFAULT_RR_OUTLIER_PERCENTILE,
    outlier_factor: float = DEFAULT_RR_OUTLIER_FACTOR,
    captures: dict[str, Any] | None = None,
) -> ParameterResult:
    """Respiratory rate of the EMG breaths, in Hz.

    The median of the breath-to-breath rates, from one breath extremum to
    the next. A rate above `outlier_factor` times the `outlier_percentile`-th
    percentile of all rates is an outlier and is left out of the median.

    Args:
        envelope: EMG envelope the breaths were detected in.
        breaths: Breaths; their `extremum_index` is used.
        outlier_percentile: Percentile of the rates used as the outlier
            reference.
        outlier_factor: Multiple of that percentile above which a rate is
            an outlier.
        captures (dict, optional): If given, filled with
            `breath_to_breath_rates` (breaths/min, NaN for an outlier, one per
            gap between breaths) and `respiratory_rate` (their median, in
            breaths/min).

    Returns:
        ParameterResult: One rate in Hz for the whole envelope, NaN with
            fewer than two breaths. The same form as the EIT respiratory
            rate of `preprocess_eit`.
    """
    return _breath_to_breath_rate(
        breaths,
        sample_frequency=_sample_frequency(envelope),
        modality="emg",
        category="electrical_potential",
        signal_name=envelope.name,
        outlier_percentile=outlier_percentile,
        outlier_factor=outlier_factor,
        captures=captures,
    )


def _breath_to_breath_rate(
    breaths: Sequence[BreathEvent],
    *,
    sample_frequency: int,
    modality: str,
    category: str | None,
    signal_name: str | None,
    outlier_percentile: float = DEFAULT_RR_OUTLIER_PERCENTILE,
    outlier_factor: float = DEFAULT_RR_OUTLIER_FACTOR,
    captures: dict[str, Any] | None = None,
) -> ParameterResult:
    """Median respiratory rate of any breaths with an `extremum_index`, in Hz.

    Shared by `respiratory_rate` (EMG) and the ventilator rate of
    `postprocess_emg` and of the ``ventilator.respiratory_rate`` step. See
    `respiratory_rate`.
    """
    _, extrema, _ = _breaths_to_indices_arrays(list(breaths))
    median_rate, breath_to_breath = metrics.respiratory_rate_from_indices(
        indices=extrema,
        sample_frequency=sample_frequency,
        outlier_percentile=outlier_percentile,
        outlier_factor=outlier_factor,
    )
    capture_value(captures, "breath_to_breath_rates", np.asarray(breath_to_breath))
    capture_value(captures, "respiratory_rate", median_rate)
    return ParameterResult(
        name="respiratory_rate",
        value=float(median_rate) / 60.0,
        modality=modality,
        category=category,
        unit="Hz",
        method=f"{_METHOD_PREFIX}.respiratory_rate",
        metadata={
            "signal_name": signal_name,
            "n_breaths": len(extrema),
            "outlier_percentile": outlier_percentile,
            "outlier_factor": outlier_factor,
        },
    )
