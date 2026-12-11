"""EMG and occlusion quality checks.

Each check takes `Signal`, `BreathEvent`/`Event` and `IntervalData` objects
and returns `QualityFlag`s:

- Per-breath checks (`pocc_quality`, `percentage_under_baseline`,
  `detect_local_high_aub`, `detect_extreme_time_products`,
  `detect_non_consecutive_manoeuvres`, `evaluate_bell_curve_error`,
  `evaluate_event_timing`) return a list with one flag per breath, occlusion
  or pair of breaths, linked by `breath_id` (its position) and its
  `start_time`/`end_time`. `evaluate_event_timing` needs paired breaths:
  `pair_breaths_by_time` pairs two breath lists by nearest extremum time,
  and `unpaired_breaths_flag` reports the breaths it left without a partner.
- Whole-recording checks (`interpeak_distance`, `evaluate_respiratory_rates`)
  return a single flag.
- `snr_pseudo` is not a check: it computes the pseudo signal-to-noise ratio
  per breath and returns it as `IntervalData`, without a threshold.

Extra outputs go into the optional `captures` dict. The array computations
live in private `_<name>` helpers.

---------------------------------------------------------------------------
Provenance
----------
Portions of this module are derived from ReSurfEMG.

    Source:     https://github.com/resurfemg-org/ReSurfEMG
    Revision:   m3resp-integration (c63668689030e4581d5f985e7d09d3a8c01e7a77)
    Original:   resurfemg/portprocessing/quality_assessment.py::snr_pseudo, pocc_quality
                interpeak_dist, percentage_under_baseline, detect_local_high_aub,
                detect_extreme_time_products, detect_non_consecutive_manoeuvres,
                evaluate_bell_curve_error, evaluate_event_timing,
                evaluate_respiratory_rates;
    Copyright:  Copyright (c) 2022 Netherlands eScience Center and
                University of Twente
    License:    Apache License, Version 2.0

Modified for M3RESP:
    - `evaluate_bell_curve_error`: changed the formulation of t_delta computation
        the original np.median(peak_array[1:] - peak_array[:-1]) to
        np.median(np.diff(peak_array)). Simplified the nan/inf checks.
    - `interpeak_dist`: renamed to `interpeak_distance`.
    - `detect_extreme_time_products`: simplified the return statement to use logical
        operators instead of np.all and np.array.
    - Parameters renamed and reorganized as keyword-only arguments.
    - Public functions take `Signal`, `BreathEvent`/`Event` and `IntervalData`
        objects instead of bare arrays, read the sample frequency from the
        `Signal`, and return `QualityFlag`s (see above) instead of boolean
        arrays; `snr_pseudo` returns `IntervalData`.
    - Window lengths are given in seconds (`aub_window_seconds`,
        `bell_window_seconds`) instead of samples.
        Secondary outputs of the original functions are exposed through the
        optional `captures` dictionary. The array-level computations live in
        private `_<name>` helpers.

The original copyright and license notices are retained per Apache-2.0 §4.
Full attribution notice: see top-level NOTICE.md.
---------------------------------------------------------------------------
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from typing import Any

import numpy as np
from scipy.integrate import trapezoid
from scipy.optimize import curve_fit

from m3resp.data.event_data import IntervalData
from m3resp.data.events import BreathEvent, Event
from m3resp.data.quality import QualityFlag
from m3resp.data.signals import Signal
from m3resp.processing.captures import capture_value
from m3resp.processing.metrics import area_under_baseline, window_integral

from .shared import (
    _breaths_to_indices_arrays,
    _event_to_index_array,
    _input_interval_values,
    _input_signal_array,
    _require_equal_length,
    _require_finite_positive,
    _require_integer_valued_sample_frequency,
    _require_percentile,
)

__all__ = [
    "DEFAULT_AUB_THRESHOLD",
    "DEFAULT_AUB_THRESHOLD_FACTOR",
    "DEFAULT_AUB_THRESHOLD_PERCENTILE",
    "DEFAULT_AUB_WINDOW_SECONDS",
    "DEFAULT_BELL_THRESHOLD",
    "DEFAULT_BELL_WINDOW_SECONDS",
    "DEFAULT_DP_UP_10_THRESHOLD",
    "DEFAULT_DP_UP_90_NORM_THRESHOLD",
    "DEFAULT_DP_UP_90_THRESHOLD",
    "DEFAULT_INTERPEAK_THRESHOLD",
    "DEFAULT_MINIMUM_RESPIRATORY_FRACTION",
    "DEFAULT_TIME_PRODUCT_LOWER_FACTOR",
    "DEFAULT_TIME_PRODUCT_LOWER_PERCENTILE",
    "DEFAULT_TIME_PRODUCT_UPPER_FACTOR",
    "DEFAULT_TIME_PRODUCT_UPPER_PERCENTILE",
    "bell_curve",
    "detect_extreme_time_products",
    "detect_local_high_aub",
    "detect_non_consecutive_manoeuvres",
    "evaluate_bell_curve_error",
    "evaluate_event_timing",
    "evaluate_respiratory_rates",
    "interpeak_distance",
    "pair_breaths_by_time",
    "percentage_under_baseline",
    "pocc_quality",
    "snr_pseudo",
    "unpaired_breaths_flag",
]

DEFAULT_DP_UP_10_THRESHOLD = 0.0
DEFAULT_DP_UP_90_THRESHOLD = 2.0
DEFAULT_DP_UP_90_NORM_THRESHOLD = 0.8
DEFAULT_INTERPEAK_THRESHOLD = 1.1
DEFAULT_AUB_THRESHOLD = 40.0
DEFAULT_AUB_WINDOW_SECONDS = 5.0
DEFAULT_AUB_THRESHOLD_PERCENTILE = 75.0
DEFAULT_AUB_THRESHOLD_FACTOR = 4.0
DEFAULT_TIME_PRODUCT_UPPER_PERCENTILE = 95.0
DEFAULT_TIME_PRODUCT_UPPER_FACTOR = 10.0
DEFAULT_TIME_PRODUCT_LOWER_PERCENTILE = 5.0
DEFAULT_TIME_PRODUCT_LOWER_FACTOR = 0.1
DEFAULT_BELL_THRESHOLD = 40.0
DEFAULT_BELL_WINDOW_SECONDS = 5.0
DEFAULT_MINIMUM_RESPIRATORY_FRACTION = 0.1

_METHOD_PREFIX = "m3resp.emg.processing.quality"


def bell_curve(
    x_values: np.ndarray, amplitudes: float, time_shift: float, steepness_factor: float
) -> np.ndarray:
    """Calculate a shifted, smoothed and amplified bell curve.

    This function calculates a bell curve on the samples of x, shifted by
    b, amplified by a for a standard amplitude of 1.

    Args:
        x_values (numpy.ndarray): X values to calculate the bell_curve for.
        amplitudes (float): Amplitude of the bell-curve.
        time_shift (float): Time shift of the bell-curve along the x-axis.
        steepness_factor (float): Steepness factor of bell-curve.

    Returns:
        numpy.ndarray: Bell curve values.
    """
    return amplitudes * np.exp(-((x_values - time_shift) ** 2) / steepness_factor**2)


def _signal_sample_frequency(signal: Signal) -> int:
    """Integer sample frequency of `signal`, with a clear error if missing."""
    if signal.sample_frequency is None:
        msg = f"Signal {signal.name!r} needs a sample_frequency for this operation."
        raise ValueError(msg)
    return _require_integer_valued_sample_frequency(signal.sample_frequency)


def _breath_extremum_times(name: str, breaths: Sequence[BreathEvent]) -> np.ndarray:
    """Extremum times of `breaths` as a 1D float array."""
    times = [breath.extremum_time for breath in breaths]
    if any(time is None for time in times):
        msg = f"All {name} need an extremum_time."
        raise ValueError(msg)
    return np.asarray(times, dtype=float)


def _snr_pseudo(
    breath_starts: np.ndarray,
    breath_extrema: np.ndarray,
    breath_ends: np.ndarray,
    envelope_array: np.ndarray,
    baseline_array: np.ndarray,
) -> np.ndarray:
    breath_heights = np.zeros(shape=(len(breath_starts),))
    noise_heights = np.zeros(shape=(len(breath_starts),))

    for peak_number, (breath_start, breath_extremum, breath_end) in enumerate(
        zip(breath_starts, breath_extrema, breath_ends)
    ):
        breath_heights[peak_number] = envelope_array[breath_extremum]
        # peak_start_index = max([0, peak_index - fs])
        # peak_end_index = min([len(array), peak_index + fs])
        noise_heights[peak_number] = np.median(baseline_array[breath_start:breath_end])
    return np.divide(breath_heights, noise_heights)


def snr_pseudo(
    envelope: Signal,
    breaths: Sequence[BreathEvent],
    baseline: Signal,
) -> IntervalData:
    """Compute the pseudo signal-to-noise ratio of each breath.

    The ratio of the envelope at the breath peak to the median baseline over
    the breath (from its start up to its end). It is a measurement, not a
    check: no threshold is applied.

    Args:
        envelope: EMG envelope.
        breaths: Breaths with start, extremum and end indices; the start must
            be before the end (run onset/offset detection first), otherwise
            the baseline window is empty and the ratio is NaN.
        baseline: Running baseline of the envelope.

    Returns:
        IntervalData: The pseudo SNR per breath (dimensionless).
    """
    breath_events = list(breaths)
    envelope_array = _input_signal_array(envelope)
    baseline_array = _input_signal_array(baseline)
    breath_starts, breath_extrema, breath_ends = _breaths_to_indices_arrays(
        breath_events
    )

    return IntervalData(
        name="snr_pseudo",
        modality="emg",
        intervals=list(breath_events),
        values=_snr_pseudo(
            breath_starts, breath_extrema, breath_ends, envelope_array, baseline_array
        ),
        category="electrical_potential",
        unit=None,
        method=f"{_METHOD_PREFIX}.snr_pseudo",
        metadata={"signal_name": envelope.name, "baseline_signal_name": baseline.name},
    )


def _pocc_quality(
    pressure_array: np.ndarray,
    pocc_peaks: np.ndarray,
    pocc_ends: np.ndarray,
    pocc_time_products: np.ndarray,
    dp_up_10_threshold: float,
    dp_up_90_threshold: float,
    dp_up_90_norm_threshold: float,
) -> tuple[np.ndarray, np.ndarray]:
    dp_up_10 = np.zeros(shape=(len(pocc_peaks),))
    dp_up_90 = np.zeros(shape=(len(pocc_peaks),))
    dp_up_90_norm = np.zeros(shape=(len(pocc_peaks),))

    for peak_number, (pocc_peak, pocc_end) in enumerate(zip(pocc_peaks, pocc_ends)):
        dp = (
            pressure_array[pocc_peak + 1 : pocc_end]
            - pressure_array[pocc_peak : pocc_end - 1]
        )
        dp_up_10[peak_number] = np.percentile(dp, 10)
        dp_up_90[peak_number] = np.percentile(dp, 90)
        dp_up_90_norm[peak_number] = dp_up_90[peak_number] / np.sqrt(
            pocc_time_products[peak_number]
        )

    criteria_matrix = np.array([dp_up_10, dp_up_90, dp_up_90_norm])
    criteria_bool_matrix = np.array(
        [
            dp_up_10 <= dp_up_10_threshold,
            dp_up_90 > dp_up_90_threshold,
            dp_up_90_norm > dp_up_90_norm_threshold,
        ]
    )

    valid_poccs = ~np.any(criteria_bool_matrix, axis=0)
    return np.asarray(valid_poccs), np.asarray(criteria_matrix)


def pocc_quality(
    pressure_signal: Signal,
    occlusions: Sequence[BreathEvent],
    occlusion_time_products: IntervalData,
    *,
    dp_up_10_threshold: float = DEFAULT_DP_UP_10_THRESHOLD,
    dp_up_90_threshold: float = DEFAULT_DP_UP_90_THRESHOLD,
    dp_up_90_norm_threshold: float = DEFAULT_DP_UP_90_NORM_THRESHOLD,
    captures: dict[str, Any] | None = None,
) -> list[QualityFlag]:
    """Evaluate the quality of occlusion pressures (Pocc).

    Evaluation of occlusion pressure (Pocc) quality, in accordance with Warnaar
    et al. (2024). Poccs are labelled invalid if too many negative deflections
    happen in the upslope (first decile < 0), or if the upslope is to steep
    (high absolute or relative 9th decile), indicating occlusion release before
    the patient's inspiriratory effort has ended.

    Args:
        pressure_signal: Airway pressure signal.
        occlusions: Occlusion events. Their `extremum_index` is the
            (negative) occlusion pressure peak and their `end_index` the
            occlusion release.
        occlusion_time_products: Pressure-time product for each occlusion.
        dp_up_10_threshold (float): Minimum first decile of upslope after the
            (negative) occlusion pressure peak.
        dp_up_90_threshold (float): Maximum 9th decile of upslope after the
            (negative) occlusion pressure peak.
        dp_up_90_norm_threshold (float): Maximum normalised 9th decile of upslope
            after the (negative) occlusion pressure peak.
        captures (dict, optional): If given, filled with `criteria_matrix`
            (rows `dp_up_10`, `dp_up_90`, `dp_up_90_norm`, in that order) and
            the three criteria arrays individually.

    Returns:
        list[QualityFlag]: One flag per occlusion, with `breath_id` its position
            in `occlusions` and its own `dp_up_10`, `dp_up_90` and
            `dp_up_90_norm` in the metadata.
    """
    pocc_events = list(occlusions)
    pressure_array = _input_signal_array(pressure_signal)
    pocc_starts, pocc_peaks, pocc_ends = _breaths_to_indices_arrays(pocc_events)
    pocc_time_products = _input_interval_values(occlusion_time_products)
    _require_equal_length(
        ("pocc_starts", pocc_starts),
        ("pocc_peaks", pocc_peaks),
        ("pocc_ends", pocc_ends),
        ("pocc_time_products", pocc_time_products),
    )

    valid_poccs, criteria_matrix = _pocc_quality(
        pressure_array,
        pocc_peaks,
        pocc_ends,
        pocc_time_products,
        dp_up_10_threshold,
        dp_up_90_threshold,
        dp_up_90_norm_threshold,
    )
    capture_value(captures, "criteria_matrix", criteria_matrix)
    capture_value(captures, "dp_up_10", criteria_matrix[0])
    capture_value(captures, "dp_up_90", criteria_matrix[1])
    capture_value(captures, "dp_up_90_norm", criteria_matrix[2])

    return [
        QualityFlag(
            name="pocc_quality",
            modality="ventilator",
            passed=bool(v),
            category="airway_pressure",
            severity="warning",
            breath_id=f"{i}",
            start_time=pocc.start_time,
            end_time=pocc.end_time,
            metadata={
                "signal_name": pressure_signal.name,
                "time_products_name": occlusion_time_products.name,
                "dp_up_10": float(criteria[0]),
                "dp_up_90": float(criteria[1]),
                "dp_up_90_norm": float(criteria[2]),
                "dp_up_10_threshold": dp_up_10_threshold,
                "dp_up_90_threshold": dp_up_90_threshold,
                "dp_up_90_norm_threshold": dp_up_90_norm_threshold,
            },
        )
        for i, (v, criteria, pocc) in enumerate(
            zip(valid_poccs, criteria_matrix.T, pocc_events, strict=True)
        )
    ]


def _interpeak_distance(
    ecg_peaks: np.ndarray,
    emg_peaks: np.ndarray,
    threshold: float,
) -> tuple[bool, float]:
    t_delta_ecg_med = np.median(np.diff(ecg_peaks))
    t_delta_emg_med = np.median(np.diff(emg_peaks))
    t_delta_relative = t_delta_emg_med / t_delta_ecg_med
    return t_delta_relative >= threshold, t_delta_relative


def interpeak_distance(
    ecg_peaks: Sequence[Event],
    emg_breaths: Sequence[BreathEvent],
    *,
    threshold: float = DEFAULT_INTERPEAK_THRESHOLD,
) -> QualityFlag:
    """Check the interpeak distance ratio of ECG and EMG peaks.

    Calculate the median interpeak distances for ECG and EMG and check if their
    ratio is above the given threshold, i.e. if cardiac frequency is higher
    than respiratory frequency (True) (Warnaar et al. 2024)

    Args:
        ecg_peaks: ECG R-peak events; their `sample_index` is used.
        emg_breaths: EMG breaths; their `extremum_index` is used. Both must
            index signals with the same sample frequency.
        threshold (float): The threshold value to compare against. Default is 1.1.

    Returns:
        QualityFlag: A quality flag indicating the interpeak distance.
    """
    ecg_peak_indices = _event_to_index_array(ecg_peaks)
    _, emg_peak_indices, _ = _breaths_to_indices_arrays(list(emg_breaths))
    if len(ecg_peak_indices) < 2 or len(emg_peak_indices) < 2:
        msg = (
            "interpeak_distance needs at least two peaks in each of "
            "ecg_peaks and emg_breaths."
        )
        raise ValueError(msg)

    interpeak_validity, interpeak_value = _interpeak_distance(
        ecg_peak_indices, emg_peak_indices, threshold
    )

    return QualityFlag(
        name="interpeak_distance",
        value=float(interpeak_value),
        modality="emg",
        category="electrical_potential",
        passed=bool(interpeak_validity),
        severity="error",
        metadata={
            "ecg_peaks_signal_name": ecg_peaks[0].signal_name if ecg_peaks else None,
            "emg_breaths_signal_name": (
                emg_breaths[0].signal_name if emg_breaths else None
            ),
            "threshold": threshold,
        },
    )


def _percentage_under_baseline(
    signal_array: np.ndarray,
    breath_starts: np.ndarray,
    breath_extrema: np.ndarray,
    breath_ends: np.ndarray,
    baseline_array: np.ndarray,
    reference_array: np.ndarray,
    sample_frequency: int,
    aub_window_samples: int,
    aub_threshold: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    time_products = window_integral(
        values=signal_array,
        sample_frequency=sample_frequency,
        start_indices=breath_starts,
        end_indices=breath_ends,
        baseline=baseline_array,
    )

    areas_under_baseline, references = area_under_baseline(
        values=signal_array,
        sample_frequency=sample_frequency,
        peak_indices=breath_extrema,
        start_indices=breath_starts,
        end_indices=breath_ends,
        window=aub_window_samples,
        baseline=baseline_array,
        reference_values=reference_array,
    )

    percentages = areas_under_baseline / (time_products + areas_under_baseline) * 100
    valid = percentages <= aub_threshold

    return np.asarray(valid), np.asarray(percentages), np.asarray(references)


def percentage_under_baseline(
    signal: Signal,
    breaths: Sequence[BreathEvent],
    baseline: Signal,
    *,
    aub_window_seconds: float = DEFAULT_AUB_WINDOW_SECONDS,
    reference_signal: Signal | None = None,
    aub_threshold: float = DEFAULT_AUB_THRESHOLD,
    captures: dict[str, Any] | None = None,
) -> list[QualityFlag]:
    """Calculate the percentage of the area under the baseline for each breath.

    Calculate the percentage area under the baseline, in accordance with
    Warnaar et al. (2024).

    Args:
        signal: Signal in which the breaths are detected. Its sample frequency
            is used.
        breaths: Breaths with start, extremum and end indices.
        baseline: Running baseline of the signal.
        aub_window_seconds (float): Time before and after each breath
            extremum in which to look for the nadir, in seconds.
        reference_signal (Signal, optional): Signal in which the nadir
            is searched. Defaults to `signal`.
        aub_threshold (float): Maximum AUB error percentage for a breath.
        captures (dict, optional): If given, filled with `percentages_aub`
            (AUB percentage per breath), `reference_values` (reference nadir
            per breath) and `aub_window_samples`.

    Returns:
        list[QualityFlag]: List of quality flags for each breath.
    """
    breath_events = list(breaths)
    signal_array = _input_signal_array(signal)
    baseline_array = _input_signal_array(baseline)
    reference_array = (
        signal_array
        if reference_signal is None
        else _input_signal_array(reference_signal)
    )
    fs = _signal_sample_frequency(signal)
    breath_starts, breath_extrema, breath_ends = _breaths_to_indices_arrays(
        breath_events
    )

    aub_window_samples = max(1, int(aub_window_seconds * fs))

    valid, percentages, references = _percentage_under_baseline(
        signal_array,
        breath_starts,
        breath_extrema,
        breath_ends,
        baseline_array,
        reference_array,
        fs,
        aub_window_samples,
        aub_threshold,
    )
    capture_value(captures, "aub_window_samples", aub_window_samples)
    capture_value(captures, "percentages_aub", percentages)
    capture_value(captures, "reference_values", references)

    return [
        QualityFlag(
            name="percentage_under_baseline",
            modality="emg",
            value=float(perc),
            passed=bool(v),
            severity="warning",
            threshold=aub_threshold,
            breath_id=f"{i}",
            start_time=breath.start_time,
            end_time=breath.end_time,
            category="electrical_potential",
            metadata={
                "signal_name": signal.name,
                "baseline_signal_name": baseline.name,
                "reference_signal_name": (
                    signal.name if reference_signal is None else reference_signal.name
                ),
            },
        )
        for i, (v, perc, breath) in enumerate(
            zip(valid, percentages, breath_events, strict=True)
        )
    ]


def _detect_local_high_aub(
    aub_array: np.ndarray,
    threshold_percentile: float,
    threshold_factor: float,
) -> tuple[np.ndarray, float]:
    threshold = threshold_factor * np.percentile(aub_array, threshold_percentile)
    return np.asarray(aub_array < threshold), float(threshold)


def detect_local_high_aub(
    aub_values: IntervalData,
    *,
    threshold_percentile: float = DEFAULT_AUB_THRESHOLD_PERCENTILE,
    threshold_factor: float = DEFAULT_AUB_THRESHOLD_FACTOR,
    captures: dict[str, Any] | None = None,
) -> list[QualityFlag]:
    """Flag area-under-baseline values that are locally high outliers.

    Detect local upward deflections in the area under the baseline.

    Args:
        aub_values: Area under the baseline per breath.
        threshold_percentile (float): Percentile for detecting high baseline.
        threshold_factor (float): Multiplication factor for threshold_percentile.
        captures (dict, optional): If given, filled with the computed `threshold`.

    Returns:
        list[QualityFlag]: List of quality flags for each breath.
    """
    aub_array = _input_interval_values(aub_values)
    _require_percentile("threshold_percentile", threshold_percentile)

    valid, threshold = _detect_local_high_aub(
        aub_array, threshold_percentile, threshold_factor
    )
    capture_value(captures, "threshold", threshold)

    return [
        QualityFlag(
            name="detect_local_high_aub",
            modality=aub_values.modality,
            severity="warning",
            passed=bool(v),
            value=float(aub),
            threshold=threshold,
            breath_id=f"{i}",
            start_time=interval.start_time,
            end_time=interval.end_time,
            category=aub_values.category,
            metadata={
                "aub_values_name": aub_values.name,
                "threshold_percentile": threshold_percentile,
                "threshold_factor": threshold_factor,
            },
        )
        for i, (v, aub, interval) in enumerate(
            zip(valid, aub_array, aub_values.intervals, strict=True)
        )
    ]


def _detect_extreme_time_products(
    time_product_array: np.ndarray,
    upper_percentile: float,
    upper_factor: float,
    lower_percentile: float,
    lower_factor: float,
) -> tuple[np.ndarray, float, float]:
    upper_threshold = upper_factor * np.percentile(time_product_array, upper_percentile)
    lower_threshold = lower_factor * np.percentile(time_product_array, lower_percentile)
    valid = (time_product_array < upper_threshold) & (
        time_product_array > lower_threshold
    )
    return np.asarray(valid), float(upper_threshold), float(lower_threshold)


def detect_extreme_time_products(
    time_products: IntervalData,
    *,
    upper_percentile: float = DEFAULT_TIME_PRODUCT_UPPER_PERCENTILE,
    upper_factor: float = DEFAULT_TIME_PRODUCT_UPPER_FACTOR,
    lower_percentile: float = DEFAULT_TIME_PRODUCT_LOWER_PERCENTILE,
    lower_factor: float = DEFAULT_TIME_PRODUCT_LOWER_FACTOR,
    captures: dict[str, Any] | None = None,
) -> list[QualityFlag]:
    """Detect extreme time products.

    Flag time-product (area above baseline) values outside the
    expected percentile-based bounds.

    Args:
        time_products: Time product per breath.
        upper_percentile (float): Percentile for detecting high time products.
        upper_factor (float): Multiplication factor for upper_percentile.
        lower_percentile (float): Percentile for detecting low time products.
        lower_factor (float): Multiplication factor for lower_percentile.
        captures (dict, optional): If given, filled with `upper_threshold`
            and `lower_threshold`.

    Returns:
        list[QualityFlag]: List of quality flags, one for each breath.
    """
    time_product_array = _input_interval_values(time_products)
    _require_percentile("upper_percentile", upper_percentile)
    _require_percentile("lower_percentile", lower_percentile)

    valid, upper_threshold, lower_threshold = _detect_extreme_time_products(
        time_product_array,
        upper_percentile,
        upper_factor,
        lower_percentile,
        lower_factor,
    )
    metadata = {
        "time_products_name": time_products.name,
        "upper_percentile": upper_percentile,
        "upper_factor": upper_factor,
        "lower_percentile": lower_percentile,
        "lower_factor": lower_factor,
        "upper_threshold": upper_threshold,
        "lower_threshold": lower_threshold,
    }
    return [
        QualityFlag(
            name="detect_extreme_time_products",
            modality=time_products.modality,
            passed=bool(v),
            severity="warning",
            value=float(time_product),
            breath_id=f"{i}",
            start_time=interval.start_time,
            end_time=interval.end_time,
            category=time_products.category,
            metadata=dict(metadata),
        )
        for i, (v, time_product, interval) in enumerate(
            zip(valid, time_product_array, time_products.intervals, strict=True)
        )
    ]


def _detect_non_consecutive_manoeuvres(
    ventilator_breath_indices: np.ndarray,
    manoeuvre_indices: np.ndarray,
) -> np.ndarray:
    consecutive_manoeuvres = np.zeros(len(manoeuvre_indices), dtype=bool)

    for index in range(1, len(manoeuvre_indices)):
        # check for supported breaths in between two Poccs
        intermediate_breaths = np.equal(
            (manoeuvre_indices[index - 1] < ventilator_breath_indices),
            (ventilator_breath_indices < manoeuvre_indices[index]),
        )
        # If no supported breaths are detected in between, detect a "double dip"
        consecutive_manoeuvres[index] = np.sum(intermediate_breaths) == 0

    return np.logical_not(consecutive_manoeuvres)


def detect_non_consecutive_manoeuvres(
    ventilator_breaths: Sequence[BreathEvent],
    manoeuvres: Sequence[BreathEvent],
) -> list[QualityFlag]:
    """Detect non-consecutive manoeuvres.

    Flag manoeuvres (e.g. Pocc) with no supported ventilator breaths
    between them and the previous manoeuvre.

    Input are the ventilator breaths, to be detected with the
    function post_processing.event_detecton.detect_supported_breaths
    If at least one supported breath is detected in between two manoeuvres,
    the later manoeuvre is valid ("True"). The first manoeuvre is always valid.
    Note: the `extremum_index` of both inputs must refer to signals with the
    same sample frequency.

    Args:
        ventilator_breaths: Supported ventilator breaths.
        manoeuvres: Manoeuvres (e.g. occlusions).

    Returns:
        list[QualityFlag]: One flag per manoeuvre, with `breath_id` its
            position in `manoeuvres`.
    """
    manoeuvre_events = list(manoeuvres)
    ventilator_breath_list = list(ventilator_breaths)
    _, ventilator_breath_indices, _ = _breaths_to_indices_arrays(ventilator_breath_list)
    _, manoeuvre_indices, _ = _breaths_to_indices_arrays(manoeuvre_events)

    validity = _detect_non_consecutive_manoeuvres(
        ventilator_breath_indices, manoeuvre_indices
    )
    return [
        QualityFlag(
            name="detect_non_consecutive_manoeuvres",
            modality=manoeuvre.modality,
            passed=bool(v),
            severity="warning",
            breath_id=f"{i}",
            start_time=manoeuvre.start_time,
            end_time=manoeuvre.end_time,
            # Occlusions are found in the airway pressure.
            category="airway_pressure",
            signal_name=manoeuvre.signal_name,
            metadata={
                "ventilator_breaths_signal_name": (
                    ventilator_breath_list[0].signal_name
                    if ventilator_breath_list
                    else None
                ),
                "n_ventilator_breaths": len(ventilator_breath_list),
            },
        )
        for i, (v, manoeuvre) in enumerate(zip(validity, manoeuvre_events, strict=True))
    ]


def _evaluate_bell_curve_error(
    signal_array: np.ndarray,
    breath_starts: np.ndarray,
    breath_extrema: np.ndarray,
    breath_ends: np.ndarray,
    time_product_array: np.ndarray,
    sample_frequency: int,
    bell_window_samples: int,
    bell_threshold: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    fs = sample_frequency
    time = np.array([i / fs for i in range(len(signal_array))])

    bell_error = np.zeros((len(breath_extrema),))
    percentage_bell_error = np.zeros((len(breath_extrema),))
    fitted_parameters = np.zeros((len(breath_extrema), 3))
    y_nadir = np.zeros((len(breath_extrema),))

    for peak_number, (
        peak_index,
        start_index,
        end_index,
        time_product,
    ) in enumerate(
        zip(breath_extrema, breath_starts, breath_ends, time_product_array, strict=True)
    ):
        baseline_start_index = max(0, peak_index - bell_window_samples)
        baseline_end_index = min(
            len(signal_array) - 1, peak_index + bell_window_samples
        )
        y_nadir[peak_number] = np.min(
            signal_array[baseline_start_index:baseline_end_index]
        )

        plus_index = 3 - (end_index - start_index) if end_index - start_index < 3 else 0

        x_data = time[start_index : end_index + 1 + plus_index]
        y_data = (
            signal_array[start_index : end_index + 1 + plus_index]
            - y_nadir[peak_number]
        )

        if not (np.isfinite(x_data).all() and np.isfinite(y_data).all()):
            msg = (
                "NaNs or Infs detected in x_data or y_data for peak "
                f"{peak_number}. Skipping this peak."
            )
            warnings.warn(msg)
            bell_error[peak_number] = np.nan
            continue

        try:
            popt, *_ = curve_fit(
                bell_curve,
                x_data,
                y_data,
                bounds=(
                    [0.0, time[peak_index] - 0.5, 0.0],
                    [np.inf, time[peak_index] + 0.5, np.inf],
                ),
            )
        except RuntimeError as e:
            msg = (
                f"Curve fitting failed for peak {peak_number} with error: {e}."
                "Skipping this peak."
            )
            warnings.warn(msg)
            bell_error[peak_number] = np.nan
            continue

        bell_error[peak_number] = trapezoid(
            np.abs(
                signal_array[start_index : end_index + 1]
                - (
                    bell_curve(time[start_index : end_index + 1], *popt)
                    + y_nadir[peak_number]
                )
            ),
            dx=1 / fs,
        )

        percentage_bell_error[peak_number] = (
            bell_error[peak_number] / time_product * 100
        )
        fitted_parameters[peak_number, :] = popt

    valid_peak = (percentage_bell_error <= bell_threshold) & np.isfinite(bell_error)

    return (
        np.asarray(valid_peak),
        np.asarray(bell_error),
        np.asarray(percentage_bell_error),
        np.asarray(y_nadir),
        np.asarray(fitted_parameters),
    )


def evaluate_bell_curve_error(
    signal: Signal,
    breaths: Sequence[BreathEvent],
    time_products: IntervalData,
    *,
    bell_window_seconds: float = DEFAULT_BELL_WINDOW_SECONDS,
    bell_threshold: float = DEFAULT_BELL_THRESHOLD,
    captures: dict[str, Any] | None = None,
) -> list[QualityFlag]:
    """Calculate the bell-curve error of signal peaks.

    Calculate the bell-curve error of signal peaks, in accordance with Warnaar
    et al. (2024).

    Args:
        signal: Filtered signal. Its sample frequency is used.
        breaths: Breaths with start, extremum and end indices.
        time_products: Area under the curve per breath.
        bell_window_seconds (float): Time before and after each breath
            extremum in which to look for the nadir, in seconds.
        bell_threshold (float): Maximum bell error percentage for a valid peak.
        captures (dict, optional): If given, filled with `bell_error`,
            `percentage_bell_error`, `y_nadir` (minimum of the signal around
            each peak), `fitted_parameters` (n_breaths x 3) and
            `bell_window_samples`.

    Returns:
        list[QualityFlag]: One flag per breath, with `breath_id` its position
            in `breaths` and the bell error percentage as `value`.
    """
    breath_events = list(breaths)
    signal_array = _input_signal_array(signal)
    time_product_array = _input_interval_values(time_products)
    fs = _signal_sample_frequency(signal)
    breath_starts, breath_extrema, breath_ends = _breaths_to_indices_arrays(
        breath_events
    )
    _require_equal_length(
        ("breaths", breath_extrema),
        ("time_products", time_product_array),
    )

    bell_window_samples = max(1, int(bell_window_seconds * fs))

    valid, bell_error, percentage_bell_error, y_nadir, fitted_parameters = (
        _evaluate_bell_curve_error(
            signal_array,
            breath_starts,
            breath_extrema,
            breath_ends,
            time_product_array,
            fs,
            bell_window_samples,
            bell_threshold,
        )
    )
    capture_value(captures, "bell_window_samples", bell_window_samples)
    capture_value(captures, "bell_error", bell_error)
    capture_value(captures, "percentage_bell_error", percentage_bell_error)
    capture_value(captures, "y_nadir", y_nadir)
    capture_value(captures, "fitted_parameters", fitted_parameters)

    return [
        QualityFlag(
            name="evaluate_bell_curve_error",
            modality="emg",
            passed=bool(_valid),
            value=float(_percentage_bell_error),
            threshold=bell_threshold,
            severity="warning",
            breath_id=f"{i}",
            start_time=breath.start_time,
            end_time=breath.end_time,
            category="electrical_potential",
            metadata={
                "signal_name": signal.name,
                "time_products_name": time_products.name,
            },
        )
        for i, (_valid, _percentage_bell_error, breath) in enumerate(
            zip(valid, percentage_bell_error, breath_events, strict=True)
        )
    ]


def _evaluate_event_timing(
    first_event_times: np.ndarray,
    second_event_times: np.ndarray,
    min_delta: float,
    max_delta: float | None,
) -> tuple[np.ndarray, np.ndarray]:
    delta_time = second_event_times - first_event_times
    correct_timing = delta_time >= min_delta
    if max_delta is not None:
        correct_timing &= delta_time <= max_delta
    return np.asarray(correct_timing, dtype=np.bool_), np.asarray(delta_time)


def evaluate_event_timing(
    first_events: Sequence[BreathEvent],
    second_events: Sequence[BreathEvent],
    *,
    min_delta: float = 0.0,
    max_delta: float | None = None,
) -> list[QualityFlag]:
    """Evaluate the timing of two sets of events.

    Evaluate whether the `extremum_time` of the events in `first_events`
    precedes the one of the paired events in `second_events` minimally by
    `min_delta` and maximally by `max_delta`. Both sequences must be paired
    one-to-one, have the same length, and be on the same time axis (e.g. the
    shared clock after alignment).

    Args:
        first_events: Events that should happen first.
        second_events: Events that should happen second.
        min_delta (float): The minimum time event 1 should precede event 2.
        max_delta (float, optional): The maximum time by which event 1
            should precede event 2.

    Returns:
        list[QualityFlag]: One flag per pair of events, with `breath_id` the
            pair's position, the time between the two as `value` (seconds),
            and a time span covering both events.
    """
    first_event_list = list(first_events)
    second_event_list = list(second_events)
    first_event_times = _breath_extremum_times("first_events", first_event_list)
    second_event_times = _breath_extremum_times("second_events", second_event_list)
    _require_equal_length(
        ("first_events", first_event_times),
        ("second_events", second_event_times),
    )

    correct_timing, delta_time = _evaluate_event_timing(
        first_event_times, second_event_times, min_delta, max_delta
    )
    modality = first_event_list[0].modality if first_event_list else "emg"
    signal_name = first_event_list[0].signal_name if first_event_list else None
    return [
        QualityFlag(
            name="evaluate_event_timing",
            modality=modality,
            passed=bool(timing),
            value=float(delta),
            severity="error",
            breath_id=f"{i}",
            start_time=min(first.start_time, second.start_time),
            end_time=max(first.end_time, second.end_time),
            category="electrical_potential",
            signal_name=signal_name,
            metadata={
                "min_delta": min_delta,
                "max_delta": max_delta,
                "second_event_modality": second.modality,
            },
        )
        for i, (timing, delta, first, second) in enumerate(
            zip(
                correct_timing,
                delta_time,
                first_event_list,
                second_event_list,
                strict=True,
            )
        )
    ]


def _half_median_period(breaths: Sequence[BreathEvent]) -> float:
    """Half the median time between consecutive extremum times, in seconds.

    Infinite for fewer than two breaths, so every breath can be paired.
    """
    times = np.sort(_breath_extremum_times("second_breaths", breaths))
    if len(times) < 2:
        return float("inf")
    return float(np.median(np.diff(times)) / 2)


def pair_breaths_by_time(
    first_breaths: Sequence[BreathEvent],
    second_breaths: Sequence[BreathEvent],
    *,
    time_tolerance: float | None = None,
    captures: dict[str, Any] | None = None,
) -> tuple[list[BreathEvent], list[BreathEvent]]:
    """Pair each breath with the nearest breath of the other list.

    Uses `m3resp.synchronization.link_breaths_by_time`: in time order, each
    breath of `first_breaths` takes the nearest unused breath of
    `second_breaths` whose extremum time is within `time_tolerance`. Each
    breath is used once. A missed or extra breath on either side therefore
    leaves that breath unpaired instead of shifting all later pairs. Both
    lists must be on the same time axis.

    Args:
        first_breaths: Breaths to pair, e.g. the EMG breaths.
        second_breaths: Breaths to pair them with, e.g. the ventilator
            breaths. Each needs an ``extremum_time``.
        time_tolerance (float | None): Largest time between the extremum
            times of a pair, in seconds. None uses half the median time
            between consecutive `second_breaths`, so each breath can only
            pair with the breath it is nearest to.
        captures (dict[str, Any] | None): If given, receives
            ``time_tolerance`` (the value used), and ``unpaired_first`` and
            ``unpaired_second``, the breaths left without a partner, in time
            order.

    Returns:
        tuple[list[BreathEvent], list[BreathEvent]]: The paired breaths of
            both lists, in time order and of equal length; the n-th breaths
            form a pair.

    Raises:
        ValueError: If `time_tolerance` is negative, or a breath of
            `second_breaths` has no extremum time when `time_tolerance` is
            None.
    """
    from m3resp.synchronization.linking import link_breaths_by_time

    second_list = list(second_breaths)
    if time_tolerance is None:
        time_tolerance = _half_median_period(second_list)
    links = link_breaths_by_time(
        {"first": list(first_breaths), "second": second_list},
        time_tolerance=time_tolerance,
    )
    paired = [link for link in links if len(link.breaths) == 2]
    capture_value(captures, "time_tolerance", time_tolerance)
    capture_value(
        captures,
        "unpaired_first",
        [link.breaths["first"] for link in links if link.modalities == ["first"]],
    )
    capture_value(
        captures,
        "unpaired_second",
        [link.breaths["second"] for link in links if link.modalities == ["second"]],
    )
    return (
        [link.breaths["first"] for link in paired],
        [link.breaths["second"] for link in paired],
    )


def unpaired_breaths_flag(
    unpaired_first: Sequence[BreathEvent],
    unpaired_second: Sequence[BreathEvent],
    *,
    time_tolerance: float | None = None,
) -> QualityFlag:
    """A warning flag for breaths that `pair_breaths_by_time` left unpaired.

    These breaths were not checked by `evaluate_event_timing`. The flag
    fails when any breath is unpaired; its value is their number.

    Args:
        unpaired_first: Unpaired breaths of the first list (e.g. EMG).
        unpaired_second: Unpaired breaths of the second list (e.g.
            ventilator).
        time_tolerance (float | None): The pairing tolerance used, in
            seconds, recorded in the metadata.

    Returns:
        QualityFlag: Named ``evaluate_event_timing_unpaired``, severity
            warning, with the peak times of the unpaired breaths in its
            metadata.
    """
    unpaired = len(unpaired_first) + len(unpaired_second)
    modality = unpaired_first[0].modality if unpaired_first else "emg"
    return QualityFlag(
        name="evaluate_event_timing_unpaired",
        passed=unpaired == 0,
        severity="warning",
        modality=modality,
        category="electrical_potential",
        value=float(unpaired),
        message=(
            f"{unpaired} breath(s) had no partner within the pairing tolerance "
            f"(first: {len(unpaired_first)}, second: {len(unpaired_second)}) "
            "and were not checked."
        ),
        metadata={
            "time_tolerance": time_tolerance,
            "unpaired_first_peak_times": [b.extremum_time for b in unpaired_first],
            "unpaired_second_peak_times": [b.extremum_time for b in unpaired_second],
        },
    )


def _evaluate_respiratory_rates(
    n_breaths: int,
    recording_duration_seconds: float,
    ventilator_respiratory_rate: float,
    minimum_fraction: float,
) -> tuple[float, bool]:
    detected_fraction = float(
        n_breaths / (ventilator_respiratory_rate * recording_duration_seconds / 60)
    )
    return detected_fraction, bool(detected_fraction >= minimum_fraction)


def evaluate_respiratory_rates(
    emg_breaths: Sequence[BreathEvent],
    recording_duration_seconds: float,
    ventilator_respiratory_rate: float,
    *,
    minimum_fraction: float = DEFAULT_MINIMUM_RESPIRATORY_FRACTION,
) -> QualityFlag:
    """Evaluate the EMG respiratory rate against the ventilatory one.

    This function evaluates fraction of detected EMG breaths relative to the
    ventilatory respiratory rate.

    Args:
        emg_breaths: Detected EMG breaths.
        recording_duration_seconds (float): Recording time in seconds.
        ventilator_respiratory_rate (float): Ventilatory respiratory rate
            (breath/min).
        minimum_fraction (float): Required minimum detected fraction of EMG breaths.

    Returns:
        QualityFlag: A quality flag indicating the result of the evaluation.
    """
    _require_finite_positive("recording_duration_seconds", recording_duration_seconds)
    _require_finite_positive("ventilator_respiratory_rate", ventilator_respiratory_rate)

    emg_breath_list = list(emg_breaths)
    detected_fraction, criterion_met = _evaluate_respiratory_rates(
        len(emg_breath_list),
        recording_duration_seconds,
        ventilator_respiratory_rate,
        minimum_fraction,
    )

    return QualityFlag(
        name="evaluate_respiratory_rates",
        modality="emg",
        value=detected_fraction,
        severity="error",
        passed=criterion_met,
        threshold=minimum_fraction,
        category="electrical_potential",
        signal_name=emg_breath_list[0].signal_name if emg_breath_list else None,
        metadata={
            "recording_duration_seconds": recording_duration_seconds,
            "ventilator_respiratory_rate": ventilator_respiratory_rate,
        },
    )
