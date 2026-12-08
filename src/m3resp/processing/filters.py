"""Filters for EIT, EMG and ventilator data.

Each filter takes a numpy array or a ``Signal`` (any ``TimeSeries``) and gives
data of the same type. An array needs ``sample_frequency``; a ``Signal`` gives
its own. The filter runs along the time axis of each series of values, for
example each pixel of the EIT pixel impedance or each EMG channel. A series
with NaN at every sample, such as a pixel that was never measured, stays NaN.
A series with NaN or infinite values at some samples only gives a ValueError.

---------------------------------------------------------------------------
Provenance
----------
Portions of this module are derived from eitprocessing.

    Source:     https://github.com/EIT-ALIVE/eitprocessing
    Revision:   m3resp-integration (6d6da6a825a08201ad01c0a7b68f4de07d4501f3),
                version 1.8.7
    Original:   eitprocessing/filters/butterworth_filters.py::
                ButterworthFilter.apply_filter
    Copyright:  Copyright (c) Netherlands eScience Center and Erasmus MC
    License:    Apache License, Version 2.0

Modified for M3RESP:
    - Extracted from the `ButterworthFilter` class into the free function
      `butterworth_filter`, taking the filter type and cutoff directly.
    - Optional `captures` mapping records the filter parameters for provenance.
    - Takes a numpy array or a `Signal` and gives the same type; a series with
      NaN at every sample stays NaN.

Portions of this module are derived from ReSurfEMG.

    Source:     https://github.com/resurfemg-org/ReSurfEMG
    Revision:   m3resp-integration (c63668689030e4581d5f985e7d09d3a8c01e7a77)
    Original:   resurfemg/preprocessing/filtering.py::emg_bandpass_butter,
                emg_lowpass_butter, emg_highpass_butter, notch_filter,
                compute_power_loss
    Copyright:  Copyright (c) 2022 Netherlands eScience Center and
                University of Twente
    License:    Apache License, Version 2.0

Modified for M3RESP:
    - `emg_bandpass_butter`/`emg_lowpass_butter`/`emg_highpass_butter` renamed
      to `bandpass_filter`/`lowpass_filter`/`highpass_filter` and reduced to
      thin wrappers over `butterworth_filter`, so EIT, EMG and ventilator
      signals share one filter implementation.
    - Parameters renamed and reorganized as keyword-only arguments.
    - `compute_power_loss` differs from upstream. The
      upstream version sums the whole `(frequencies, density)` pair returned
      by `scipy.signal.welch` instead of the density alone, and inverts the
      power ratio. This version unpacks the pair and uses
      `100 * (1 - processed / original)`. Upstream has been notified; until
      that is resolved these two functions give different results.
    - `harmonic_notch_filter`, `bandstop_filter` and the validation helpers
      below are independent M3RESP code.

The original copyright and license notices are retained per Apache-2.0 §4.
Full attribution notice: see top-level NOTICE.md.
---------------------------------------------------------------------------
"""

from __future__ import annotations

import dataclasses
import math
import warnings
from collections.abc import Callable, Sequence
from functools import partial
from numbers import Integral, Real
from pathlib import Path
from typing import Any, Literal, TypeGuard, get_args

import numpy as np

from m3resp.core.exceptions import FilterSettingWarning, OptionalDependencyError
from m3resp.data.signals import Signal
from m3resp.data.time_axis import warn_for_uneven_time_axis
from m3resp.data.timeseries import TimeSeries
from m3resp.processing.captures import capture_value

ButterworthFilterType = Literal["lowpass", "highpass", "bandpass", "bandstop"]

#: Highest Butterworth order without a warning. The filter runs forwards and
#: backwards, so the effective order is twice the given order.
MAX_BUTTERWORTH_ORDER = 10

#: Start of the ``method`` of a filtered ``Signal``.
_METHOD_PREFIX = "m3resp.processing.filters."


def butterworth_filter[FilterData: np.ndarray | TimeSeries](
    values: FilterData,
    *,
    filter_type: ButterworthFilterType,
    cutoff_frequency: float | Sequence[float],
    sample_frequency: float | None = None,
    order: int = 3,
    axis: int = 0,
    name: str | None = None,
    captures: dict[str, Any] | None = None,
) -> FilterData:
    """Apply a zero-phase Butterworth filter along the time axis.

    The filter runs forwards and backwards with SciPy second-order sections,
    so the filtered data stay aligned in time with the input. Values keep
    their physical units.

    Args:
        values (FilterData): A numpy array with time along ``axis``, or a
            ``Signal`` (any ``TimeSeries``) with time along the first axis,
            for example the pixel impedance (frames, rows, columns) or one
            waveform. A series of values with NaN at every sample stays NaN.
        filter_type (ButterworthFilterType): "lowpass", "highpass", "bandpass",
            or "bandstop".
        cutoff_frequency (float | Sequence[float]): Cutoff in Hz. Lowpass and
            highpass require one number; bandpass and bandstop require two
            numbers (low, high), with low < high. Every cutoff must be positive
            and below half the sampling rate.
        sample_frequency (float | None): Sampling rate in Hz. Needed for an
            array. A ``Signal`` gives its own; a value given with a
            ``Signal`` must be equal to it.
        order (int): Positive integer filter order for each pass. An order
            above ``MAX_BUTTERWORTH_ORDER`` (10) gives a warning.
        axis (int): Time axis of an array. Defaults to 0. Must be 0 for a
            ``Signal``.
        name (str | None): Name of the filtered ``Signal``. None keeps the
            name of ``values``. Not used for an array.
        captures (dict[str, Any] | None): Optional dictionary updated with
            unfiltered_data, filtered_data (arrays for an array, Signals for
            a Signal), sample_frequency, and the relevant
            low_pass_frequency, high_pass_frequency or frequency_bands.
            Bandstop cutoffs are appended to frequency_bands.

    Returns:
        FilterData: The filtered data, of the type, shape and units of
            ``values``. A ``Signal`` result has a copy of the time and the
            metadata, processing state ``"intermediate"`` and method
            ``"m3resp.processing.filters.butterworth_filter"``.

    Raises:
        TypeError: If a cutoff or sampling rate has an invalid type, or order
            is a non-integer. Boolean values are rejected for these arguments.
        ValueError: If the filter type, order, sampling rate, or cutoffs are
            invalid, if a series of values has NaN or infinite values at some
            samples only, or if the time axis has too few samples for
            SciPy's edge padding.
        OptionalDependencyError: If SciPy is unavailable.

    Warns:
        FilterSettingWarning: If ``order`` is above 10.
        TimeAxisWarning: If the time axis of a ``Signal`` has gaps or uneven
            steps.
    """
    scipy_signal = _scipy_signal()
    allowed_types = get_args(ButterworthFilterType)
    if filter_type not in allowed_types:
        msg = f"filter_type must be one of {allowed_types}, got {filter_type!r}"
        raise ValueError(msg)
    cutoff = _normalize_cutoff_frequency(filter_type, cutoff_frequency)
    sample_frequency = _sample_frequency_of(
        values, sample_frequency, axis, function="butterworth_filter"
    )
    _validate_common_filter_arguments(
        sample_frequency=sample_frequency,
        order=order,
    )
    _warn_for_high_order(order)

    sos = _butterworth_sos(scipy_signal, filter_type, cutoff, sample_frequency, order)
    filtered = _run_filter(
        values,
        axis=axis,
        function="butterworth_filter",
        name=name,
        captures=captures,
        apply=lambda data: scipy_signal.sosfiltfilt(sos, data, axis=axis),
    )
    if captures is not None:
        capture_value(captures, "sample_frequency", sample_frequency)
        _capture_butterworth_parameters(captures, filter_type, cutoff)
    return filtered


def lowpass_filter[FilterData: np.ndarray | TimeSeries](
    values: FilterData,
    *,
    cutoff_frequency: float,
    sample_frequency: float | None = None,
    order: int = 3,
    axis: int = 0,
    name: str | None = None,
    captures: dict[str, Any] | None = None,
) -> FilterData:
    """Apply a low-pass Butterworth filter.

    Args:
        values (FilterData): A numpy array or a ``Signal``; see
            `butterworth_filter`.
        cutoff_frequency (float): Lowpass cutoff frequency of the filter.
        sample_frequency (float | None): Sampling rate in Hz. Needed for an
            array; a ``Signal`` gives its own.
        order (int): Order of the filter.
        axis (int): Time axis of an array.
        name (str | None): Name of the filtered ``Signal``. None keeps the
            name of ``values``.
        captures (dict, optional): Dictionary to store captured values.
            If None (default), no values will be captured.

    Returns:
        FilterData: Filtered data, of the type of ``values``.
    """
    return butterworth_filter(
        values,
        filter_type="lowpass",
        cutoff_frequency=cutoff_frequency,
        sample_frequency=sample_frequency,
        order=order,
        axis=axis,
        name=name,
        captures=captures,
    )


def highpass_filter[FilterData: np.ndarray | TimeSeries](
    values: FilterData,
    *,
    cutoff_frequency: float,
    sample_frequency: float | None = None,
    order: int = 3,
    axis: int = 0,
    name: str | None = None,
    captures: dict[str, Any] | None = None,
) -> FilterData:
    """Apply a high-pass Butterworth filter.

    Args:
        values (FilterData): A numpy array or a ``Signal``; see
            `butterworth_filter`.
        cutoff_frequency (float): Highpass cutoff frequency of the filter.
        sample_frequency (float | None): Sampling rate in Hz. Needed for an
            array; a ``Signal`` gives its own.
        order (int): Order of the filter.
        axis (int): Time axis of an array.
        name (str | None): Name of the filtered ``Signal``. None keeps the
            name of ``values``.
        captures (dict, optional): Dictionary to store captured values.
            If None (default), no values will be captured.

    Returns:
        FilterData: Filtered data, of the type of ``values``.
    """
    return butterworth_filter(
        values,
        filter_type="highpass",
        cutoff_frequency=cutoff_frequency,
        sample_frequency=sample_frequency,
        order=order,
        axis=axis,
        name=name,
        captures=captures,
    )


def bandpass_filter[FilterData: np.ndarray | TimeSeries](
    values: FilterData,
    *,
    cutoff_frequency: Sequence[float],
    sample_frequency: float | None = None,
    order: int = 3,
    axis: int = 0,
    name: str | None = None,
    captures: dict[str, Any] | None = None,
) -> FilterData:
    """Apply a band-pass Butterworth filter.

    Args:
        values (FilterData): A numpy array or a ``Signal``; see
            `butterworth_filter`.
        cutoff_frequency (tuple): A tuple of two floats representing the lower and upper
            cutoff frequencies.
        sample_frequency (float | None): Sampling rate in Hz. Needed for an
            array; a ``Signal`` gives its own.
        order (int): Order of the filter.
        axis (int): Time axis of an array.
        name (str | None): Name of the filtered ``Signal``. None keeps the
            name of ``values``.
        captures (dict, optional): Dictionary to store captured values.
            If None (default), no values will be captured.

    Returns:
        FilterData: Filtered data, of the type of ``values``.
    """
    return butterworth_filter(
        values,
        filter_type="bandpass",
        cutoff_frequency=cutoff_frequency,
        sample_frequency=sample_frequency,
        order=order,
        axis=axis,
        name=name,
        captures=captures,
    )


def bandstop_filter[FilterData: np.ndarray | TimeSeries](
    values: FilterData,
    *,
    cutoff_frequency: Sequence[float],
    sample_frequency: float | None = None,
    order: int = 3,
    axis: int = 0,
    name: str | None = None,
    captures: dict[str, Any] | None = None,
) -> FilterData:
    """Apply a band-stop Butterworth filter.

    Args:
        values (FilterData): A numpy array or a ``Signal``; see
            `butterworth_filter`.
        cutoff_frequency (tuple): A tuple of two floats representing the lower and upper
            cutoff frequencies.
        sample_frequency (float | None): Sampling rate in Hz. Needed for an
            array; a ``Signal`` gives its own.
        order (int): Order of the filter.
        axis (int): Time axis of an array.
        name (str | None): Name of the filtered ``Signal``. None keeps the
            name of ``values``.
        captures (dict, optional): Dictionary to store captured values.
            If None (default), no values will be captured.

    Returns:
        FilterData: Filtered data, of the type of ``values``.
    """
    return butterworth_filter(
        values,
        filter_type="bandstop",
        cutoff_frequency=cutoff_frequency,
        sample_frequency=sample_frequency,
        order=order,
        axis=axis,
        name=name,
        captures=captures,
    )


def notch_filter[FilterData: np.ndarray | TimeSeries](
    values: FilterData,
    *,
    frequency: float,
    quality_factor: float,
    sample_frequency: float | None = None,
    axis: int = 0,
    name: str | None = None,
) -> FilterData:
    """Apply an IIR notch filter at one frequency, forwards and backwards.

    Args:
        values (FilterData): A numpy array or a ``Signal``; see
            `butterworth_filter`.
        frequency (float): Frequency to remove.
        quality_factor (float): Quality factor of the filter: the notch
            frequency divided by the width of the removed band.
        sample_frequency (float | None): Sampling rate in Hz. Needed for an
            array; a ``Signal`` gives its own.
        axis (int): Time axis of an array.
        name (str | None): Name of the filtered ``Signal``. None keeps the
            name of ``values``.

    Returns:
        FilterData: Filtered data, of the type of ``values``. A ``Signal``
            result has the method ``"m3resp.processing.filters.notch_filter"``.

    Raises:
        ValueError: If a series of values has NaN or infinite values at some
            samples only.
    """
    scipy_signal = _scipy_signal()
    sample_frequency = _sample_frequency_of(
        values, sample_frequency, axis, function="notch_filter"
    )
    b_notch, a_notch = scipy_signal.iirnotch(
        frequency,
        quality_factor,
        sample_frequency,
    )
    return _run_filter(
        values,
        axis=axis,
        function="notch_filter",
        name=name,
        captures=None,
        apply=lambda data: scipy_signal.filtfilt(b_notch, a_notch, data, axis=axis),
    )


def harmonic_notch_filter[FilterData: np.ndarray | TimeSeries](
    values: FilterData,
    *,
    base_frequency: float,
    sample_frequency: float | None = None,
    max_frequency: float | None = None,
    distance: float | None = None,
    order: int = 4,
    quality_factor: float = 30.0,
    axis: int = 0,
    name: str | None = None,
    captures: dict[str, Any] | None = None,
) -> FilterData:
    """Apply notch or band-stop filtering at harmonics of a base frequency.

    Args:
        values (FilterData): A numpy array or a ``Signal``; see
            `butterworth_filter`.
        base_frequency (float): Base frequency of the harmonics.
        sample_frequency (float | None): Sampling rate in Hz. Needed for an
            array; a ``Signal`` gives its own.
        max_frequency (float, optional): Maximum frequency to filter.
            If None (default), the Nyquist frequency is used.
        distance (float, optional): Distance from the harmonic to the cutoff frequency.
            If None (default), a single notch is applied at each harmonic;
            otherwise a band-stop filter from harmonic - distance to
            harmonic + distance.
        order (int): Order of the band-stop filter. Used only when `distance`
            is set.
        quality_factor (float): Quality factor of the notch filter. Used only
            when `distance` is None.
        axis (int): Time axis of an array.
        name (str | None): Name of the filtered ``Signal``. None keeps the
            name of ``values``.
        captures (dict, optional): Dictionary to store captured values:
            unfiltered_data and filtered_data, and with `distance` also
            sample_frequency and one (low, high) pair per band in
            frequency_bands. If None (default), no values will be captured.

    Returns:
        FilterData: Filtered data, of the type of ``values``. A ``Signal``
            result has the method
            ``"m3resp.processing.filters.harmonic_notch_filter"``.

    Raises:
        ValueError: If ``base_frequency`` is 0 or below, or if a series of
            values has NaN or infinite values at some samples only.
    """
    if base_frequency <= 0:
        msg = "base_frequency must be positive"
        raise ValueError(msg)
    scipy_signal = _scipy_signal()
    sample_frequency = _sample_frequency_of(
        values, sample_frequency, axis, function="harmonic_notch_filter"
    )
    if distance is not None:
        _validate_common_filter_arguments(
            sample_frequency=sample_frequency, order=order
        )
        _warn_for_high_order(order)

    # One filter per harmonic, each applied to the result of the one before.
    steps: list[Callable[[np.ndarray], np.ndarray]] = []
    nyquist = sample_frequency / 2
    stop_frequency = min(max_frequency or nyquist, nyquist)
    harmonic_i = 1
    harmonic = harmonic_i * base_frequency
    while harmonic < stop_frequency:
        if distance is None:
            b_notch, a_notch = scipy_signal.iirnotch(
                harmonic, quality_factor, sample_frequency
            )
            steps.append(partial(scipy_signal.filtfilt, b_notch, a_notch, axis=axis))
        else:
            low = max(harmonic - distance, np.finfo(float).eps)
            high = min(harmonic + distance, nyquist - np.finfo(float).eps)
            if low < high:
                sos = _butterworth_sos(
                    scipy_signal, "bandstop", (low, high), sample_frequency, order
                )
                capture_value(
                    captures, "frequency_bands", (low, high), append_to_list=True
                )
                steps.append(partial(scipy_signal.sosfiltfilt, sos, axis=axis))
        harmonic_i += 1
        harmonic = harmonic_i * base_frequency

    def apply(data: np.ndarray) -> np.ndarray:
        for step in steps:
            data = step(data)
        return data

    filtered = _run_filter(
        values,
        axis=axis,
        function="harmonic_notch_filter",
        name=name,
        captures=captures,
        apply=apply,
    )
    if distance is not None:
        capture_value(captures, "sample_frequency", sample_frequency)
    return filtered


def compute_power_loss(
    original: np.ndarray,
    processed: np.ndarray,
    *,
    original_frequency: float,
    processed_frequency: float,
    n_segment: int | None = None,
    percent_overlap: float = 25,
) -> float:
    """Compute percentage power loss after processing.

    Args:
        original (numpy.ndarray): Original data.
        processed (numpy.ndarray): Processed data.
        original_frequency (float): Sampling frequency of the original data.
        processed_frequency (float): Sampling frequency of the processed data.
        n_segment (int, optional): Width of the window for Welch's method in samples.
            If None, it is set to half the sampling frequency.
        percent_overlap (float): Overlap between segments, as a percentage of
            the original sampling frequency (not of `n_segment`), matching
            ReSurfEMG. With the default `n_segment` of fs/2, the default of 25
            gives segments that overlap by half. Defaults to 25.

    Returns:
        float: Percentage power loss after processing.
    """
    scipy_signal = _scipy_signal()
    if n_segment is None:
        n_segment = int(original_frequency) // 2
    noverlap = int(percent_overlap / 100 * original_frequency)

    _, original_density = scipy_signal.welch(
        original,
        original_frequency,
        nperseg=n_segment,
        noverlap=noverlap,
    )
    _, processed_density = scipy_signal.welch(
        processed,
        processed_frequency,
        nperseg=n_segment,
        noverlap=noverlap,
    )
    return float(100 * (1 - (np.sum(processed_density) / np.sum(original_density))))


def _normalize_cutoff_frequency(
    filter_type: ButterworthFilterType,
    cutoff_frequency: float | Sequence[float],
) -> float | tuple[float, float]:
    """Convert numeric cutoffs to one float or a two-float tuple.

    Raises TypeError for invalid numeric types and ValueError for a sequence
    whose length differs from two. Frequency limits are checked by SciPy.
    """

    if filter_type in {"lowpass", "highpass"}:
        if not _is_number(cutoff_frequency):
            msg = "cutoff_frequency must be numeric for low/high pass"
            raise TypeError(msg)
        return float(cutoff_frequency)

    if isinstance(cutoff_frequency, np.ndarray):
        cutoff_frequency = cutoff_frequency.tolist()
    if not isinstance(cutoff_frequency, Sequence) or isinstance(
        cutoff_frequency,
        str | bytes,
    ):
        msg = "cutoff_frequency must be a two-value sequence"
        raise TypeError(msg)
    if len(cutoff_frequency) != 2:
        msg = "cutoff_frequency must contain two values"
        raise ValueError(msg)
    low, high = cutoff_frequency
    if not _is_number(low) or not _is_number(high):
        msg_0 = "cutoff_frequency values must be numeric"
        raise TypeError(msg_0)
    return (float(low), float(high))


def _validate_common_filter_arguments(
    *,
    sample_frequency: float,
    order: int,
) -> None:
    """Require a positive integer order and a positive numeric sampling rate.

    Raises TypeError for invalid types, including boolean values, and
    ValueError for zero or negative values.
    """

    if not _is_whole_number(order):
        msg = "order must be a whole number"
        raise TypeError(msg)
    if order < 1:
        msg = f"The Butterworth order must be 1 or more, got {order}."
        raise ValueError(msg)
    if not _is_number(sample_frequency):
        msg = "sample_frequency must be numeric"
        raise TypeError(msg)
    if sample_frequency <= 0:
        msg_0 = "sample_frequency must be positive"
        raise ValueError(msg_0)


def _is_number(value: Any) -> TypeGuard[float]:
    """Return True for Python and numpy numbers, but not for True or False."""
    return isinstance(value, Real) and not isinstance(value, bool | np.bool_)


def _is_whole_number(value: Any) -> TypeGuard[int]:
    """Return True for Python and numpy whole numbers, but not for True or False."""
    return isinstance(value, Integral) and not isinstance(value, bool | np.bool_)


def _capture_butterworth_parameters(
    captures: dict[str, Any] | None,
    filter_type: ButterworthFilterType,
    cutoff: float | tuple[float, float],
) -> None:
    """Record the filter's cutoff frequencies in Hz when captures is supplied."""

    match filter_type:
        case "lowpass":
            capture_value(captures, "low_pass_frequency", cutoff)
        case "highpass":
            capture_value(captures, "high_pass_frequency", cutoff)
        case "bandpass":
            if not isinstance(cutoff, tuple):
                msg = "bandpass cutoff must be (low, high)"
                raise TypeError(msg)
            capture_value(captures, "low_pass_frequency", cutoff[1])
            capture_value(captures, "high_pass_frequency", cutoff[0])
        case "bandstop":
            capture_value(captures, "frequency_bands", cutoff, append_to_list=True)


def _scipy_signal() -> Any:
    try:
        from scipy import signal
    except ImportError as exc:
        msg = (
            "Filtering requires SciPy. Install `scipy` to use "
            "`m3resp.processing.filters`."
        )
        raise OptionalDependencyError(msg) from exc
    return signal


def _sample_frequency_of(
    values: Any,
    sample_frequency: float | None,
    axis: int,
    *,
    function: str,
) -> float:
    """Return the sampling rate of the data to filter, in Hz.

    Args:
        values (Any): A numpy array or a ``TimeSeries``.
        sample_frequency (float | None): The sampling rate given by the
            caller.
        axis (int): The time axis given by the caller.
        function (str): Name of the filter, for messages.

    Returns:
        float: ``sample_frequency`` for an array; the sampling rate of the
            ``TimeSeries`` for a ``TimeSeries``.

    Raises:
        ValueError: If an array comes without ``sample_frequency``, if a
            ``TimeSeries`` has no sampling rate, if the given rate differs
            from the rate of the ``TimeSeries``, or if ``axis`` is not 0 for
            a ``TimeSeries``.
    """

    if not isinstance(values, TimeSeries):
        if sample_frequency is None:
            msg = f"{function} needs sample_frequency (in Hz) to filter an array."
            raise ValueError(msg)
        return sample_frequency

    if axis != 0:
        msg = (
            f"{function}: a {type(values).__name__} has time along the first "
            f"axis, so axis must be 0, got {axis}."
        )
        raise ValueError(msg)
    own = values.sample_frequency
    if not own:
        msg = (
            f"{function} needs the samples per second of {values.name!r} "
            "(sample_frequency)."
        )
        raise ValueError(msg)
    if (
        sample_frequency is not None
        and _is_number(sample_frequency)
        and not math.isclose(float(sample_frequency), float(own))
    ):
        msg = (
            f"{function}: sample_frequency={sample_frequency} differs from the "
            f"sample frequency of {values.name!r} ({own} Hz). Leave "
            "sample_frequency out to use the one of the data."
        )
        raise ValueError(msg)
    return own


def _run_filter(
    values: Any,
    *,
    axis: int,
    function: str,
    name: str | None,
    captures: dict[str, Any] | None,
    apply: Callable[[np.ndarray], np.ndarray],
) -> Any:
    """Run a filter on an array or on the values of a ``TimeSeries``.

    Args:
        values (Any): A numpy array, or a ``TimeSeries`` with time along the
            first axis.
        axis (int): The time axis of the values.
        function (str): Name of the filter, for messages and for the
            ``method`` of a filtered ``Signal``.
        name (str | None): Name of a filtered ``TimeSeries``; None keeps the
            name of ``values``.
        captures (dict[str, Any] | None): When a dictionary, it receives the
            data before and after the filter as ``unfiltered_data`` and
            ``filtered_data``.
        apply (Callable[[numpy.ndarray], numpy.ndarray]): The filter, run
            along ``axis``.

    Returns:
        Any: An array for an array; a ``TimeSeries`` of the type of
            ``values`` for a ``TimeSeries``.
    """

    if isinstance(values, TimeSeries):
        warn_for_uneven_time_axis(values.time, function=function)
        filtered_values = _filter_keeping_empty_series(
            np.asarray(values.values), axis=0, function=function, apply=apply
        )
        changes: dict[str, Any] = {
            "values": filtered_values,
            "time": np.copy(values.time),
            "name": values.name if name is None else name,
            "metadata": dict(values.metadata),
        }
        if isinstance(values, Signal):
            changes["processing_state"] = "intermediate"
            changes["method"] = _METHOD_PREFIX + function
        filtered: Any = dataclasses.replace(values, **changes)
        capture_value(captures, "unfiltered_data", values)
    else:
        data = np.asarray(values)
        filtered = _filter_keeping_empty_series(
            data, axis=axis, function=function, apply=apply
        )
        capture_value(captures, "unfiltered_data", data)
    capture_value(captures, "filtered_data", filtered)
    return filtered


def _filter_keeping_empty_series(
    values: np.ndarray,
    *,
    axis: int,
    function: str,
    apply: Callable[[np.ndarray], np.ndarray],
) -> np.ndarray:
    """Filter each series of values along ``axis``; empty series stay NaN.

    A series is the values of one channel or one pixel along time. A series
    with NaN at every sample (for example a pixel outside the electrode
    plane) is set to 0 during the filter and back to NaN in the result. The
    filter runs on each series on its own, so the 0 values cannot reach
    another series.

    Args:
        values (numpy.ndarray): The values, time along ``axis``.
        axis (int): The time axis.
        function (str): Name of the filter, for messages.
        apply (Callable[[numpy.ndarray], numpy.ndarray]): The filter, run
            along ``axis``.

    Returns:
        numpy.ndarray: The filtered values, NaN in the empty series.

    Raises:
        ValueError: If a series has NaN or infinite values at some samples
            only.
    """

    finite = np.isfinite(values)
    if finite.all():
        return np.asarray(apply(values))

    # Put time first and each series in one column.
    time_first_shape = np.moveaxis(values, axis, 0).shape
    n_samples = time_first_shape[0]
    by_series = np.moveaxis(values, axis, 0).reshape(n_samples, -1)
    empty = np.isnan(by_series).all(axis=0)
    partly = ~np.isfinite(by_series).all(axis=0) & ~empty
    if partly.any():
        if len(time_first_shape) > 1:
            examples = ", ".join(
                "(" + ", ".join(str(int(index)) for index in position) + ")"
                for position in np.argwhere(partly.reshape(time_first_shape[1:]))[:5]
            )
            where = f"{int(partly.sum())} series (for example at {examples}) have"
        else:
            where = "the data has"
        msg = (
            f"{function}: {where} NaN or infinite values at some samples only. "
            "A filter cannot run over such a gap. Fill the gap or remove the "
            "series first. A series with NaN at every sample stays NaN."
        )
        raise ValueError(msg)

    filled = by_series.copy()
    filled[:, empty] = 0.0
    filtered = np.array(
        apply(np.moveaxis(filled.reshape(time_first_shape), 0, axis)), copy=True
    )
    empty_mask = np.broadcast_to(empty.reshape(time_first_shape[1:]), time_first_shape)
    filtered[np.moveaxis(empty_mask, 0, axis)] = np.nan
    return filtered


def _butterworth_sos(
    scipy_signal: Any,
    filter_type: ButterworthFilterType,
    cutoff: float | tuple[float, float],
    sample_frequency: float,
    order: int,
) -> np.ndarray:
    """Return the second-order sections of a digital Butterworth filter."""

    return scipy_signal.butter(
        N=order,
        Wn=cutoff,
        btype=filter_type,
        fs=sample_frequency,
        analog=False,
        output="sos",
    )


def _warn_for_high_order(order: int) -> None:
    """Warn when the Butterworth order is above ``MAX_BUTTERWORTH_ORDER``."""

    if order > MAX_BUTTERWORTH_ORDER:
        warnings.warn(
            f"A Butterworth order of {order} is above {MAX_BUTTERWORTH_ORDER}. "
            f"The filter runs forwards and backwards, so the effective order is "
            f"{2 * order}, which can give unstable results. Check the filtered "
            "data.",
            FilterSettingWarning,
            skip_file_prefixes=(str(Path(__file__).parent),),
        )
