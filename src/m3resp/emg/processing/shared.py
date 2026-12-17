"""Shared constants/helpers for the emg processing modules.

---------------------------------------------------------------------------
Provenance
----------
Portions of this module are derived from ReSurfEMG.

    Source:     https://github.com/resurfemg-org/ReSurfEMG
    Revision:   m3resp-integration (c63668689030e4581d5f985e7d09d3a8c01e7a77)
    Original:   resurfemg/helper_functions/math_operations.py::bell_curve;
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

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

import numpy as np

from m3resp.core.exceptions import (
    UnresolvedChannelError,
)
from m3resp.data.event_data import IntervalData
from m3resp.data.events import BreathEvent, Event
from m3resp.data.signals import Signal

if TYPE_CHECKING:
    from collections.abc import Sequence


EMG_PROCESSING_DEFAULT_PARAMETERS = {
    "baseline_window_seconds": 7.5,
    "baseline_step_seconds": 0.2,
    "baseline_percentile": 33.0,
    "ventilator_breath_width_seconds": 0.1,
    "slope_window_seconds": 0.5,
    "aub_window_seconds": 5.0,
}


BASELINE_FUNCTIONS = {
    "baseline": {
        "moving_baseline": True,
        "slopesum_baseline": True,
    }
}

EMG_EVENT_DETECTION_FUNCTIONS = {
    "event_detection": {
        "onoffpeak_baseline_crossing": True,
        "onoffpeak_slope_extrapolation": True,
    }
}
VENTILATOR_EVENT_DETECTION_FUNCTIONS = {
    "event_detection": {
        "detect_ventilator_breath": True,
        "find_occluded_breaths": True,
    }
}

VENTILATOR_QUALITY_ASSESSMENT_FUNCTIONS = {
    "quality_assessment": {
        "detect_non_consecutive_manoeuvres": True,
        "evaluate_respiratory_rates": True,
        "ventilator_respiratory_rate": True,
    }
}
MULTIMODAL_QUALITY_ASSESSMENT_FUNCTIONS = {
    "quality_assessment": {
        "evaluate_event_timing": True,
        "evaluate_respiratory_rates": True,
    }
}

EMG_QUALITY_ASSESSMENT_FUNCTIONS = {
    "quality_assessment": {
        "snr_pseudo": True,
        "percentage_under_baseline": True,
        "detect_local_high_aub": True,
        "detect_extreme_time_products": True,
        "evaluate_bell_curve_error": True,
        "evaluate_event_timing": True,
        "evaluate_respiratory_rates": True,
        "interpeak_distance": True,
    }
}

FEATURES_FUNCTIONS = {
    "features": {
        "amplitude": True,
        "area_under_baseline": True,
        "pseudo_slope": True,
        "time_to_peak": True,
        "time_product": True,
        "respiratory_rate": True,
    }
}


def _event_to_index_array(events: Sequence[Event]) -> np.ndarray:
    """Convert a list of Event objects to a 1D array of their sample indices."""
    return np.array([event.sample_index for event in events], dtype=int)


def peak_indices_from_events(
    events: Sequence[BreathEvent] | None, fs: float, *, first_time: float = 0.0
) -> list[int]:
    """Get the sample indices of the peak times of `events` at sampling rate `fs`.

    `first_time` is the time of sample 0 of the signal, in seconds: after
    `M3Session.slice_emg` the EMG keeps its original times (see
    `_first_time`).
    """
    if events is None:
        return []
    return [
        int((event.extremum_time - first_time) * fs)
        for event in events
        if event.extremum_time is not None
    ]


def _first_time(signal: Signal) -> float:
    """Time of the first sample of `signal`, in seconds; 0.0 without samples.

    0 for a loaded EMG file. After `M3Session.slice_emg` the EMG keeps its
    original times, as EIT does, so an event at sample ``i`` is at
    ``_first_time(signal) + i / fs``.
    """
    time = np.asarray(signal.time, dtype=float)
    return float(time[0]) if time.size else 0.0


def _derived_name(signal: Signal, suffix: str) -> str:
    """Name of a trace computed from ``signal``: ``<channel>_<suffix>``.

    Uses the channel, not the name, so a chain of steps gives
    ``EMGdi_envelope`` rather than ``EMGdi_bandpass_filtered_envelope``.
    """
    return f"{signal.channel or signal.name}_{suffix}"


def _signal_by_channel(signals: Mapping[str, Signal], channel: str | int) -> Signal:
    """The Signal named ``channel`` (its key), or at position ``channel`` in file order.

    Raises:
        UnresolvedChannelError: If there is no such channel.
    """
    keys = list(signals)
    if isinstance(channel, int):
        if 0 <= channel < len(keys):
            return signals[keys[channel]]
    elif channel in signals:
        return signals[channel]
    msg = (
        f"No EMG channel {channel!r}; this recording has "
        + ", ".join(f"{index} ({key!r})" for index, key in enumerate(keys))
        + "."
    )
    raise UnresolvedChannelError(msg)


def _require_emg_recording(recording: Any) -> None:
    if not isinstance(recording, dict) or "array" not in recording:
        msg = "EMG preprocessing expects a ReSurfEMG recording dict."
        raise TypeError(msg)
    if "metadata" not in recording:
        msg = "EMG preprocessing expects recording metadata."
        raise TypeError(msg)


def _convert_to_1d_array(value: np.ndarray) -> np.ndarray:
    array = np.asarray(value)
    if not array.ndim:
        return array.reshape(1)
    return array.squeeze() if array.ndim > 1 else array


def _require_1d_array(name: str, value: np.ndarray) -> np.ndarray:
    array = np.asarray(value, dtype=float)
    if array.ndim != 1:
        msg = f"{name} must be a 1D array; got shape {array.shape}."
        raise ValueError(msg)
    return array


def _require_index_array(name: str, value: np.ndarray) -> np.ndarray:
    array = np.asarray(value)
    if array.ndim != 1:
        msg = f"{name} must be a 1D array of indices; got shape {array.shape}."
        raise ValueError(msg)
    return array.astype(int)


def _require_positive_int(name: str, value: int) -> None:
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        msg = f"{name} must be a positive integer; got {value!r}."
        raise ValueError(msg)


def _require_percentile(name: str, value: float) -> None:
    if not (0.0 <= float(value) <= 100.0):
        msg = f"{name} must be between 0 and 100; got {value!r}."
        raise ValueError(msg)


def _require_finite_positive(name: str, value: float) -> None:
    if not np.isfinite(value) or value <= 0:
        msg = f"{name} must be a finite, positive number; got {value!r}."
        raise ValueError(msg)


def _require_equal_length(*named_arrays: tuple[str, np.ndarray]) -> None:
    lengths = {name: len(array) for name, array in named_arrays}
    if len(set(lengths.values())) > 1:
        msg = f"Arrays must have equal length; got {lengths}."
        raise ValueError(msg)


def _mask_invalid(values: np.ndarray, validity: np.ndarray) -> np.ndarray:
    """[NOT APPROVED] Mask invalid values with NaNs.

    Replace entries at invalid breath positions with NaN, preserving
    array length/index alignment with `peak_indices`.

    `valid_peaks` (from `onoff_from_baseline_crossings`) flags breaths
    whose onset/offset window overlaps a neighboring breath or was never found;
    letting those through unmasked would make an overlapping/degenerate
    window masquerade as a real measurement.
    """
    array = np.array(values, dtype=float, copy=True)
    valid = np.asarray(validity, dtype=bool)
    _require_equal_length(("values", array), ("validity", valid))
    array[~valid] = np.nan
    return array


def _require_integer_valued_sample_frequency(sample_frequency: float | None) -> int:
    """Normalize the sample frequency to integer type.

    Converts the sample frequency to integer type, for use in methods that require
    an exact integer value (e.g., for pandas rolling window calculations).

    Raises a ValueError if the sample frequency is not a finite positive number
    or if it is not an exact integer value.
    """
    if sample_frequency is None:
        raise ValueError("sample_frequency cannot be None.")
    if not np.isfinite(sample_frequency) or sample_frequency <= 0:
        msg = f"sample_frequency must be finite and positive; got {sample_frequency!r}."
        raise ValueError(msg)
    if float(sample_frequency).is_integer():
        return int(sample_frequency)
    msg = (
        "sample_frequency must be an exact integer value for this operation;"
        f" got {sample_frequency!r}."
    )
    raise ValueError(msg)


def _breaths_to_indices_arrays(
    emg_breaths: Sequence[BreathEvent] | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """convert a sequence of EMG breath events to arrays of start,
    extremum and end indices"""
    starts: np.ndarray = (
        np.asarray([p.start_index for p in emg_breaths], dtype=int)
        if emg_breaths
        else np.asarray([], dtype=int)
    )
    ends: np.ndarray = (
        np.asarray([p.end_index for p in emg_breaths], dtype=int)
        if emg_breaths
        else np.asarray([], dtype=int)
    )
    extrema: np.ndarray = (
        np.asarray([p.extremum_index for p in emg_breaths], dtype=int)
        if emg_breaths
        else np.asarray([], dtype=int)
    )

    return (starts, extrema, ends)


#: Channel names that mark a heart (ECG) reference channel rather than EMG.
_ECG_LABELS = ("ecg", "ekg")


def _choose_ecg_channel(labels: Sequence[str]) -> list[int] | None:
    """Pick the ECG channel to gate when the user did not name one.

    Search for channel(s) whose name says ECG/EKG.
    """
    names = list(labels)

    candidates = [
        index
        for index, name in enumerate(names)
        if str(name).strip().lower() in _ECG_LABELS
    ]
    if len(candidates) >= 1:
        return candidates
    return None


def _choose_emg_channel(n_channels: int, labels: Sequence[str] | None) -> int:
    """Pick the EMG channel to analyse when the user did not name one.

    - A recording with one channel: that channel.
    - Otherwise, channels whose name says ECG/EKG are left out. If exactly one
      channel is left, that one is used.
    - Otherwise it is unclear which channel is the breathing muscle, so this
      raises `UnresolvedChannelError` and asks for ``channel=`` instead of
      guessing.
    """
    if n_channels == 1:
        return 0
    names = list(labels or [])
    if len(names) == n_channels:
        candidates = [
            index
            for index, name in enumerate(names)
            if str(name).strip().lower() not in _ECG_LABELS
        ]
        if len(candidates) == 1:
            return candidates[0]
    channel_list = ", ".join(
        f"{index} ({names[index]!r})" if index < len(names) else str(index)
        for index in range(n_channels)
    )

    msg = (
        f"This EMG recording has {n_channels} channels ({channel_list}) and it is "
        "not clear which one is the breathing muscle. Pass the channel number, "
        "for example preprocess_emg(channel=1), or "
        'run_pipeline("emg", config={"preprocess": {"channel": 1}}).'
    )
    raise UnresolvedChannelError(msg)


def _input_signal_array(signal: Signal) -> np.ndarray:
    if not isinstance(signal, Signal):
        raise TypeError(f"Expected a Signal, got {type(signal).__name__}.")
    values = np.asarray(signal.values, dtype=float)
    if values.ndim != 1:
        raise ValueError(f"Expected a 1D signal, got {values.ndim}D.")
    return values


def _input_interval_values(data: IntervalData) -> np.ndarray:
    """Return the per-interval values of `data` as a 1D float array."""
    if not isinstance(data, IntervalData):
        raise TypeError(f"Expected an IntervalData, got {type(data).__name__}.")
    if data.values is None:
        raise ValueError(f"IntervalData {data.name!r} has no values.")
    values = np.asarray(data.values, dtype=float)
    if values.ndim != 1:
        raise ValueError(
            f"Expected one scalar per interval in {data.name!r}, got {values.ndim}D."
        )
    return values
