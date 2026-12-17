"""Default EMG preprocessing and postprocessing functions for the ReSurfEMG workflow.

The original copyright and license notices are retained per Apache-2.0 §4.
Full attribution notice: see top-level NOTICE.md.
---------------------------------------------------------------------------
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from dataclasses import replace
from typing import Any, Literal, get_args

import numpy as np

from m3resp.core.exceptions import UnsupportedWorkflowError
from m3resp.data.events import BreathEvent
from m3resp.data.signals import Signal
from m3resp.processing.captures import capture_value
from m3resp.processing.intervals import onoff_from_baseline_crossings, onoff_from_slope
from m3resp.processing.peaks import detect_emg_breath_peaks

from .shared import (
    _first_time,
    _input_signal_array,
    _require_integer_valued_sample_frequency,
)

MIN_BREATH_WIDTH_SECONDS = 0.2


def detect_breaths(
    signal: Signal,
    baseline: Signal | None = None,
    min_breath_width_seconds: float = MIN_BREATH_WIDTH_SECONDS,
    distance_seconds: float | None = None,
    captures: dict[str, Any] | None = None,
    name: str | None = None,
    **kwargs: Any,
) -> list[BreathEvent]:
    """Detect EMG breaths in an envelope, one `BreathEvent` per peak.

    Args:
        signal (Signal): The EMG envelope.
        baseline (Signal | None): The baseline of the envelope (from
            `moving_baseline` or `slopesum_baseline`). The peak prominence is
            measured above it. None uses zero, with a warning.
        min_breath_width_seconds (float): Minimum width of a peak, in seconds.
        distance_seconds (float | None): Peaks closer than this, in seconds,
            are merged into one breath. None merges none.
        captures (dict[str, Any] | None): Receives the settings in samples.
        name (str | None): ``signal_name`` of the breaths; None gives
            ``"<signal name>_breaths"``.
        **kwargs (Any): Passed on to
            `m3resp.processing.peaks.detect_emg_breath_peaks` (for example
            ``threshold`` or ``prominence_factor``).

    Returns:
        list[BreathEvent]: One breath per peak, with start, peak and end at
            the peak (``metadata["boundaries_measured"]`` False) until
            onset/offset detection measures the start and end.

    Raises:
        UnsupportedWorkflowError: If ``signal`` is not a `Signal`.
        ValueError: If ``signal`` has no sample frequency.
    """

    if not isinstance(signal, Signal) or signal is None:
        msg = (
            "Default EMG breath detection expects processed EMG data from "
            "`preprocess_emg()`. Pass `detector=callable` to normalize "
            "custom detections."
        )
        raise UnsupportedWorkflowError(msg)
    envelope_array = _input_signal_array(signal)
    if baseline is None:
        warnings.warn(
            "EMG baseline not defined; detecting breath peaks relative to "
            "zero. Run `emg.moving_baseline` or `emg.slopesum_baseline` "
            "before `emg.detect_breaths` so the detection threshold "
            "follows the drifting quiet level.",
            UserWarning,
            stacklevel=2,
        )
        baseline_array = np.zeros_like(envelope_array)
    else:
        baseline_array = _input_signal_array(baseline)

    if signal.sample_frequency is None:
        raise ValueError(
            f"detect_breaths needs the samples per second of {signal.name!r} "
            "(sample_frequency)."
        )
    fs = signal.sample_frequency
    min_breath_width_seconds = (
        min_breath_width_seconds
        if min_breath_width_seconds is not None
        else MIN_BREATH_WIDTH_SECONDS
    )
    min_width_samples = max(1, int(min_breath_width_seconds * fs))
    distance_samples = (
        max(1, int(distance_seconds * fs)) if distance_seconds is not None else None
    )

    capture_value(captures, "min_breath_width_seconds", min_breath_width_seconds)
    capture_value(captures, "distance_seconds", distance_seconds)
    capture_value(captures, "sample_frequency", fs)
    capture_value(captures, "distance_samples", distance_samples)
    capture_value(captures, "min_breath_width_samples", min_width_samples)

    peak_indices = detect_emg_breath_peaks(
        envelope_array,
        baseline=baseline_array,
        min_peak_width_samples=min_width_samples,
        distance_samples=distance_samples,
        **kwargs,
    )

    t0 = _first_time(signal)
    return [
        BreathEvent(
            modality="emg",
            start_time=t0 + int(peak_index) / fs,
            end_time=t0 + int(peak_index) / fs,
            extremum_time=t0 + int(peak_index) / fs,
            start_index=int(peak_index),
            end_index=int(peak_index),
            extremum_index=int(peak_index),
            sample_frequency=fs,
            signal_name=name if name is not None else f"{signal.name}_breaths",
            source="m3resp.emg.detect_emg_breaths",
            metadata={
                "boundaries_measured": False,
            },
        )
        for peak_index in peak_indices
    ]


BoundaryMethod = Literal["baseline_crossing", "slope_extrapolation"]
BOUNDARY_METHODS: tuple[BoundaryMethod, ...] = get_args(BoundaryMethod)
DEFAULT_SLOPE_WINDOW_SECONDS = 0.5

_BOUNDARY_SOURCES = {
    "baseline_crossing": "m3resp.processing.intervals.onoff_from_baseline_crossings",
    "slope_extrapolation": "m3resp.processing.intervals.onoff_from_slope",
}


def _breath_peak_indices(
    breaths: Sequence[BreathEvent], sample_frequency: float, first_time: float = 0.0
) -> np.ndarray:
    """The sample index of each breath's peak, from its index or its time.

    `first_time` is the time of sample 0 (see `_first_time`).
    """

    indices = []
    for breath in breaths:
        if breath.extremum_index is not None:
            indices.append(int(breath.extremum_index))
        elif breath.extremum_time is not None:
            indices.append(
                round((breath.extremum_time - first_time) * sample_frequency)
            )
        else:
            msg = "Every breath needs a peak (extremum_index or extremum_time)."
            raise ValueError(msg)
    return np.asarray(indices, dtype=int)


def detect_breath_boundaries(
    envelope: Signal,
    breaths: Sequence[BreathEvent],
    *,
    baseline: Signal | None = None,
    method: BoundaryMethod = "baseline_crossing",
    slope_window_seconds: float = DEFAULT_SLOPE_WINDOW_SECONDS,
    captures: dict[str, Any] | None = None,
) -> list[BreathEvent]:
    """Find the start (onset) and end (offset) of each EMG breath.

    Every breath is kept, in order, so results per breath stay aligned. A
    start after the peak or an end before it is moved to the peak, so the
    breath stays a valid interval; the detector's own index is kept in
    ``metadata["detected_start_index"]`` / ``["detected_end_index"]``.
    ``metadata["boundaries_valid"]`` is False when the detector found no
    valid start or end, or when the breath overlaps a neighbour.

    Args:
        envelope (Signal): The EMG envelope the breaths were found in.
        breaths (Sequence[BreathEvent]): The breaths, each with its peak.
        baseline (Signal | None): The baseline of the envelope. Needed for
            ``"baseline_crossing"``.
        method (BoundaryMethod): ``"baseline_crossing"``: where the envelope
            crosses the baseline before and after the peak.
            ``"slope_extrapolation"``: where the steepest rise and fall near
            the peak, extended as straight lines, reach zero.
        slope_window_seconds (float): Window around each peak in which the
            steepest slope is searched, for ``"slope_extrapolation"``.
        captures (dict[str, Any] | None): Receives ``slope_window_samples``
            for ``"slope_extrapolation"``.

    Returns:
        list[BreathEvent]: Copies of the breaths with start and end set and
            ``metadata["boundaries_measured"]`` True.

    Raises:
        ValueError: If the method is unknown, if ``"baseline_crossing"`` has
            no baseline, or if a breath has no peak.
    """

    if method not in BOUNDARY_METHODS:
        msg = f"method must be one of {BOUNDARY_METHODS}; got {method!r}."
        raise ValueError(msg)
    fs = _require_integer_valued_sample_frequency(envelope.sample_frequency)
    envelope_array = _input_signal_array(envelope)
    breath_list = list(breaths)
    t0 = _first_time(envelope)
    peaks = _breath_peak_indices(breath_list, fs, t0)

    if method == "baseline_crossing":
        if baseline is None:
            msg = (
                "Onset/offset detection by baseline crossing needs the "
                "baseline; run moving_baseline or slopesum_baseline first, "
                "or use method='slope_extrapolation'."
            )
            raise ValueError(msg)
        onoff = onoff_from_baseline_crossings(
            signal=envelope_array,
            baseline=_input_signal_array(baseline),
            peak_indices=peaks,
        )
    else:
        slope_window_samples = max(1, int(slope_window_seconds * fs))
        capture_value(captures, "slope_window_samples", slope_window_samples)
        onoff = onoff_from_slope(
            signal=envelope_array,
            sample_frequency=fs,
            peak_indices=peaks,
            slope_window=slope_window_samples,
        )

    starts, ends, valid_starts, valid_ends, valid_peaks = onoff
    updated: list[BreathEvent] = []
    for breath, peak, start, end, valid_start, valid_end, valid in zip(
        breath_list,
        peaks,
        starts,
        ends,
        valid_starts,
        valid_ends,
        valid_peaks,
        strict=True,
    ):
        start_index = min(int(start), int(peak))
        end_index = max(int(end), int(peak))
        updated.append(
            replace(
                breath,
                start_index=start_index,
                end_index=end_index,
                extremum_index=int(peak),
                start_time=t0 + start_index / fs,
                end_time=t0 + end_index / fs,
                extremum_time=t0 + int(peak) / fs,
                sample_frequency=fs,
                source=_BOUNDARY_SOURCES[method],
                metadata={
                    **breath.metadata,
                    "boundaries_measured": True,
                    "boundary_method": method,
                    "valid_start": bool(valid_start),
                    "valid_end": bool(valid_end),
                    "boundaries_valid": bool(valid),
                    "detected_start_index": int(start),
                    "detected_end_index": int(end),
                },
            )
        )
    return updated
