"""Registered EMG steps: breath onset/offset detection and the interpeak check."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import m3resp.emg.processing as emg_processing
from m3resp.core.session import M3Session
from m3resp.data import BreathEvent, QualityFlag
from m3resp.emg.processing.breath_detection import (
    DEFAULT_SLOPE_WINDOW_SECONDS,
    BoundaryMethod,
)
from m3resp.emg.processing.quality import DEFAULT_INTERPEAK_THRESHOLD
from m3resp.workflows.registry import StepArtifact, StepParameter, register_step

from ._shared import (
    _SESSION_ARTIFACT,
    EMG_SIGNAL,
    _as_breaths,
    _as_events,
    _as_optional_signal,
    _as_signal,
    _require_positive,
    _step_provenance,
    _store_flags,
    _tag_flags,
)

_ENVELOPE_INPUT = StepArtifact(
    name="envelope",
    artifact_type=EMG_SIGNAL,
    default_context_key="emg_envelope",
    description="EMG envelope from 'emg.envelope'.",
)

_BREATHS_INPUT = StepArtifact(
    name="breaths",
    artifact_type="breath_event_list",
    default_context_key="emg_breath_events",
    description="EMG breaths from 'emg.detect_breaths'.",
)

_EVENT_KEY_PARAMETER = StepParameter(
    name="event_key",
    value_type="string",
    default="emg_breaths",
    description="Name the breaths are stored under in session.events; the breaths with their start and end replace the ones there.",
    advanced=True,
)

_BOUNDARY_OUTPUTS = (
    StepArtifact(
        name="emg_breath_events",
        artifact_type="breath_event_list",
        description="The same breaths, in the same order, with start and end set. metadata['boundaries_valid'] is False for a breath whose start or end was not found or overlaps a neighbour.",
    ),
    StepArtifact(
        name="start_end_validity_flags",
        artifact_type="quality_flag_list",
        description="One QualityFlag 'start_end_validity' per breath: passed when the start and end were found and do not overlap a neighbouring breath.",
    ),
)


def _validity_flags(breaths: Sequence[BreathEvent]) -> list[QualityFlag]:
    """One ``start_end_validity`` flag per breath, from its boundary metadata.

    The features of a breath with a failed flag are still computed; the flag
    marks it, and ``emg.remove_invalid_breaths`` can leave it out.
    """

    return [
        QualityFlag(
            name="start_end_validity",
            passed=bool(breath.metadata.get("boundaries_valid", False)),
            severity="warning",
            modality="emg",
            category="electrical_potential",
            signal_name=breath.signal_name,
            breath_id=str(position),
            start_time=breath.start_time,
            end_time=breath.end_time,
            metadata={
                key: breath.metadata.get(key)
                for key in (
                    "boundary_method",
                    "valid_start",
                    "valid_end",
                    "detected_start_index",
                    "detected_end_index",
                )
            },
        )
        for position, breath in enumerate(breaths)
    ]


def _with_boundaries(
    envelope: Any,
    breaths: Any,
    *,
    session: M3Session,
    step: str,
    method: BoundaryMethod,
    event_key: str,
    baseline: Any = None,
    slope_window_seconds: float = DEFAULT_SLOPE_WINDOW_SECONDS,
) -> dict[str, Any]:
    """Run onset/offset detection and store the breaths and the flags."""

    trace = _as_signal(envelope, name="envelope", step=step)
    baseline_signal = _as_optional_signal(baseline, name="baseline", step=step)
    captures: dict[str, Any] = {}
    bounded = emg_processing.detect_breath_boundaries(
        trace,
        _as_breaths(breaths, name="breaths", step=step),
        baseline=baseline_signal,
        method=method,
        slope_window_seconds=slope_window_seconds,
        captures=captures,
    )
    parameters: dict[str, Any] = {"envelope": trace.name, "event_key": event_key}
    if baseline_signal is not None:
        parameters["baseline"] = baseline_signal.name
    if method == "slope_extrapolation":
        parameters["slope_window_seconds"] = slope_window_seconds
        parameters["slope_window_samples"] = captures.get("slope_window_samples")
    provenance = _step_provenance(
        source_function="m3resp.emg.processing.detect_breath_boundaries",
        implementation="m3resp.emg.processing.breath_detection",
        operation=step,
        parameters={"method": method, **parameters},
    )
    flags = _tag_flags(_validity_flags(bounded), provenance)
    stored = session.add_events(event_key, bounded)
    _store_flags(session, flags)
    return {
        "emg_breath_events": stored,
        "start_end_validity_flags": flags,
        "_provenance": provenance,
    }


@register_step(
    "emg.onoffpeak_baseline_crossing",
    reads={
        "envelope": "emg_envelope",
        "breaths": "emg_breath_events",
        "baseline": "baseline",
        "session": "session",
    },
    writes=("emg_breath_events", "start_end_validity_flags"),
    replaces=("emg_breath_events",),
    summary="Find the start and end of each EMG breath where the envelope crosses the baseline.",
    description="Set the start (onset) and end (offset) of each EMG breath where the envelope crosses the baseline before and after the peak (m3resp.emg.processing.detect_breath_boundaries). Gives a 'start_end_validity' flag per breath.",
    category="detection",
    modality="emg",
    session_writes=("session.events.emg_breaths", "session.quality"),
    alternatives=("emg.onoffpeak_slope_extrapolation",),
    input_artifacts=(
        _ENVELOPE_INPUT,
        _BREATHS_INPUT,
        StepArtifact(
            name="baseline",
            artifact_type=EMG_SIGNAL,
            default_context_key="baseline",
            description="Baseline of the envelope from 'emg.moving_baseline' or 'emg.slopesum_baseline'.",
        ),
        _SESSION_ARTIFACT,
    ),
    parameters=(_EVENT_KEY_PARAMETER,),
    output_artifacts=_BOUNDARY_OUTPUTS,
    record=True,
)
def onoffpeak_baseline_crossing(
    envelope: Any,
    breaths: Any,
    baseline: Any,
    *,
    session: M3Session,
    event_key: str = "emg_breaths",
) -> dict[str, Any]:
    """Find the start and end of each breath where the envelope crosses the baseline.

    Args:
        envelope (Any): The EMG envelope, a ``Signal``.
        breaths (Any): The EMG breaths, a list of ``BreathEvent``s.
        baseline (Any): The baseline of the envelope, a ``Signal``.
        session (M3Session): Session that stores the breaths under
            ``session.events[event_key]`` and the flags in
            ``session.quality``.
        event_key (str): Name of the breaths in ``session.events``.

    Returns:
        dict[str, Any]: ``emg_breath_events``, the breaths with start and
            end, and ``start_end_validity_flags``, one flag per breath.

    Raises:
        TypeError: If an input has the wrong type.
    """

    return _with_boundaries(
        envelope,
        breaths,
        session=session,
        step="emg.onoffpeak_baseline_crossing",
        method="baseline_crossing",
        event_key=event_key,
        baseline=_as_signal(
            baseline, name="baseline", step="emg.onoffpeak_baseline_crossing"
        ),
    )


@register_step(
    "emg.onoffpeak_slope_extrapolation",
    reads={
        "envelope": "emg_envelope",
        "breaths": "emg_breath_events",
        "session": "session",
    },
    writes=("emg_breath_events", "start_end_validity_flags"),
    replaces=("emg_breath_events",),
    summary="Find the start and end of each EMG breath by extending the steepest slopes.",
    description="Set the start (onset) and end (offset) of each EMG breath where the steepest rise before the peak and the steepest fall after it, extended as straight lines, reach zero (m3resp.emg.processing.detect_breath_boundaries). Gives a 'start_end_validity' flag per breath.",
    category="detection",
    modality="emg",
    session_writes=("session.events.emg_breaths", "session.quality"),
    alternatives=("emg.onoffpeak_baseline_crossing",),
    input_artifacts=(_ENVELOPE_INPUT, _BREATHS_INPUT, _SESSION_ARTIFACT),
    parameters=(
        StepParameter(
            name="slope_window_seconds",
            value_type="number",
            default=DEFAULT_SLOPE_WINDOW_SECONDS,
            unit="s",
            minimum=0,
            description="Window around each peak in which the steepest slope is searched.",
        ),
        _EVENT_KEY_PARAMETER,
    ),
    output_artifacts=_BOUNDARY_OUTPUTS,
    record=True,
)
def onoffpeak_slope_extrapolation(
    envelope: Any,
    breaths: Any,
    *,
    session: M3Session,
    slope_window_seconds: float = DEFAULT_SLOPE_WINDOW_SECONDS,
    event_key: str = "emg_breaths",
) -> dict[str, Any]:
    """Find the start and end of each breath by extending the steepest slopes.

    Args:
        envelope (Any): The EMG envelope, a ``Signal``.
        breaths (Any): The EMG breaths, a list of ``BreathEvent``s.
        session (M3Session): Session that stores the breaths under
            ``session.events[event_key]`` and the flags in
            ``session.quality``.
        slope_window_seconds (float): Window around each peak in which the
            steepest slope is searched, in seconds.
        event_key (str): Name of the breaths in ``session.events``.

    Returns:
        dict[str, Any]: ``emg_breath_events``, the breaths with start and
            end, and ``start_end_validity_flags``, one flag per breath.

    Raises:
        TypeError: If an input has the wrong type.
        ValueError: If ``slope_window_seconds`` is not above 0.
    """

    step = "emg.onoffpeak_slope_extrapolation"
    _require_positive("slope_window_seconds", slope_window_seconds, step=step)
    return _with_boundaries(
        envelope,
        breaths,
        session=session,
        step=step,
        method="slope_extrapolation",
        event_key=event_key,
        slope_window_seconds=slope_window_seconds,
    )


@register_step(
    "emg.interpeak_dist",
    reads={
        "ecg_peaks": "ecg_peaks",
        "breaths": "emg_breath_events",
        "session": "session",
    },
    writes=("interpeak_dist_flag",),
    summary="Check the ratio of the EMG and ECG median peak distances (Warnaar et al. 2024).",
    description="Check that the median distance between EMG breath peaks is at least 'threshold' times the median distance between ECG R peaks, a sign that the breaths are not heartbeats (m3resp.emg.processing.interpeak_distance; Warnaar et al. 2024).",
    category="quality",
    modality="emg",
    session_writes=("session.quality",),
    input_artifacts=(
        StepArtifact(
            name="ecg_peaks",
            artifact_type="event_list",
            default_context_key="ecg_peaks",
            description="ECG R peaks from 'emg.ecg_detect_peaks'.",
        ),
        _BREATHS_INPUT,
        _SESSION_ARTIFACT,
    ),
    parameters=(
        StepParameter(
            name="threshold",
            value_type="number",
            default=DEFAULT_INTERPEAK_THRESHOLD,
            minimum=0,
            description="Minimum ratio of the EMG to the ECG median peak distance.",
        ),
    ),
    output_artifacts=(
        StepArtifact(
            name="interpeak_dist_flag",
            artifact_type="quality_flag",
            description="One QualityFlag 'interpeak_distance' for the recording, with the ratio as its value.",
        ),
    ),
    record=True,
)
def interpeak_dist(
    ecg_peaks: Any,
    breaths: Any,
    *,
    session: M3Session,
    threshold: float = DEFAULT_INTERPEAK_THRESHOLD,
) -> dict[str, Any]:
    """Check the ratio of the EMG and ECG median peak distances.

    Both peak sets must index traces with the same sampling rate.

    Args:
        ecg_peaks (Any): The ECG R peaks, a list of ``Event``s.
        breaths (Any): The EMG breaths, a list of ``BreathEvent``s.
        session (M3Session): Session that receives the flag.
        threshold (float): Minimum ratio of the EMG to the ECG median peak
            distance.

    Returns:
        dict[str, Any]: ``interpeak_dist_flag``, a ``QualityFlag``.

    Raises:
        TypeError: If an input has the wrong type.
        ValueError: If there are fewer than two peaks of either kind.
    """

    step = "emg.interpeak_dist"
    provenance = _step_provenance(
        source_function="m3resp.emg.processing.interpeak_distance",
        implementation="m3resp.emg.processing.quality",
        operation=step,
        parameters={"threshold": threshold},
    )
    flag = emg_processing.interpeak_distance(
        _as_events(ecg_peaks, name="ecg_peaks", step=step),
        _as_breaths(breaths, name="breaths", step=step),
        threshold=threshold,
    )
    flag.metadata.update(provenance)
    session.quality.add(flag)
    return {"interpeak_dist_flag": flag, "_provenance": provenance}
