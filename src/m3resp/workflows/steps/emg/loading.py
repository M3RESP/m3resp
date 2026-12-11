"""Registered EMG steps: loading and breath detection."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import m3resp.emg.processing as emg_processing
from m3resp.core.session import M3Session
from m3resp.emg.processing.breath_detection import MIN_BREATH_WIDTH_SECONDS
from m3resp.workflows.registry import StepArtifact, StepParameter, register_step

from ._shared import (
    _SESSION_ARTIFACT,
    EMG_SIGNAL,
    _as_optional_signal,
    _as_signal,
    _require_positive,
    _step_provenance,
    _store_signal,
)

_LOAD_WRITES = ("emg_recording", "raw_emg_signals")

_LOAD_OUTPUTS = (
    StepArtifact(
        name="emg_recording",
        artifact_type="emg_recording",
        description="The loaded EMGRecording (file details and one raw Signal per channel).",
    ),
    StepArtifact(
        name="raw_emg_signals",
        artifact_type="signal_list",
        description="One raw Signal per channel of the file, in file order.",
    ),
)


@register_step(
    "emg.load",
    reads={"session": "session"},
    writes=_LOAD_WRITES,
    summary="Load an EMG recording into the session.",
    description="Load an EMG recording file (m3resp.emg.io.read_emg_file) and give its channels as raw Signals.",
    category="loading",
    modality="emg",
    session_writes=(
        "session.raw.emg",
        "session.signals",
        # A new recording is not synchronized: its start time is cleared.
        "session.start_times",
        "session.sync_methods",
    ),
    input_artifacts=(_SESSION_ARTIFACT,),
    parameters=(
        StepParameter(
            name="file_path",
            value_type="path",
            required=True,
            path_kind="file",
            description="EMG recording file to load.",
        ),
        StepParameter(
            name="loader_options",
            value_type="mapping",
            required=False,
            default=None,
            description="Extra keyword arguments for M3Session.load_emg(), for example 'sample_frequency' for a file that stores none.",
            advanced=True,
        ),
    ),
    output_artifacts=_LOAD_OUTPUTS,
    record=True,
)
def load(
    session: M3Session,
    *,
    file_path: str | Path,
    loader_options: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Load an EMG recording into the session.

    Args:
        session (M3Session): Session that receives the recording
            (``session.emg``) and its raw signals (``session.signals``).
        file_path (str): The EMG file to read.
        loader_options (Mapping[str, Any] | None): Extra keyword arguments for
            `M3Session.load_emg`.

    Returns:
        dict[str, Any]: ``emg_recording``, the loaded recording, and
            ``raw_emg_signals``, one raw ``Signal`` per channel.

    Raises:
        TypeError: If ``loader_options`` is not a mapping.
    """

    if loader_options is not None and not isinstance(loader_options, Mapping):
        msg = (
            "emg.load 'loader_options' must be a mapping of keyword arguments "
            f"for M3Session.load_emg(), got {type(loader_options).__name__}."
        )
        raise TypeError(msg)

    session.load_emg(file_path, **dict(loader_options or {}))
    return {
        **_loaded_recording_outputs(session),
        "_provenance": _step_provenance(
            source_function="m3resp.emg.io.read_emg_file",
            implementation="m3resp.emg.io.loaders",
            operation="emg.load",
            parameters={"loader_options": dict(loader_options or {})},
        ),
    }


def _loaded_recording_outputs(session: M3Session) -> dict[str, Any]:
    """``emg_recording`` and ``raw_emg_signals`` from the session's recording.

    Adds the raw ``Signal`` of each channel to ``session.signals``, replacing
    a signal of the same name (the uncut one, after slicing).
    """

    recording = session.emg
    assert recording is not None
    raw_emg_signals = [
        _store_signal(session, signal) for signal in recording.signals.values()
    ]
    return {"emg_recording": recording, "raw_emg_signals": raw_emg_signals}


@register_step(
    "emg.detect_breaths",
    reads={"envelope": "emg_envelope", "baseline": "baseline", "session": "session"},
    optional_reads=("baseline",),
    writes=("emg_breath_events",),
    summary="Detect EMG breaths in the envelope.",
    description=(
        "Find one breath per peak of the EMG envelope "
        "(m3resp.emg.processing.detect_breaths). The peak prominence is "
        "measured above the baseline when one is connected, else above zero. "
        "Each breath starts and ends at its peak until 'emg.onoffpeak_*' "
        "measures its start and end."
    ),
    category="detection",
    modality="emg",
    session_writes=("session.events.emg_breaths",),
    input_artifacts=(
        StepArtifact(
            name="envelope",
            artifact_type=EMG_SIGNAL,
            default_context_key="emg_envelope",
            description="EMG envelope from 'emg.envelope'.",
        ),
        StepArtifact(
            name="baseline",
            artifact_type=EMG_SIGNAL,
            required=False,
            default_context_key="baseline",
            description="Baseline of the envelope from 'emg.moving_baseline' or 'emg.slopesum_baseline'. Without it, peaks are measured above zero, with a warning.",
        ),
        _SESSION_ARTIFACT,
    ),
    parameters=(
        StepParameter(
            name="min_breath_width_seconds",
            value_type="number",
            default=MIN_BREATH_WIDTH_SECONDS,
            unit="s",
            minimum=0,
            description="Minimum width of an envelope peak to count as a breath.",
        ),
        StepParameter(
            name="distance_seconds",
            value_type="number",
            required=False,
            default=0.5,
            unit="s",
            minimum=0,
            description="Peaks closer than this are merged into one breath. Leave empty to merge none.",
        ),
        StepParameter(
            name="prominence_factor",
            value_type="number",
            default=0.5,
            minimum=0,
            description="Minimum peak prominence, as a factor of the sum of the 50th and 75th percentiles of the envelope above the baseline.",
            advanced=True,
        ),
        StepParameter(
            name="event_key",
            value_type="string",
            default="emg_breaths",
            description="Name the breaths are stored under in session.events.",
            advanced=True,
        ),
    ),
    output_artifacts=(
        StepArtifact(
            name="emg_breath_events",
            artifact_type="breath_event_list",
            description="One BreathEvent per breath, with start, peak and end at the peak.",
        ),
    ),
    record=True,
)
def detect_breaths(
    envelope: Any,
    *,
    session: M3Session,
    baseline: Any = None,
    min_breath_width_seconds: float = MIN_BREATH_WIDTH_SECONDS,
    distance_seconds: float | None = 0.5,
    prominence_factor: float = 0.5,
    event_key: str = "emg_breaths",
) -> dict[str, Any]:
    """Detect EMG breaths in the envelope.

    Args:
        envelope (Any): The EMG envelope, a ``Signal``.
        session (M3Session): Session that stores the breaths under
            ``session.events[event_key]``.
        baseline (Any): Baseline of the envelope, a ``Signal``, or None.
        min_breath_width_seconds (float): Minimum width of a peak, in seconds.
        distance_seconds (float | None): Peaks closer than this are merged,
            in seconds; None merges none.
        prominence_factor (float): Minimum peak prominence, as a factor of
            the 50th plus 75th percentile of the envelope above the baseline.
        event_key (str): Name of the breaths in ``session.events``.

    Returns:
        dict[str, Any]: ``emg_breath_events``, one ``BreathEvent`` per breath.

    Raises:
        TypeError: If ``envelope`` or ``baseline`` is not a ``Signal``.
        ValueError: If a setting is not above 0.
    """

    step = "emg.detect_breaths"
    _require_positive("min_breath_width_seconds", min_breath_width_seconds, step=step)
    if distance_seconds is not None:
        _require_positive("distance_seconds", distance_seconds, step=step)
    baseline_signal = _as_optional_signal(baseline, name="baseline", step=step)
    breaths = emg_processing.detect_breaths(
        _as_signal(envelope, name="envelope", step=step),
        baseline=baseline_signal,
        min_breath_width_seconds=min_breath_width_seconds,
        distance_seconds=distance_seconds,
        prominence_factor=prominence_factor,
    )
    stored = session.add_events(event_key, breaths)
    return {
        "emg_breath_events": stored,
        "_provenance": _step_provenance(
            source_function="m3resp.emg.processing.detect_breaths",
            implementation="m3resp.emg.processing.breath_detection",
            operation=step,
            parameters={
                "min_breath_width_seconds": min_breath_width_seconds,
                "distance_seconds": distance_seconds,
                "prominence_factor": prominence_factor,
                "event_key": event_key,
                "baseline": None if baseline_signal is None else baseline_signal.name,
            },
        ),
    }
