"""Registered EMG steps: loading, breath detection and breath peak indices."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Annotated, Any

import numpy as np

from m3resp.core.session import M3Session
from m3resp.data import Signal
from m3resp.emg.processing import peak_indices_from_events
from m3resp.modalities.emg import first_sample_time, sample_times
from m3resp.synchronization.sequences import RecordingSequence
from m3resp.workflows.registry import StepArtifact, register_step
from m3resp.workflows.step_settings import Setting

from .._sequence import SEQUENCE_INPUT, cut_to_sequence
from ._shared import (
    _RESURFEMG,
    _SESSION_ARTIFACT,
    _upstream_metadata,
)

_LOAD_WRITES = ("emg_recording", "raw_emg_signals")

_LOAD_OUTPUTS = (
    StepArtifact(
        name="emg_recording",
        artifact_type="emg_recording",
        description="Raw upstream EMGRecording object.",
        compatibility_only=True,
    ),
    StepArtifact(
        name="raw_emg_signals",
        artifact_type="signal_list",
        quantity="electrical_potential",
        description="Native Signal per raw EMG channel.",
    ),
)


@register_step(
    "emg.load",
    reads={"session": "session", "sequence": "sequence"},
    optional_reads=("sequence",),
    summary="Load an EMG recording into the session.",
    description="Load an EMG recording file through ReSurfEMG and expose its raw channels as native Signals.",
    category="loading",
    modality="emg",
    optional_packages=_RESURFEMG,
    session_writes=(
        "session.raw.emg",
        "session.signals",
        # A new recording is not synchronized: its start time is cleared.
        "session.clock",
    ),
    input_artifacts=(_SESSION_ARTIFACT, SEQUENCE_INPUT),
    output_artifacts=_LOAD_OUTPUTS,
    record=True,
)
def load(
    session: M3Session,
    sequence: RecordingSequence | None = None,
    *,
    file_path: Annotated[str, Setting(path="file")],
    loader_options: Annotated[Mapping[str, Any] | None, Setting(advanced=True)] = None,
) -> dict[str, Any]:
    """Load an EMG recording into the session.

    Args:
        session (M3Session): The session of the workflow.
        sequence (RecordingSequence | None): A sequence from
            'sync.read_sequence'. The recording takes the start time of the
            sequence and keeps only its time window.
        file_path (str): EMG recording file to load.
        loader_options (Mapping[str, Any] | None): Extra keyword arguments forwarded to
            M3Session.load_emg().

    Returns:
        dict[str, Any]: The outputs ``emg_recording`` and ``raw_emg_signals``.
    """

    if loader_options is not None and not isinstance(loader_options, Mapping):
        msg = (
            "emg.load 'loader_options' must be a mapping of keyword arguments "
            f"for M3Session.load_emg(), got {type(loader_options).__name__}."
        )
        raise TypeError(msg)

    session.load_emg(file_path, verbose=False, **dict(loader_options or {}))
    cut_to_sequence(session, sequence, "emg")
    return {
        **_loaded_recording_outputs(session),
        "_provenance": _upstream_metadata(
            source_function="resurfemg.data_connector.converter_functions.load_file",
            operation="emg.load",
            parameters={
                "loader_options": dict(loader_options or {}),
                "sequence": None if sequence is None else sequence.name,
            },
        ),
    }


def _loaded_recording_outputs(
    session: M3Session, *, replace_raw_signals: bool = False
) -> dict[str, Any]:
    """``emg_recording`` and ``raw_emg_signals`` from the session's recording.

    Adds one raw `Signal` per channel to `session.signals`. With
    `replace_raw_signals`, the raw EMG signals already in `session.signals`
    are removed first; the slicing step uses this so only the cut signals
    remain.
    """

    recording = session.emg
    assert recording is not None

    if replace_raw_signals:
        session.signals.items[:] = [
            existing
            for existing in session.signals.items
            if not (existing.modality == "emg" and existing.processing_state == "raw")
        ]

    metadata = dict(recording.metadata or {})
    fs = metadata.get("fs")
    labels = list(metadata.get("labels") or [])
    units = list(metadata.get("units") or [])
    raw_array = np.asarray(recording.raw) if recording.raw is not None else None

    raw_emg_signals: list[Signal] = []
    if raw_array is not None and fs:
        time = sample_times(raw_array.shape[1], fs, first_sample_time(recording.data))
        for index in range(raw_array.shape[0]):
            label = labels[index] if index < len(labels) else f"emg_{index}"
            unit = units[index] if index < len(units) else None
            signal = Signal(
                values=raw_array[index],
                time=time,
                sample_frequency=float(fs),
                unit=unit,
                name=label,
                modality="emg",
                category="electrical_potential",
                channel=label,
                source=str(recording.path),
                processing_state="raw",
                metadata={"channel_index": index, "file_metadata": metadata},
            )
            session.signals.add(signal)
            raw_emg_signals.append(signal)

    return {"emg_recording": recording, "raw_emg_signals": raw_emg_signals}


@register_step(
    "emg.detect_breaths",
    reads={"session": "session", "baseline": "baseline"},
    optional_reads=("baseline",),
    summary="Detect EMG breaths from the envelope.",
    description="Detect EMG breaths as peaks of the processed envelope above the baseline. Other keyword arguments go to `M3Session.detect_emg_breaths`.",
    category="detection",
    modality="emg",
    optional_packages=_RESURFEMG,
    session_reads=("session.processed.emg",),
    session_writes=("session.events.emg_breaths",),
    input_artifacts=(
        _SESSION_ARTIFACT,
        StepArtifact(
            name="baseline",
            artifact_type="signal_array",
            quantity="electrical_potential",
            default_context_key="baseline",
            description="EMG baseline from 'emg.moving_baseline' or 'emg.slopesum_baseline'. Detection thresholds are set against the envelope above this level; without it they are set against zero.",
        ),
    ),
    output_artifacts=(
        StepArtifact(
            name="emg_breath_events",
            artifact_type="breath_event_list",
            description="Detected EMG breath events.",
        ),
    ),
)
def detect_breaths(
    session: M3Session,
    baseline: Any = None,
    *,
    min_breath_width_seconds: Annotated[float, Setting(unit="s", minimum=0)] = 0.2,
    distance_seconds: Annotated[float, Setting(unit="s", minimum=0)] = 0.5,
    prominence_factor: Annotated[float, Setting(minimum=0, advanced=True)] = 0.5,
    variant: Annotated[str | None, Setting(advanced=True)] = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """Detect EMG breaths as peaks of the processed envelope.

    Args:
        session: Session with the processed EMG envelope.
        baseline: Baseline of the envelope; None sets the thresholds
            against zero.
        min_breath_width_seconds (float): Shortest width of an envelope peak that counts
            as a breath.
        distance_seconds (float): Of two peaks closer than this, only the higher one is
            kept.
        prominence_factor (float): Smallest prominence of a peak, as a factor of the
            difference between the 75th and the 50th percentile of the envelope above
            the baseline.
        variant (str | None): Detect breaths on a named preprocessing variant instead of
            the default slot.
        **kwargs: Other keyword arguments for `M3Session.detect_emg_breaths`.

    Returns:
        dict[str, Any]: ``emg_breath_events``, the detected breaths.
    """

    events = session.detect_emg_breaths(
        baseline=baseline,
        min_breath_width_seconds=min_breath_width_seconds,
        distance_seconds=distance_seconds,
        prominence_factor=prominence_factor,
        variant=variant,
        **kwargs,
    )
    return {"emg_breath_events": events}


@register_step(
    "emg.peak_indices",
    reads={"events": "emg_breath_events", "processed_emg": "processed_emg"},
    summary="Derive EMG breath peak sample indices from detected breath events.",
    description="Convert detected EMG breath events into peak sample indices into the processed envelope.",
    category="detection",
    modality="emg",
    input_artifacts=(
        StepArtifact(
            name="events",
            artifact_type="breath_event_list",
            default_context_key="emg_breath_events",
            description="Detected EMG breath events from 'emg.detect_breaths'.",
        ),
        StepArtifact(
            name="processed_emg",
            artifact_type="emg_processed_bundle",
            description="Processed EMG bundle supplying 'fs'.",
        ),
    ),
    output_artifacts=(
        StepArtifact(
            name="peak_indices",
            artifact_type="index_array",
            description="Breath peak sample indices.",
        ),
    ),
)
def peak_indices(events: Any, processed_emg: Any) -> dict[str, Any]:
    """Derive EMG breath peak sample indices from detected breath events.

    Args:
        events (Any): Detected EMG breath events from 'emg.detect_breaths'.
        processed_emg (Any): Processed EMG bundle supplying 'fs'.

    Returns:
        dict[str, Any]: The output ``peak_indices``.
    """

    import numpy as np

    fs = float(processed_emg["fs"])
    indices = peak_indices_from_events(
        events, fs, first_time=first_sample_time(processed_emg)
    )
    return {"peak_indices": np.asarray(indices, dtype=int)}
