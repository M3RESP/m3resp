"""Registered EMG steps: loading, breath detection and breath peak indices."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from m3resp.core.session import M3Session
from m3resp.data import Signal
from m3resp.emg.processing import peak_indices_from_events
from m3resp.workflows.registry import StepArtifact, StepParameter, register_step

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
    reads={"session": "session"},
    writes=_LOAD_WRITES,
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
            description="Extra keyword arguments forwarded to M3Session.load_emg().",
            advanced=True,
        ),
    ),
    output_artifacts=_LOAD_OUTPUTS,
    record=True,
)
def load(
    session: M3Session,
    *,
    file_path: str,
    loader_options: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    if loader_options is not None and not isinstance(loader_options, Mapping):
        msg = (
            "emg.load 'loader_options' must be a mapping of keyword arguments "
            f"for M3Session.load_emg(), got {type(loader_options).__name__}."
        )
        raise TypeError(msg)

    session.load_emg(file_path, verbose=False, **dict(loader_options or {}))
    return {
        **_loaded_recording_outputs(session),
        "_provenance": _upstream_metadata(
            source_function="resurfemg.data_connector.converter_functions.load_file",
            operation="emg.load",
            parameters={"loader_options": dict(loader_options or {})},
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
        time = np.arange(raw_array.shape[1], dtype=float) / float(fs)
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
    writes=("emg_breath_events",),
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
    parameters=(
        StepParameter(
            name="min_breath_width_seconds",
            value_type="number",
            required=False,
            default=0.2,
            unit="s",
            minimum=0,
            description="Shortest width of an envelope peak that counts as a breath.",
        ),
        StepParameter(
            name="distance_seconds",
            value_type="number",
            required=False,
            default=0.5,
            unit="s",
            minimum=0,
            description="Of two peaks closer than this, only the higher one is kept.",
        ),
        StepParameter(
            name="prominence_factor",
            value_type="number",
            required=False,
            default=0.5,
            minimum=0,
            description="Smallest prominence of a peak, as a factor of the difference between the 75th and the 50th percentile of the envelope above the baseline.",
            advanced=True,
        ),
        StepParameter(
            name="variant",
            value_type="string",
            required=False,
            default=None,
            description="Detect breaths on a named preprocessing variant instead of the default slot.",
            advanced=True,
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
    min_breath_width_seconds: float = 0.2,
    distance_seconds: float = 0.5,
    prominence_factor: float = 0.5,
    **kwargs: Any,
) -> dict[str, Any]:
    """Detect EMG breaths as peaks of the processed envelope.

    Args:
        session: Session with the processed EMG envelope.
        baseline: Baseline of the envelope; None sets the thresholds
            against zero.
        min_breath_width_seconds: Shortest peak width of a breath, in s.
        distance_seconds: Of two peaks closer than this (in s), only the
            higher one is kept.
        prominence_factor: Smallest prominence, as a factor of the 75th
            minus the 50th percentile of the envelope above the baseline.
        **kwargs: Other keyword arguments for `M3Session.detect_emg_breaths`,
            for example ``variant``.

    Returns:
        dict[str, Any]: ``emg_breath_events``, the detected breaths.
    """

    events = session.detect_emg_breaths(
        baseline=baseline,
        min_breath_width_seconds=min_breath_width_seconds,
        distance_seconds=distance_seconds,
        prominence_factor=prominence_factor,
        **kwargs,
    )
    return {"emg_breath_events": events}


@register_step(
    "emg.peak_indices",
    reads={"events": "emg_breath_events", "processed_emg": "processed_emg"},
    writes=("peak_indices",),
    summary="Derive EMG breath peak sample indices from detected breath events.",
    description="Convert detected EMG breath events into peak sample indices into the processed envelope.",
    category="detection",
    modality="emg",
    parameters_reviewed=True,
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
    import numpy as np

    fs = float(processed_emg["fs"])
    return {"peak_indices": np.asarray(peak_indices_from_events(events, fs), dtype=int)}
