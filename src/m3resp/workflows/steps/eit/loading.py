"""Registered EIT loading workflow steps."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from typing import Annotated, Any, Literal

from m3resp.core.session import M3Session
from m3resp.data import Signal
from m3resp.synchronization.sequences import RecordingSequence
from m3resp.workflows.registry import StepArtifact, register_step
from m3resp.workflows.step_settings import Setting

from .._sequence import SEQUENCE_INPUT, cut_to_sequence
from ._shared import (
    _SESSION_ARTIFACT,
    _step_provenance,
)

# The outputs of eit.load, eit.load_custom and eit.slice_recording. The three
# steps give the same names, so the next steps work after each of them.
_LOAD_WRITES = ("raw_eit",)

_LOAD_SESSION_WRITES = (
    "session.raw.eit",
    "session.signals",
    # A new recording is not synchronized: its start time is cleared.
    "session.clock",
)

_LOAD_OUTPUTS = (
    StepArtifact(
        name="raw_eit",
        artifact_type="eit_pixel_signal",
        quantity="impedance",
        description="Raw pixel impedance as a Signal with values of shape (frames, rows, columns).",
    ),
)


@register_step(
    "eit.load",
    reads={"session": "session", "sequence": "sequence"},
    optional_reads=("sequence",),
    summary="Load an EIT recording into the session.",
    description="Load a Draeger, Sentec or Timpel EIT recording file and give the raw pixel impedance as a Signal.",
    category="loading",
    modality="eit",
    session_writes=_LOAD_SESSION_WRITES,
    input_artifacts=(_SESSION_ARTIFACT, SEQUENCE_INPUT),
    output_artifacts=_LOAD_OUTPUTS,
    record=True,
)
def load(
    session: M3Session,
    sequence: RecordingSequence | None = None,
    *,
    file_path: Annotated[str | list[str], Setting(path="file")],
    vendor: Literal["draeger", "sentec", "timpel"],
    first_frame: Annotated[int, Setting(minimum=0)] = 0,
    max_n_frames: Annotated[int | None, Setting(minimum=1)] = None,
) -> dict[str, Any]:
    """Load an EIT recording and add its raw signals to the session.

    Loading and signal conversion are recorded in the session's history. The
    sampling rate comes from the frame times of a Draeger or Sentec file, and
    is 50 Hz for a Timpel file.

    Args:
        session: Session that loads and stores the recording and signals.
        sequence (RecordingSequence | None): A sequence from
            'sync.read_sequence'. The recording takes the start time of the
            sequence and keeps only its time window.
        file_path (str | list[str]): EIT recording file to load, or a list of files
            recorded one after the other, which are joined into one recording in the
            given order. A pause between two files stays in the time axis and gives a
            warning.
        vendor (str): Device maker of the recording. For other files, use
            'eit.load_custom'.
        first_frame (int): Index of the first frame to read. Defaults to the start of
            the recording.
        max_n_frames (int | None): Stop after this many frames. Left unset, the whole
            recording is read; a recording shorter than this is read in full.

    Returns:
        dict[str, Any]: ``raw_eit``, the raw pixel impedance as a Signal
            with time, row and column axes. The Signal keeps the times,
            sampling rate and impedance unit of the recording.

    Raises:
        ValueError: If ``first_frame`` or ``max_n_frames`` is set with several
            files, or if the files are out of order, overlap, or cannot be
            joined.
    """

    read_options: dict[str, Any] = {"first_frame": first_frame}
    if max_n_frames is not None:
        read_options["max_n_frames"] = max_n_frames

    session.load_eit(file_path, vendor=vendor, loader="vendor", **read_options)
    cut_to_sequence(session, sequence, "eit")
    return {
        **_loaded_recording_outputs(session),
        "_provenance": _step_provenance(
            source_function="m3resp.eit.io.read_eit_file",
            source_package="m3resp",
            implementation="m3resp.eit.io",
            operation="eit.load",
            parameters={
                "vendor": vendor,
                "first_frame": first_frame,
                "max_n_frames": max_n_frames,
                "sequence": None if sequence is None else sequence.name,
            },
        ),
    }


@register_step(
    "eit.load_custom",
    reads={"session": "session", "sequence": "sequence"},
    optional_reads=("sequence",),
    summary="Load an EIT recording with your own loader.",
    description=(
        "Load an EIT recording with the custom loader of the session "
        "(M3Session(eit_loader=...)), for files that the vendor readers "
        "cannot read. The loader returns an EITFileData; the outputs are the "
        "same as those of eit.load."
    ),
    category="loading",
    modality="eit",
    session_writes=_LOAD_SESSION_WRITES,
    alternatives=("eit.load",),
    input_artifacts=(_SESSION_ARTIFACT, SEQUENCE_INPUT),
    output_artifacts=_LOAD_OUTPUTS,
    record=True,
)
def load_custom(
    session: M3Session,
    sequence: RecordingSequence | None = None,
    *,
    file_path: Annotated[str | list[str], Setting(path=True)],
    loader_options: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Load an EIT recording with the session's custom loader.

    The loader is set in Python, before the workflow runs:
    ``M3Session(eit_loader=my_loader)``, or
    ``run_workflow(spec, eit_loader=my_loader)``. It is called as
    ``my_loader(file_path, vendor=None, **loader_options)`` and returns an
    ``m3resp.eit.io.EITFileData``.

    Args:
        session: Session that loads and stores the recording and signals.
        sequence (RecordingSequence | None): A sequence from
            'sync.read_sequence'. The recording takes the start time of the
            sequence and keeps only its time window.
        file_path (str | list[str]): File or folder the loader reads, or a list of them
            (passed to the loader as a list).
        loader_options (Mapping[str, Any] | None): Keyword arguments passed on to the
            loader.

    Returns:
        dict[str, Any]: The same outputs as ``eit.load``.

    Raises:
        TypeError: If ``loader_options`` is other than a mapping, or if the
            loader returns something other than an ``EITFileData``.
        UnsupportedWorkflowError: If the session has no custom EIT loader.
    """

    if loader_options is not None and not isinstance(loader_options, Mapping):
        msg = (
            "eit.load_custom 'loader_options' must be a mapping of keyword "
            f"arguments for the loader, got {type(loader_options).__name__}."
        )
        raise TypeError(msg)
    extra = dict(loader_options or {})
    session.load_eit(file_path, loader="custom", **extra)
    cut_to_sequence(session, sequence, "eit")
    loader = session.eit_loader
    return {
        **_loaded_recording_outputs(session),
        "_provenance": {
            "source_package": getattr(loader, "__module__", None),
            "source_function": getattr(loader, "__qualname__", repr(loader)),
            "implementation": "custom_loader",
            "parameters": {
                "loader_options": extra,
                "sequence": None if sequence is None else sequence.name,
            },
            "operation": "eit.load_custom",
        },
    }


#: Channels of the raw EIT signals that the loading steps add to
#: `session.signals`.
_RAW_EIT_CHANNELS = ("pixel_impedance",)


def _loaded_recording_outputs(
    session: M3Session, *, replace_raw_signals: bool = False
) -> dict[str, Any]:
    """The outputs shared by both loading steps, from the session's new recording.

    Adds the raw pixel impedance to `session.signals`. With `replace_raw_signals`, the
    raw EIT signals already in `session.signals` are removed first; the slicing
    step uses this so only the cut signals remain.
    """

    recording = session.eit
    assert recording is not None

    if replace_raw_signals:
        session.signals.items[:] = [
            existing
            for existing in session.signals.items
            if not (
                existing.modality == "eit"
                and existing.processing_state == "raw"
                and existing.channel in _RAW_EIT_CHANNELS
            )
        ]

    raw_pixel_impedance = _with_own_metadata(recording.pixel_impedance)
    session.signals.add(raw_pixel_impedance)

    return {"raw_eit": raw_pixel_impedance}


def _with_own_metadata(signal: Signal) -> Signal:
    """Return a copy of ``signal`` with its own ``metadata`` dictionary.

    The values and the time axis are shared with ``signal``. The copy goes
    into ``session.signals`` and the step outputs, so metadata that a later
    step adds to it leaves the Signal of ``session.eit`` as it was.
    """

    return replace(signal, metadata=dict(signal.metadata))
