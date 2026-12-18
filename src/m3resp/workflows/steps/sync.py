"""Registered synchronization workflow steps."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Annotated, Any, Literal

from m3resp.core.session import M3Session
from m3resp.data import IntervalData, Signal
from m3resp.modalities.names import VENTILATOR, normalize_modality
from m3resp.processing.slicing import slice_by_time
from m3resp.synchronization.offset_estimation import estimate_sync_offset
from m3resp.synchronization.recombine import recombine_signal
from m3resp.synchronization.result_cut import cut_interval_result
from m3resp.synchronization.sequences import RecordingSequence
from m3resp.synchronization.sequences import read_sequence as read_sequence_file
from m3resp.synchronization.sequences import read_sequences as read_sequences_file
from m3resp.workflows.registry import ANY_ARTIFACT_TYPE, StepArtifact, register_step
from m3resp.workflows.step_settings import Setting

from ._sequence import SEQUENCE_ARTIFACT_TYPE, SEQUENCE_SET_ARTIFACT_TYPE


@register_step(
    "sync.raw_modalities",
    aliases=("session.sync_raw",),
    reads={"session": "session"},
    summary="Set each recording's start time on a shared clock, from a manual offset.",
    description=(
        "Direct cross-modality session operation: stores a start time per "
        "loaded recording (a fixed manual offset per modality) so all "
        "recordings share one clock. No samples are removed; the start times "
        "are applied when breaths are compared across modalities."
    ),
    category="synchronization",
    session_reads=("session.raw",),
    session_writes=(
        "session.clock",
        "session.parameters.raw_alignment",
    ),
    input_artifacts=(
        StepArtifact(
            name="session",
            artifact_type="m3session",
            default_context_key="session",
            description="Backing M3Session whose recordings get a start time.",
            public=False,
        ),
    ),
    output_artifacts=(
        StepArtifact(
            name="sync_summary",
            artifact_type="sync_summary",
            description="Per-modality applied offset and before/after trace summary.",
        ),
    ),
)
def raw_modalities(
    session: M3Session,
    *,
    method: Literal["manual_offset"] = "manual_offset",
    offset_seconds: Annotated[float | Mapping[str, float], Setting(unit="s")] = 0.0,
    reference_modality: str | None = None,
) -> dict[str, Any]:
    """Set each recording's start time on a shared clock, from a manual offset.

    Args:
        session (M3Session): The session of the workflow.
        method (str): Synchronization method. Only 'manual_offset' is currently
            supported; other values raise ValueError.
        offset_seconds (float | Mapping[str, float]): Offset applied to each modality,
            relative to 'reference_modality'. Also accepts a mapping of {modality:
            offset_seconds} for per-modality offsets.
        reference_modality (str | None): Modality whose offset is held at zero; others
            shift relative to it. Defaults to the adapter's own resolution rule when
            unset.

    Returns:
        dict[str, Any]: The output ``sync_summary``.
    """

    summary = session.synchronize_raw_modalities(
        method=method,
        offset_seconds=offset_seconds,
        reference_modality=reference_modality,
    )
    return {"sync_summary": summary}


@register_step(
    "sync.skip",
    reads={"session": "session"},
    summary="Use the recordings as they are, without synchronizing them.",
    description=(
        "For recordings that really did start at the same moment, e.g. when "
        "one trigger started every device. Records 'none' as the "
        "synchronization method of each loaded recording not yet "
        "synchronized, so steps that compare recordings do not warn. The "
        "choice is kept in the provenance log and the exported summary."
    ),
    category="synchronization",
    session_reads=("session.raw",),
    session_writes=("session.clock",),
    # Nothing to tune: it only records a choice.
    input_artifacts=(
        StepArtifact(
            name="session",
            artifact_type="m3session",
            default_context_key="session",
            description="Backing M3Session whose recordings are marked as used as they are.",
            public=False,
        ),
    ),
    output_artifacts=(
        StepArtifact(
            name="skipped_recordings",
            artifact_type="recording_list",
            description="The recordings marked 'none', e.g. ['eit', 'emg'].",
        ),
    ),
)
def skip(session: M3Session) -> dict[str, Any]:
    """Use the recordings as they are, without synchronizing them.

    Use this step for recordings that started together.

    Args:
        session (M3Session): The session of the workflow.

    Returns:
        dict[str, Any]: The output ``skipped_recordings``.
    """

    return {"skipped_recordings": session.skip_synchronization()}


@register_step(
    "sync.estimate_offset",
    reads={"session": "session"},
    summary="Return a manually supplied EIT-to-Biopac time offset.",
    description=(
        "Return a manually supplied constant time offset. There is no "
        "robust, general-purpose automatic sync method in this package; "
        "find the offset interactively (see "
        "docs/developer/offset-estimation.md) and hardcode "
        "it as manual_offset_seconds. Run after the '*.load' steps but "
        "before 'sync.raw_modalities'/'sync.apply_estimated_offset'."
    ),
    category="synchronization",
    modality=None,
    session_writes=("session.parameters.offset_estimation",),
    input_artifacts=(
        StepArtifact(
            name="session",
            artifact_type="m3session",
            default_context_key="session",
            description="Backing M3Session used to record the estimate for provenance.",
            public=False,
        ),
    ),
    output_artifacts=(
        StepArtifact(
            name="estimated_offset_seconds",
            artifact_type="scalar_metric",
            unit="s",
            description="The manually supplied offset, ready to bind onto 'sync.raw_modalities's offset_seconds.",
        ),
        StepArtifact(
            name="offset_estimation",
            artifact_type="diagnostic_summary",
            description="JSON-friendly summary, for provenance/QA.",
        ),
    ),
)
def estimate_offset(
    session: M3Session,
    *,
    method: Literal["manual"] = "manual",
    manual_offset_seconds: Annotated[float, Setting(unit="s")] = 0.0,
) -> dict[str, Any]:
    """Return the manually supplied sync offset and record it for provenance.

    Writes two context artifacts: ``estimated_offset_seconds`` (a float, ready to
    bind onto ``sync.raw_modalities``'s ``offset_seconds``) and ``offset_estimation``
    (a JSON-friendly summary, for provenance/QA).

    You give the offset in ``manual_offset_seconds``; check it with
    ``plot_synchronization_comparison``. Run this step after the ``*.load``
    steps. ``sync.apply_estimated_offset`` then sets the start times of the
    recordings.

    Args:
        session (M3Session): The session of the workflow.
        method (str): 'manual': return manual_offset_seconds unchanged. This
            is the only method.
        manual_offset_seconds (float): The offset to use, supplied manually.

    Returns:
        dict[str, Any]: The outputs ``estimated_offset_seconds`` and
            ``offset_estimation``.
    """

    result = estimate_sync_offset(
        method=method, manual_offset_seconds=manual_offset_seconds
    )

    summary: dict[str, Any] = {
        "method": result.method,
        "offset_seconds": result.offset_seconds,
        "source": result.source,
    }

    session.parameters["offset_estimation"] = summary
    return {
        "estimated_offset_seconds": result.offset_seconds,
        "offset_estimation": summary,
    }


@register_step(
    "sync.apply_estimated_offset",
    reads={
        "session": "session",
        "offset_seconds": "estimated_offset_seconds",
    },
    summary="Apply an estimated EIT-to-source offset to the raw modalities.",
    description=(
        "Put source-clock recordings on the target modality's clock, using "
        "the offset 'sync.estimate_offset' reported. The target modality "
        "starts at zero; each source modality's start time is the negative "
        "estimate. No samples are removed."
    ),
    category="synchronization",
    session_reads=("session.raw",),
    session_writes=(
        "session.clock",
        "session.parameters.raw_alignment",
    ),
    input_artifacts=(
        StepArtifact(
            name="session",
            artifact_type="m3session",
            default_context_key="session",
            description="Backing M3Session whose recordings get a start time.",
            public=False,
        ),
        StepArtifact(
            name="offset_seconds",
            artifact_type="scalar_metric",
            default_context_key="estimated_offset_seconds",
            unit="s",
            description="Estimated target-clock-t0-on-source-clock offset, as written by 'sync.estimate_offset'.",
        ),
    ),
    output_artifacts=(
        StepArtifact(
            name="sync_summary",
            artifact_type="sync_summary",
            description="Per-modality applied offset and before/after trace summary.",
        ),
    ),
)
def apply_estimated_offset(
    session: M3Session,
    offset_seconds: float,
    *,
    target_modality: str = "eit",
    source_modalities: tuple[str, ...] | list[str] = ("emg", VENTILATOR),
) -> dict[str, Any]:
    """Place source-clock recordings on the target recording's clock.

    ``sync.estimate_offset`` reports where target ``t=0`` falls on the source
    clock. Each source recording therefore starts at the negative estimate on
    the target clock, with the target modality starting at zero.

    Args:
        session (M3Session): The session of the workflow.
        offset_seconds (float): Estimated target-clock-t0-on-source-clock offset, as
            written by 'sync.estimate_offset'.
        target_modality (str): Modality whose start time is zero; every source modality
            is placed relative to it.
        source_modalities (tuple[str, ...] | list[str]): Modalities whose start time is
            the negative estimated offset. Must not include 'target_modality'.

    Returns:
        dict[str, Any]: The output ``sync_summary``.
    """

    target = normalize_modality(target_modality)
    sources = tuple(normalize_modality(modality) for modality in source_modalities)
    if not sources:
        msg = "source_modalities must contain at least one modality"
        raise ValueError(msg)
    if target in sources:
        msg = "target_modality cannot also be a source modality"
        raise ValueError(msg)

    estimate = float(offset_seconds)
    configured_offsets = {target: 0.0}
    configured_offsets.update(dict.fromkeys(sources, -estimate))
    summary = session.synchronize_raw_modalities(
        method="manual_offset",
        offset_seconds=configured_offsets,
        reference_modality=target,
    )
    session.parameters["raw_alignment"]["estimated_offset_seconds"] = estimate
    session.parameters["raw_alignment"]["estimate_direction"] = (
        "target_t0_on_source_clock"
    )
    return {"sync_summary": summary}


@register_step(
    "sync.read_sequence",
    summary="Read a sequence: named time windows of the recordings.",
    description=(
        "Read a sequence from a YAML or JSON file: its name, time window, "
        "modalities, and the start times and synchronization methods of the "
        "recordings. Pass it to the 'sequence' input of eit.load, emg.load "
        "and ventilator.load: each recording takes its start time from the "
        "sequence and keeps only the window. For a sequence with several "
        "windows, the steps run once for each window and their outputs are "
        "joined."
    ),
    category="synchronization",
    output_artifacts=(
        StepArtifact(
            name="sequence",
            artifact_type=SEQUENCE_ARTIFACT_TYPE,
            description="The sequence, a RecordingSequence.",
        ),
    ),
)
def read_sequence(
    *,
    file_path: Annotated[str, Setting(path="file")],
    name: str | None = None,
) -> dict[str, Any]:
    """Read a sequence from a YAML or JSON file.

    Args:
        file_path (str): The sequence file, written by
            RecordingSequence.save or save_sequences.
        name (str | None): The name of the sequence to read. Leave empty for
            a file with one sequence.

    Returns:
        dict[str, Any]: The output ``sequence``.
    """

    return {"sequence": read_sequence_file(file_path, name)}


@register_step(
    "sync.read_sequences",
    summary="Read a named set of sequences from a file.",
    description=(
        "Connect the sequences to a load or cut step. Calculations using its "
        "output run for each selected window. Other calculations can keep "
        "using the whole recording. Collect results with sync.sequence_table "
        "or restore processed samples with sync.recombine_signal."
    ),
    category="synchronization",
    output_artifacts=(
        StepArtifact(
            name="sequences",
            artifact_type=SEQUENCE_SET_ARTIFACT_TYPE,
            description="The sequences, a dictionary of RecordingSequence by name.",
        ),
    ),
)
def read_sequences(
    *,
    file_path: Annotated[str, Setting(path="file")],
    names: list[str] | None = None,
) -> dict[str, Any]:
    """Read the sequences of a YAML or JSON file.

    Args:
        file_path (str): The sequence file, written by save_sequences.
        names (list[str] | None): The names of the sequences to read, in the
            order to run them. Leave empty for all sequences of the file, in
            file order.

    Returns:
        dict[str, Any]: The output ``sequences``.

    Raises:
        ValueError: If the file has no sequences, or a name is not in the
            file.
    """

    sequences = read_sequences_file(file_path)
    if names is not None:
        missing = [name for name in names if name not in sequences]
        if missing:
            msg = (
                f"Sequences {missing} are not in {file_path}; it has {list(sequences)}."
            )
            raise ValueError(msg)
        sequences = {name: sequences[name] for name in names}
    if not sequences:
        msg = f"{file_path} has no sequences."
        raise ValueError(msg)
    return {"sequences": sequences}


@register_step(
    "sync.cut_to_sequence",
    reads={"signal": "raw_eit", "sequence": "sequence", "session": "session"},
    summary="Cut a raw or processed signal to the window of a sequence.",
    description=(
        "Keep the samples of one signal inside the time window of a sequence "
        "(start <= t < end). The signal can be raw or processed, of any "
        "modality: for example the filtered pixel impedance of a whole "
        "recording, so that the filter ran once over the whole recording and "
        "the next steps work on one sequence. The session takes the start "
        "times of the sequence, as the load steps do. With several sequences "
        "from sync.read_sequences, calculations using this output run once "
        "for each selected window."
    ),
    category="synchronization",
    session_reads=("session.clock",),
    session_writes=("session.clock",),
    input_artifacts=(
        StepArtifact(
            name="signal",
            artifact_type=ANY_ARTIFACT_TYPE,
            default_context_key="raw_eit",
            description="The signal to cut, an m3resp Signal.",
        ),
        StepArtifact(
            name="sequence",
            artifact_type=SEQUENCE_ARTIFACT_TYPE,
            description=(
                "The sequence, from sync.read_sequence, or the sequences from "
                "sync.read_sequences."
            ),
        ),
        StepArtifact(
            name="session",
            artifact_type="m3session",
            default_context_key="session",
            description="Backing M3Session, for the clock of the recordings.",
            public=False,
        ),
    ),
    output_artifacts=(
        StepArtifact(
            name="result",
            artifact_type=ANY_ARTIFACT_TYPE,
            description="The cut signal, of the same type as the input.",
        ),
    ),
)
def cut_to_sequence(
    signal: Any, sequence: RecordingSequence, session: M3Session
) -> dict[str, Any]:
    """Cut a signal to the window of a sequence.

    Args:
        signal (Any): The signal, an m3resp ``Signal`` with its times on the
            clock of its recording.
        sequence (RecordingSequence): The sequence, with one window.
        session (M3Session): The session of the workflow.

    Returns:
        dict[str, Any]: ``result``, the cut copy of ``signal``. Its times stay
            on the clock of the recording.

    Raises:
        TypeError: If ``sequence`` is not a ``RecordingSequence``.
        ValueError: If the sequence has several windows, the signal has no
            modality or one that is not of the sequence, or the window keeps
            no samples.
    """

    if not isinstance(sequence, RecordingSequence):
        msg = (
            "The 'sequence' input must be a RecordingSequence, for example from "
            f"'sync.read_sequence'; got {type(sequence).__name__}."
        )
        raise TypeError(msg)
    if len(sequence.windows) != 1:
        msg = f"Sequence {sequence.name!r} has several windows; cut one at a time."
        raise ValueError(msg)
    if not getattr(signal, "modality", None):
        msg = (
            f"The signal {getattr(signal, 'name', None)!r} has no modality, so "
            "its clock is unknown; sync.cut_to_sequence needs an EIT, EMG or "
            "ventilator signal."
        )
        raise ValueError(msg)
    modality = normalize_modality(signal.modality)
    if modality not in sequence.modalities:
        msg = (
            f"The signal {getattr(signal, 'name', None)!r} is {modality!r} data, "
            f"but sequence {sequence.name!r} covers {list(sequence.modalities)}."
        )
        raise ValueError(msg)
    session.clock.start_times.update(sequence.start_times)
    session.clock.sync_methods.update(sequence.sync_methods)
    start, end = sequence.window
    shift = 0.0 if sequence.clock == "own" else session.clock.signal_clock_shift(signal)
    result = slice_by_time(signal, start_time=start - shift, end_time=end - shift)
    result.metadata["selection"] = {
        **sequence.to_dict(),
        "shift_seconds": shift,
        "window": session.parameters.get("sequence_window", {}).get("window", 1),
    }
    return {"result": result}


@register_step(
    "sync.sequence_table",
    reads={"session": "session"},
    summary="One table of a result per breath of every sequence.",
    description=(
        "Collect one result with a number per breath (for example "
        "continuous_tivs) from every part of the session into one table, "
        "with the name of the sequence in the column 'sequence'. Runs once, "
        "after the steps that run once for each sequence."
    ),
    category="collect",
    session_reads=("session.parts",),
    input_artifacts=(
        StepArtifact(
            name="session",
            artifact_type="m3session",
            default_context_key="session",
            description="Backing M3Session with its parts.",
            public=False,
        ),
    ),
    output_artifacts=(
        StepArtifact(
            name="table",
            artifact_type="dataframe",
            description=(
                "One row per breath of every part: the sequence, the window, "
                "the times of the breath and the value."
            ),
        ),
    ),
)
def sequence_table(
    session: M3Session, *, name: str, selection: str | None = None
) -> dict[str, Any]:
    """Collect a result per breath of every part into one table.

    Args:
        session (M3Session): The session of the workflow, with its parts.
        selection (str | None): Output key of the sequence set to compare.
        name (str): The name of the result, for example
            ``"continuous_tivs"``.

    Returns:
        dict[str, Any]: ``table``, a pandas DataFrame (see
            ``M3Session.sequence_table``).

    Raises:
        ValueError: If the session has no parts or no part has the result.
    """

    return {"table": session.sequence_table(name, selection=selection)}


@register_step(
    "sync.recombine_signal",
    reads={"reference": None, "signals": None, "fill": None, "session": "session"},
    optional_reads=("fill",),
    category="collect",
    summary="Restore processed sections to the original sample times.",
    session_writes=("session.signals",),
    input_artifacts=(
        StepArtifact(
            name="reference",
            artifact_type=ANY_ARTIFACT_TYPE,
            description="Parent signal defining the sample grid.",
        ),
        StepArtifact(
            name="signals",
            artifact_type=ANY_ARTIFACT_TYPE,
            description="Processed sections from the same parent.",
        ),
        StepArtifact(
            name="fill",
            artifact_type=ANY_ARTIFACT_TYPE,
            required=False,
            description="Full-length signal supplying uncovered samples.",
        ),
        StepArtifact(
            name="session",
            artifact_type="m3session",
            default_context_key="session",
            public=False,
            description="Session receiving the recombined signal.",
        ),
    ),
    output_artifacts=(
        StepArtifact(
            name="result",
            artifact_type=ANY_ARTIFACT_TYPE,
            description="New signal with the reference time axis.",
        ),
    ),
    record=True,
)
def recombine_sections(
    reference: Signal,
    signals: Mapping[str, Signal],
    session: M3Session,
    fill: Signal | None = None,
) -> dict[str, Any]:
    """Place each processed sample once. Gaps require an explicit fill signal."""
    result = recombine_signal(reference, signals, fill=fill)
    session.signals.add(result)
    return {"result": result, "_provenance": result.metadata["recombination"]}


@register_step(
    "sync.cut_intervals",
    reads={
        "intervals": None,
        "signal": None,
        "sequence": "sequence",
        "session": "session",
    },
    category="synchronization",
    summary="Select breaths or per-breath results for a sequence.",
    session_reads=("session.clock",),
    session_writes=("session.interval_data", "session.clock"),
    input_artifacts=(
        StepArtifact(
            name="intervals",
            artifact_type="interval_data",
            description="Intervals on the original signal clock.",
        ),
        StepArtifact(
            name="signal",
            artifact_type=ANY_ARTIFACT_TYPE,
            description="Original signal defining the sample indices.",
        ),
        StepArtifact(
            name="sequence",
            artifact_type=SEQUENCE_ARTIFACT_TYPE,
            default_context_key="sequence",
            description="Selected time windows.",
        ),
        StepArtifact(
            name="session",
            artifact_type="m3session",
            default_context_key="session",
            public=False,
            description="Session receiving the intervals.",
        ),
    ),
    output_artifacts=(
        StepArtifact(
            name="result",
            artifact_type="interval_data",
            description="Selected intervals with local sample indices.",
        ),
    ),
    record=True,
)
def cut_intervals(
    intervals: IntervalData,
    signal: Signal,
    sequence: RecordingSequence,
    session: M3Session,
) -> dict[str, Any]:
    """Select intervals using their partial inclusion rule and keep the values."""
    if normalize_modality(signal.modality) not in sequence.modalities:
        raise ValueError("The sequence must include the reference signal modality.")
    session.clock.start_times.update(sequence.start_times)
    session.clock.sync_methods.update(sequence.sync_methods)
    shift = 0.0 if sequence.clock == "own" else session.clock.signal_clock_shift(signal)
    start, end = sequence.window
    result = cut_interval_result(intervals, signal, start - shift, end - shift)
    session.interval_data.add(result)
    return {
        "result": result,
        "_provenance": {"sequence": sequence.to_dict(), "shift_seconds": shift},
    }
