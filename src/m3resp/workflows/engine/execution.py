"""Compiled-workflow execution loop (`run_workflow`)."""

from __future__ import annotations

import copy
import dataclasses
import time
import warnings
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from m3resp.core.exceptions import (
    M3RespWarning,
    QuantityWarning,
    ShortDataWarning,
    WorkflowSpecError,
)
from m3resp.core.session import M3Session
from m3resp.data.categories import category_path, is_category
from m3resp.data.processing import ProcessingHistory
from m3resp.emg.processing.ecg import WAVELET_NOISE_WINDOW_SECONDS
from m3resp.modalities.names import VENTILATOR
from m3resp.synchronization.sequences import RecordingSequence
from m3resp.synchronization.window_join import (
    join_window_sessions,
    join_window_values,
)
from m3resp.workflows.context import (
    RESOLVED_OUTPUT_DIR_KEY,
    SESSION_KEY,
    WorkflowContext,
)
from m3resp.workflows.lifecycle import (
    CancellationToken,
    CapturedWarning,
    EventSink,
    StepExecutionRecord,
    WorkflowExecutionError,
    WorkflowStatus,
    build_execution_context,
    make_event,
    new_run_id,
    optional_package_version,
    summarize_output_value,
    utc_now_iso,
)
from m3resp.workflows.registry import (
    PROVENANCE_KEY,
    get_step,
)
from m3resp.workflows.spec import WorkflowSpec, load_spec

if TYPE_CHECKING:
    # Deferred at runtime: compiler.py imports collect_diagnostics from this
    # package, so importing it back at module scope here would be circular.
    from m3resp.workflows.compiler import CompiledStep

from ._shared import WorkflowResult, _ensure_steps_registered
from .diagnostics import collect_diagnostics


def run_workflow(
    spec: str | Path | dict[str, Any] | WorkflowSpec,
    *,
    session: M3Session | None = None,
    emg_adapter: Any = None,
    eit_loader: Any = None,
    extra_context: dict[str, Any] | None = None,
    event_sink: EventSink | None = None,
    cancellation_token: CancellationToken | None = None,
    run_id: str | None = None,
) -> WorkflowResult:
    """Run a workflow's ordered steps and return their results and records.

    Captures and re-emits step warnings and records each executed step in the
    session's processing history. A cancellation request is checked before
    and after each step, preserving completed work. Workflow failures preserve
    session changes made before the error.

    Args:
        spec: A WorkflowSpec, dictionary, or YAML/JSON file path.
        session: Session to process and update; None creates a new session.
        emg_adapter: EMG adapter used when creating a new session.
        eit_loader: Custom EIT loader of a new session (see
            ``M3Session(eit_loader=...)``), for ``eit.load_custom``.
        extra_context: Values supplied under context keys before execution.
            These keys are treated as available during structural validation.
        event_sink: Optional callable receiving progress-event dictionaries
            for workflow and step starts, warnings, completion, failure and
            cancellation. It is called synchronously.
        cancellation_token: Optional flag for stopping between steps.
        run_id: Optional run identifier; a new identifier is generated when unset.

    Returns:
        WorkflowResult: Live session, context values, resolved step descriptions,
            execution records, timings in seconds and captured warnings. Status
            is succeeded or cancelled. An attached data-model recorder stores
            the run's outputs and supplies processing_run_id. Export operations
            occur through declared steps; `run_spec` also applies outputs settings
            and writes run manifests.

    Raises:
        WorkflowSpecError: If the spec or bindings are invalid, or a step
            returns an invalid output dictionary or omits a declared output.
        UnknownStepError: If the first structural error concerns an unknown step.
        WorkflowExecutionError: If a step function raises; the original exception
            is available through __cause__ and gathered step records are retained.
    """

    _ensure_steps_registered()
    parsed = load_spec(spec)
    ctx = WorkflowContext(
        session=session or M3Session(emg_adapter=emg_adapter, eit_loader=eit_loader),
        inputs=dict(parsed.inputs),
        root=parsed.root,
    )
    for key, value in (extra_context or {}).items():
        ctx.set(key, value)

    available = set(extra_context or ())
    # The changed defaults of the session have the lowest priority.
    session_defaults = ctx.session.defaults
    diagnostics = tuple(
        collect_diagnostics(parsed, available=available, defaults=session_defaults)
    )

    # Deferred import: compiler.py imports collect_diagnostics from this
    # module, so importing it at module scope here would be circular.
    from m3resp.workflows.compiler import compile_workflow

    compiled = compile_workflow(parsed, available=available, defaults=session_defaults)

    run_id = run_id or new_run_id()
    run_timestamp = utc_now_iso()
    execution_context = build_execution_context(
        run_id=run_id, run_timestamp=run_timestamp, seed=parsed.execution.seed
    )
    started_at = utc_now_iso()
    start_monotonic = time.monotonic()

    def emit(event_type: Any, **fields: Any) -> None:
        """Send a progress event to the caller's event sink when supplied."""

        if event_sink is not None:
            event_sink(make_event(event_type, run_id=run_id, **fields))

    emit("workflow_started", name=parsed.name, step_count=len(compiled.steps))

    run = _RunState(
        name=parsed.name,
        run_id=run_id,
        started_at=started_at,
        emit=emit,
        cancellation_token=cancellation_token,
    )
    status: WorkflowStatus = "succeeded"
    window_sessions: tuple[M3Session, ...] = ()

    for index, compiled_step in enumerate(compiled.steps):
        if run.cancelled():
            status = "cancelled"
            break
        sequences = _sequence_set(compiled_step, ctx)
        if sequences is not None:
            status = _run_sequences(compiled.steps[index:], ctx, sequences, run)
            break
        sequence = _several_window_sequence(compiled_step, ctx)
        if sequence is not None:
            status, window_sessions = _run_windows(
                compiled.steps[index:], ctx, sequence, run
            )
            break
        _execute_step(compiled_step, ctx, run)
        if run.cancelled():
            status = "cancelled"
            break

    finished_at = utc_now_iso()
    duration_seconds = time.monotonic() - start_monotonic
    if status == "succeeded":
        emit("workflow_completed", name=parsed.name, duration_seconds=duration_seconds)

    produced = {
        key: ctx.get(key)
        for key in ctx.values
        if key != SESSION_KEY and key not in parsed.inputs
    }
    step_records = run.step_records
    all_warnings = tuple(w for record in step_records for w in record.warnings)
    workflow_result = WorkflowResult(
        name=parsed.name,
        context=ctx,
        outputs=produced,
        run_id=run_id,
        status=status,
        started_at=started_at,
        finished_at=finished_at,
        duration_seconds=duration_seconds,
        compiled_workflow=compiled,
        step_records=tuple(step_records),
        diagnostics=diagnostics,
        warnings=all_warnings,
        execution_context=execution_context,
        resolved_output_dir=ctx.values.get(RESOLVED_OUTPUT_DIR_KEY),
        window_sessions=window_sessions,
    )
    if ctx.session.datamodel is not None:
        run_record = ctx.session.datamodel.record_workflow_result(workflow_result)
        workflow_result.processing_run_id = run_record.processing_run_id
    return workflow_result


@dataclass
class _RunState:
    """What the steps of one workflow run share: the run details and the records."""

    name: str
    run_id: str
    started_at: str
    emit: Callable[..., None]
    cancellation_token: CancellationToken | None
    step_records: list[StepExecutionRecord] = field(default_factory=list)

    def cancelled(self) -> bool:
        """Return whether the run is cancelled, and send the event the first time."""

        if self.cancellation_token is None or not self.cancellation_token.cancelled:
            return False
        self.emit("workflow_cancelled", name=self.name)
        return True


def _execute_step(
    compiled_step: CompiledStep,
    ctx: WorkflowContext,
    run: _RunState,
    *,
    window: int | None = None,
    sequence: str | None = None,
) -> None:
    """Run one step, store its outputs in the context and record it.

    Args:
        compiled_step (CompiledStep): The step.
        ctx (WorkflowContext): The context of the run, of one sequence or of
            one window.
        run (_RunState): The run details and the step records.
        window (int | None): The window number when the step runs on one
            window of a sequence.
        sequence (str | None): The name of the sequence when the step runs
            once for each sequence of ``sync.read_sequences``.

    Raises:
        WorkflowExecutionError: If the step function raises.
        WorkflowSpecError: If the step returns no mapping or omits an output.
    """

    window_fields: dict[str, Any] = {} if window is None else {"window": window}
    if sequence is not None:
        window_fields["sequence"] = sequence
    where = ", ".join(f"{key} {value}" for key, value in window_fields.items())
    record = StepExecutionRecord(
        step_id=compiled_step.id,
        position=compiled_step.position,
        operation_id=compiled_step.operation_id,
        status="running",
        started_at=utc_now_iso(),
        parameters=dict(compiled_step.parameters),
        input_context_keys=dict(compiled_step.input_bindings),
        output_context_keys=dict(compiled_step.output_bindings),
        optional_package_versions={
            package: optional_package_version(package)
            for package in compiled_step.optional_packages
        },
        window=window,
        sequence=sequence,
    )
    run.emit(
        "step_started",
        step_id=record.step_id,
        position=record.position,
        operation_id=record.operation_id,
        **window_fields,
    )

    definition = get_step(compiled_step.operation_id)
    kwargs = _bind_compiled_arguments(compiled_step, ctx)
    step_start = time.monotonic()
    caught: list[warnings.WarningMessage] = []
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            _warn_for_input_quantities(compiled_step, kwargs)
            result = definition.func(**kwargs)
            if result is None:
                result = {}
            if (
                not definition.record
                and isinstance(result, dict)
                and PROVENANCE_KEY in result
            ):
                warnings.warn(
                    f"Step '{compiled_step.operation_id}' returned "
                    f"'{PROVENANCE_KEY}' details, but it is registered "
                    "without record=True, so the details are not saved "
                    "in the session's provenance.",
                    M3RespWarning,
                    stacklevel=2,
                )
    except Exception as exc:
        # A warning issued right before the failure must still be
        # captured/re-emitted, not silently dropped - `caught` stays
        # bound and populated even though the `with` block raised.
        _replay_captured_warnings(caught, record, run.emit)
        record.status = "failed"
        record.finished_at = utc_now_iso()
        record.duration_seconds = time.monotonic() - step_start
        record.error = {"type": type(exc).__name__, "message": str(exc)}
        run.step_records.append(record)
        _record_processing_step(ctx, record)
        run.emit(
            "step_failed",
            step_id=record.step_id,
            position=record.position,
            error=record.error,
            **window_fields,
        )
        run.emit("workflow_failed", name=run.name)
        raise WorkflowExecutionError(
            step_id=compiled_step.id,
            position=compiled_step.position,
            operation_id=compiled_step.operation_id,
            message=f"{where}: {exc}" if where else str(exc),
            cause=exc,
            run_id=run.run_id,
            started_at=run.started_at,
            step_records=tuple(run.step_records),
        ) from exc

    _replay_captured_warnings(caught, record, run.emit)
    _store_compiled_outputs(compiled_step, ctx, result)

    record.status = "succeeded"
    record.finished_at = utc_now_iso()
    record.duration_seconds = time.monotonic() - step_start
    record.output_summaries = {
        name: summarize_output_value(result.get(name))
        for name in compiled_step.output_bindings
    }
    run.step_records.append(record)
    _record_processing_step(ctx, record)
    run.emit(
        "step_completed",
        step_id=record.step_id,
        position=record.position,
        duration_seconds=record.duration_seconds,
        **window_fields,
    )


# ------------------------------------------------- sequences with several windows


def _several_window_sequence(
    compiled_step: CompiledStep, ctx: WorkflowContext
) -> RecordingSequence | None:
    """Return the sequence with several windows that the step gets as input, if any."""

    for context_key in compiled_step.input_bindings.values():
        value = ctx.values.get(context_key)
        if isinstance(value, RecordingSequence) and len(value.windows) > 1:
            return value
    return None


def _run_windows(
    steps: Sequence[CompiledStep],
    ctx: WorkflowContext,
    sequence: RecordingSequence,
    run: _RunState,
    *,
    sequence_name: str | None = None,
) -> tuple[WorkflowStatus, tuple[M3Session, ...]]:
    """Run the remaining steps once for each window of a sequence, then join the outputs.

    Each window starts from a copy of the session and of the context as they
    are before the first step that gets the sequence; that step and every
    step after it get a sequence with the one window. Then each output is
    joined over the windows (`join_window_values`), and the results, the
    processing history and the provenance of the window sessions are added
    to the session of the workflow (`join_window_sessions`). The step
    records hold the window number.

    The export steps (category ``"export"``) run once, after the join, in
    their order in the workflow, so they write the joined values and the
    joined session.

    When the run is cancelled, the outputs of the windows that finished are
    joined, and the export steps do not run. The steps that ran in a window
    that did not finish keep their step records, but their outputs are left
    out.

    Args:
        steps (Sequence[CompiledStep]): The steps from the first step that
            gets the sequence on.
        ctx (WorkflowContext): The context of the run, or of one sequence.
        sequence (RecordingSequence): The sequence with several windows.
        run (_RunState): The run details and the step records.
        sequence_name (str | None): The name of the sequence for the step
            records, when the windows run inside the run of one sequence of
            ``sync.read_sequences``.

    Returns:
        tuple[WorkflowStatus, tuple[M3Session, ...]]: ``"succeeded"`` or
            ``"cancelled"``, and the session of each window that finished.
    """

    window_steps = [item for item in steps if not _is_export_step(item)]
    export_steps = [item for item in steps if _is_export_step(item)]
    _warn_short_windows(window_steps, sequence)
    before_values = dict(ctx.values)
    before_counts = _result_counts(ctx.session)
    before_events = copy.deepcopy(ctx.session.events)
    contexts: list[WorkflowContext] = []
    status: WorkflowStatus = "succeeded"
    for number, window in enumerate(sequence.windows, start=1):
        part = dataclasses.replace(sequence, windows=(window,))
        session = _session_copy(ctx.session)
        session.parameters["sequence_window"] = {
            "sequence": sequence.name,
            "window": number,
            "windows": len(sequence.windows),
            "start_time": window[0],
            "end_time": window[1],
        }
        values = {
            key: part if value is sequence else value
            for key, value in before_values.items()
            if key != SESSION_KEY
        }
        window_ctx = WorkflowContext(
            session=session, inputs=ctx.inputs, values=values, root=ctx.root
        )
        for compiled_step in window_steps:
            if run.cancelled():
                status = "cancelled"
                break
            _execute_step(
                compiled_step, window_ctx, run, window=number, sequence=sequence_name
            )
        if status == "cancelled":
            break
        contexts.append(window_ctx)

    if contexts:
        _join_windows(
            contexts, ctx, sequence, before_values, before_counts, before_events
        )
    sessions = tuple(window_ctx.session for window_ctx in contexts)
    if status == "cancelled":
        return status, sessions
    for compiled_step in export_steps:
        if run.cancelled():
            return "cancelled", sessions
        _execute_step(compiled_step, ctx, run)
    return status, sessions


# ------------------------------------------------- several sequences


def _sequence_set(
    compiled_step: CompiledStep, ctx: WorkflowContext
) -> dict[str, RecordingSequence] | None:
    """Return the sequences of ``sync.read_sequences`` that the step gets as its ``sequence`` input, if any."""

    for param, context_key in compiled_step.input_bindings.items():
        if param != "sequence":
            continue
        value = ctx.values.get(context_key)
        if (
            isinstance(value, dict)
            and value
            and all(isinstance(item, RecordingSequence) for item in value.values())
        ):
            return value
    return None


def _split_after_sequences(
    steps: Sequence[CompiledStep],
) -> tuple[list[CompiledStep], list[CompiledStep]]:
    """Split the steps into those of each sequence and those that run once after.

    The first collect step (category ``"collect"``, for example
    ``sync.sequence_table``) and every step after it run once, after all
    sequences, so they can read its output. Export steps before it run after
    all sequences too, in their order.

    Args:
        steps (Sequence[CompiledStep]): The steps from the first step that
            gets the sequences on.

    Returns:
        tuple[list[CompiledStep], list[CompiledStep]]: The steps of each
            sequence, and the steps that run once after all sequences.
    """

    categories = [get_step(item.operation_id).category for item in steps]
    split = categories.index("collect") if "collect" in categories else len(steps)
    sequence_steps = [
        item
        for item, category in zip(steps[:split], categories[:split], strict=True)
        if category != "export"
    ]
    after_steps = [
        item
        for item, category in zip(steps[:split], categories[:split], strict=True)
        if category == "export"
    ] + list(steps[split:])
    return sequence_steps, after_steps


def _check_sequence_run(
    sequence_steps: Sequence[CompiledStep],
    after_steps: Sequence[CompiledStep],
    session: M3Session,
    sequences: dict[str, RecordingSequence],
) -> None:
    """Stop before the sequences run when the run cannot finish.

    Raises:
        WorkflowSpecError: If a part with the name of a sequence exists and
            ``session.allow_overwrite`` is False, or an export step reads an
            output of the steps of the sequences (after the sequences, that
            output holds one value for each sequence).
    """

    existing = [name for name in sequences if name in session.parts]
    if existing and not session.allow_overwrite:
        msg = (
            f"The session has parts named {existing} already. Remove them, or "
            "set session.allow_overwrite to replace them."
        )
        raise WorkflowSpecError(msg)
    per_sequence = {
        key for item in sequence_steps for key in item.output_bindings.values()
    }
    for item in after_steps:
        if get_step(item.operation_id).category != "export":
            continue
        read = sorted(set(item.input_bindings.values()) & per_sequence)
        if read:
            msg = (
                f"Step '{item.id}' ({item.operation_id}) runs once after all "
                f"sequences, but reads {read}, which the steps of the sequences "
                "give once for each sequence. Export the session instead "
                "(export.session_summary writes every part), or collect the "
                "values first, for example with sync.sequence_table."
            )
            raise WorkflowSpecError(msg)


def _run_sequences(
    steps: Sequence[CompiledStep],
    ctx: WorkflowContext,
    sequences: dict[str, RecordingSequence],
    run: _RunState,
) -> WorkflowStatus:
    """Run the remaining steps once for each sequence and store each result as a part.

    Each sequence starts from a copy of the session and of the context as
    they are before the first step that gets the sequences; that step and
    every step after it get the one sequence. The steps before it ran once,
    on the whole recording, so their outputs are the same for every
    sequence. A sequence with several windows runs its windows as
    `_run_windows` does, and their results are joined into its part.

    After each sequence, its session is stored with `M3Session.add_part`:
    it keeps the records and the processing history of the whole run, and
    only the results of its own steps. Each output of the steps of the
    sequences is then stored in the context as a dictionary of the value of
    each sequence, by name. The export steps (category ``"export"``) and the
    collect steps (category ``"collect"``, for example
    ``sync.sequence_table``) run once, after all sequences, in their order in
    the workflow.

    When the run is cancelled, the sequences that finished are stored, and
    the export and collect steps do not run.

    Args:
        steps (Sequence[CompiledStep]): The steps from the first step that
            gets the sequences on.
        ctx (WorkflowContext): The context of the run.
        sequences (dict[str, RecordingSequence]): The sequences, by name.
        run (_RunState): The run details and the step records.

    Returns:
        WorkflowStatus: ``"succeeded"`` or ``"cancelled"``.
    """

    sequence_steps, after_steps = _split_after_sequences(steps)
    _check_sequence_run(sequence_steps, after_steps, ctx.session, sequences)
    before_values = dict(ctx.values)
    before_counts = _result_counts(ctx.session)
    before_events = copy.deepcopy(ctx.session.events)
    outputs: dict[str, dict[str, Any]] = {}
    status: WorkflowStatus = "succeeded"
    for name, sequence in sequences.items():
        if len(sequence.windows) == 1:
            _warn_short_windows(sequence_steps, sequence)
        session = _session_copy(ctx.session, with_parts=False)
        values = {
            key: sequence if value is sequences else value
            for key, value in before_values.items()
            if key != SESSION_KEY
        }
        sequence_ctx = WorkflowContext(
            session=session, inputs=ctx.inputs, values=values, root=ctx.root
        )
        if len(sequence.windows) > 1:
            status, _ = _run_windows(
                sequence_steps, sequence_ctx, sequence, run, sequence_name=name
            )
        else:
            for compiled_step in sequence_steps:
                if run.cancelled():
                    status = "cancelled"
                    break
                _execute_step(compiled_step, sequence_ctx, run, sequence=name)
        if status == "cancelled":
            break
        part = _keep_new_results(sequence_ctx.session, before_counts, before_events)
        _drop_unwritten_recordings(part, sequence_steps)
        part.parameters["sequence"] = sequence.to_dict()
        ctx.session.add_part(part, overwrite=True)
        for key, value in sequence_ctx.values.items():
            if key != SESSION_KEY and (
                key not in before_values or value is not before_values[key]
            ):
                outputs.setdefault(key, {})[name] = value

    for key, by_sequence in outputs.items():
        ctx.set(key, by_sequence)
    if status == "cancelled":
        return status
    for compiled_step in after_steps:
        if run.cancelled():
            return "cancelled"
        _execute_step(compiled_step, ctx, run)
    return status


def _keep_new_results(
    session: M3Session, counts: dict[str, int], events: dict[str, Any]
) -> M3Session:
    """Remove from a sequence session the results it had before its steps ran.

    The sequence session started as a copy of the workflow session, so it
    also holds the results of the steps on the whole recording. Its records
    (provenance and processing history) stay whole.

    Args:
        session (M3Session): The session of one sequence.
        counts (dict[str, int]): `_result_counts` of the workflow session
            before the sequences ran.
        events (dict[str, Any]): A copy of the events of the workflow session
            before the sequences ran.

    Returns:
        M3Session: The same session.
    """

    view = _new_results(session, counts, events)
    for name in _RESULT_COLLECTIONS:
        setattr(session, name, getattr(view, name))
    session.linked_breaths = view.linked_breaths
    session.events = view.events
    return session


def _drop_unwritten_recordings(
    part: M3Session, sequence_steps: Sequence[CompiledStep]
) -> None:
    """Remove from a part the copies of the recordings that no step of its sequence wrote.

    The part started as a full copy of the session of the workflow. A step
    that loads or cuts a recording declares ``session.raw.<modality>`` in
    its session writes; the part keeps those recordings only, so it does not
    hold a full copy of each recording.

    Args:
        part (M3Session): The part of one sequence.
        sequence_steps (Sequence[CompiledStep]): The steps of the sequences.
    """

    written = {
        target.removeprefix("session.raw.")
        for item in sequence_steps
        for target in get_step(item.operation_id).session_writes
        if target.startswith("session.raw.")
    }
    for modality in ("eit", "emg"):
        if modality not in written:
            setattr(part, modality, None)
            part.raw.pop(modality, None)
    if VENTILATOR not in written:
        part.ventilators = {}
        part.ventilator = None
        part.raw.pop(VENTILATOR, None)
        part.raw.pop("vent", None)


def _is_export_step(compiled_step: CompiledStep) -> bool:
    """Return whether the step writes files (registered with category ``"export"``)."""

    return get_step(compiled_step.operation_id).category == "export"


def _join_windows(
    contexts: Sequence[WorkflowContext],
    ctx: WorkflowContext,
    sequence: RecordingSequence,
    before_values: dict[str, Any],
    before_counts: dict[str, int],
    before_events: dict[str, Any],
) -> None:
    """Join the outputs of the finished windows into the workflow context and session.

    Args:
        contexts (Sequence[WorkflowContext]): The context of each finished
            window, in window order.
        ctx (WorkflowContext): The context of the workflow.
        sequence (RecordingSequence): The sequence with several windows.
        before_values (dict[str, Any]): The context values before the windows ran.
        before_counts (dict[str, int]): `_result_counts` of the workflow
            session before the windows ran.
        before_events (dict[str, Any]): A copy of the events of the workflow
            session before the windows ran.
    """

    numbers = list(range(1, len(contexts) + 1))
    keys: list[str] = []
    for window_ctx in contexts:
        keys.extend(
            key
            for key, value in window_ctx.values.items()
            if key not in keys
            and key != SESSION_KEY
            and before_values.get(key) is not sequence
            and (key not in before_values or value is not before_values[key])
        )
    for key in keys:
        present = [
            (number, window_ctx.values[key])
            for number, window_ctx in zip(numbers, contexts, strict=True)
            if key in window_ctx.values
        ]
        ctx.set(
            key,
            join_window_values(
                [value for _, value in present], [number for number, _ in present]
            ),
        )
    join_window_sessions(
        [
            _new_results(window_ctx.session, before_counts, before_events)
            for window_ctx in contexts
        ],
        into=ctx.session,
    )


def _warn_short_windows(
    steps: Sequence[CompiledStep], sequence: RecordingSequence
) -> None:
    """Warn for each window that is shorter than the longest window setting of the steps.

    Warns:
        ShortDataWarning: When a window is shorter than a setting whose name
            ends with ``window_seconds`` (for example the 7.5 s of the EMG
            moving baseline), or than 15 s with the wavelet ECG removal,
            whose noise estimate uses a 15 s window.
    """

    longest: tuple[float, str] | None = None
    for compiled_step in steps:
        for name, value in compiled_step.parameters.items():
            if name.endswith("window_seconds") and isinstance(value, int | float):
                seconds = float(value)
                label = f"{name} = {seconds:g} s of step '{compiled_step.id}'"
            elif name == "ecg_removal_method" and value == "wavelet":
                seconds = WAVELET_NOISE_WINDOW_SECONDS
                label = (
                    f"the {seconds:g} s noise window of the wavelet ECG removal "
                    f"of step '{compiled_step.id}'"
                )
            else:
                continue
            if longest is None or seconds > longest[0]:
                longest = (seconds, label)
    if longest is None:
        return
    for number, (start, end) in enumerate(sequence.windows, start=1):
        if end - start < longest[0]:
            warnings.warn(
                f"Sequence {sequence.name!r}: window {number} ({start:g} to "
                f"{end:g} s) is {end - start:g} s long, shorter than "
                f"{longest[1]}. Results near the edges of this window can "
                "differ from those of a longer window.",
                ShortDataWarning,
                stacklevel=4,
            )


def _session_copy(session: M3Session, *, with_parts: bool = True) -> M3Session:
    """Return a full copy of the session for one window or sequence, without its data-model recorder.

    Args:
        session (M3Session): The session of the workflow.
        with_parts (bool): Copy the parts of the session too.

    Returns:
        M3Session: The copy.
    """

    recorder, parts = session.datamodel, session.parts
    session.datamodel = None
    if not with_parts:
        session.parts = {}
    try:
        return copy.deepcopy(session)
    finally:
        session.datamodel, session.parts = recorder, parts


#: The collections of a session whose items the window runs add.
_RESULT_COLLECTIONS = (
    "signals",
    "interval_data",
    "parameter_results",
    "quality",
    "pixel_masks",
)


def _result_counts(session: M3Session) -> dict[str, int]:
    """Return the number of items in each result collection of the session."""

    counts = {name: len(getattr(session, name).items) for name in _RESULT_COLLECTIONS}
    counts["linked_breaths"] = len(session.linked_breaths)
    counts["processing_history"] = len(session.processing_history)
    counts["provenance"] = len(session.provenance)
    return counts


def _new_results(
    session: M3Session, counts: dict[str, int], events: dict[str, Any]
) -> M3Session:
    """Return a shallow copy of a window session with only the results of the window run.

    The window session started as a copy of the workflow session, so it also
    holds the results, processing history and provenance from before the
    window runs; these stay in the workflow session once.
    """

    view = copy.copy(session)
    for name in _RESULT_COLLECTIONS:
        collection = getattr(session, name)
        setattr(view, name, type(collection)(items=collection.items[counts[name] :]))
    view.linked_breaths = session.linked_breaths[counts["linked_breaths"] :]
    view.processing_history = ProcessingHistory(
        steps=session.processing_history.steps[counts["processing_history"] :]
    )
    view.provenance = session.provenance[counts["provenance"] :]
    view.events = {
        name: value
        for name, value in session.events.items()
        if name not in events or value != events[name]
    }
    return view


def _replay_captured_warnings(
    caught: list[warnings.WarningMessage],
    record: StepExecutionRecord,
    emit: Any,
) -> None:
    """Store each captured warning on the step's record, emit a
    ``step_warning`` event, and re-raise it through the normal warnings
    machinery so a caller's own filters/``-W error``/
    ``pytest.warns`` still see it exactly once - it was only ever
    suppressed from display while captured, never dropped.
    """

    for warning in caught:
        captured = CapturedWarning(
            message=str(warning.message), category=warning.category.__name__
        )
        record.warnings.append(captured)
        emit(
            "step_warning",
            step_id=record.step_id,
            position=record.position,
            message=captured.message,
            category=captured.category,
        )
        warnings.warn_explicit(
            warning.message, warning.category, warning.filename, warning.lineno
        )
    caught.clear()


def _record_processing_step(ctx: WorkflowContext, record: StepExecutionRecord) -> None:
    """Add an executed step's settings, input/output keys and status to history."""

    ctx.session.processing_history.record(
        record.operation_id,
        input_keys=list(record.input_context_keys.values()),
        output_keys=list(record.output_context_keys.values()),
        parameters=dict(record.parameters),
        timestamp=record.finished_at or record.started_at or utc_now_iso(),
        status=record.status,
        optional_package_versions=dict(record.optional_package_versions),
    )


def _warn_for_input_quantities(
    compiled_step: CompiledStep, kwargs: dict[str, Any]
) -> None:
    """Warn when an input value holds another quantity than the step needs.

    The check reads the ``category`` of each input value (a ``Signal``,
    ``PixelMap``, ``ParameterResult`` or a list of these) for the inputs
    that have a ``quantity``. A category outside the category tree gives no
    warning.

    Warns:
        QuantityWarning: When a category in the tree is not the quantity of
            the input and not a category under it.
    """

    for artifact in compiled_step.input_artifacts:
        if artifact.quantity is None or artifact.name not in kwargs:
            continue
        value = kwargs[artifact.name]
        items = value if isinstance(value, list | tuple) else [value]
        for item in items:
            category = getattr(item, "category", None)
            if not isinstance(category, str) or not category_path(category):
                continue
            if is_category(category, artifact.quantity):
                continue
            name = getattr(item, "name", None)
            label = f"{name!r}" if name else "the value"
            warnings.warn(
                f"Step '{compiled_step.operation_id}' input '{artifact.name}' "
                f"needs {artifact.quantity} data, but {label} holds {category} "
                "data. The step runs; check that the right signal is connected.",
                QuantityWarning,
                stacklevel=2,
            )


def _bind_compiled_arguments(
    compiled_step: CompiledStep, ctx: WorkflowContext
) -> dict[str, Any]:
    """Build call arguments from context inputs and resolved static settings.

    Missing optional context inputs use the step function's defaults.
    Raises WorkflowSpecError for a missing required context key.
    """

    kwargs: dict[str, Any] = {}
    for param, context_key in compiled_step.input_bindings.items():
        if param in compiled_step.optional_bindings and not ctx.has(context_key):
            # Nothing produced it; let the step fall back to its own default.
            continue
        kwargs[param] = ctx.get(context_key)
    kwargs.update(compiled_step.parameters)
    return kwargs


def _store_compiled_outputs(
    compiled_step: CompiledStep, ctx: WorkflowContext, result: Any
) -> None:
    """Store each declared output under its compiled context key.

    Raises WorkflowSpecError if result is not a dictionary or a declared
    output is missing.
    """

    if not isinstance(result, dict):
        msg = (
            f"Step #{compiled_step.position} '{compiled_step.operation_id}' must "
            f"return a mapping of outputs or None, got {type(result).__name__}."
        )
        raise WorkflowSpecError(msg)
    for name, context_key in compiled_step.output_bindings.items():
        if name not in result:
            msg = (
                f"Step #{compiled_step.position} '{compiled_step.operation_id}' "
                f"declared output '{name}' but did not return it."
            )
            raise WorkflowSpecError(msg)
        ctx.set(context_key, result[name])
