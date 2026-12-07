"""Compiled-workflow execution loop (`run_workflow`)."""

from __future__ import annotations

import time
import warnings
from pathlib import Path
from typing import TYPE_CHECKING, Any

from m3resp.core.exceptions import M3RespWarning, QuantityWarning, WorkflowSpecError
from m3resp.core.session import M3Session
from m3resp.data.categories import category_path, is_category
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

    step_records: list[StepExecutionRecord] = []
    status: WorkflowStatus = "succeeded"

    for compiled_step in compiled.steps:
        if cancellation_token is not None and cancellation_token.cancelled:
            status = "cancelled"
            emit("workflow_cancelled", name=parsed.name)
            break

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
        )
        emit(
            "step_started",
            step_id=record.step_id,
            position=record.position,
            operation_id=record.operation_id,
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
            _replay_captured_warnings(caught, record, emit)
            record.status = "failed"
            record.finished_at = utc_now_iso()
            record.duration_seconds = time.monotonic() - step_start
            record.error = {"type": type(exc).__name__, "message": str(exc)}
            step_records.append(record)
            _record_processing_step(ctx, record)
            emit(
                "step_failed",
                step_id=record.step_id,
                position=record.position,
                error=record.error,
            )
            emit("workflow_failed", name=parsed.name)
            raise WorkflowExecutionError(
                step_id=compiled_step.id,
                position=compiled_step.position,
                operation_id=compiled_step.operation_id,
                message=str(exc),
                cause=exc,
                run_id=run_id,
                started_at=started_at,
                step_records=tuple(step_records),
            ) from exc

        _replay_captured_warnings(caught, record, emit)
        _store_compiled_outputs(compiled_step, ctx, result)

        record.status = "succeeded"
        record.finished_at = utc_now_iso()
        record.duration_seconds = time.monotonic() - step_start
        record.output_summaries = {
            name: summarize_output_value(result.get(name))
            for name in compiled_step.output_bindings
        }
        step_records.append(record)
        _record_processing_step(ctx, record)
        emit(
            "step_completed",
            step_id=record.step_id,
            position=record.position,
            duration_seconds=record.duration_seconds,
        )

        if cancellation_token is not None and cancellation_token.cancelled:
            status = "cancelled"
            emit("workflow_cancelled", name=parsed.name)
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
    )
    if ctx.session.datamodel is not None:
        run = ctx.session.datamodel.record_workflow_result(workflow_result)
        workflow_result.processing_run_id = run.processing_run_id
    return workflow_result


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
