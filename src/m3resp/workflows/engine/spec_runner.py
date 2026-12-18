"""Spec-file loading, running, and output/manifest writing (`run_spec`)."""

from __future__ import annotations

import os
import warnings
from pathlib import Path
from typing import Any

from m3resp.core.exceptions import OldNameWarning
from m3resp.core.session import M3Session
from m3resp.workflows.context import (
    RESOLVED_OUTPUT_DIR_KEY,
)
from m3resp.workflows.lifecycle import (
    CancellationToken,
    EventSink,
    WorkflowExecutionError,
    new_run_id,
    utc_now_iso,
)
from m3resp.workflows.spec import WorkflowSpec, load_spec

from ._shared import WorkflowResult
from .execution import run_workflow


def _resolve_output_mode(spec: WorkflowSpec) -> tuple[str, bool]:
    """Return (output mode, whether it was inferred from the steps).

    Use the stated mode when supplied. Otherwise choose explicit when any
    step name starts with ``"export."``, and automatic for other workflows.
    Specs with ``schema_version`` always state the mode when ``outputs.dir``
    is set, so only older specs without it have their mode inferred.
    """

    if spec.outputs.mode is not None:
        return spec.outputs.mode, False
    has_export_step = any(step.uses.startswith("export.") for step in spec.steps)
    return ("explicit" if has_export_step else "automatic"), True


def run_spec(
    path: str | Path,
    *,
    session: M3Session | None = None,
    emg_adapter: Any = None,
    eit_loader: Any = None,
    event_sink: EventSink | None = None,
    cancellation_token: CancellationToken | None = None,
    defaults_file: str | os.PathLike[str] | None = None,
) -> WorkflowResult:
    """Run a workflow file, write its manifest and apply its export settings.

    Resolves a timestamped output directory once for the run and supplies it,
    output settings and experiment metadata to the steps. An inferred output
    mode in an unversioned spec emits a FutureWarning.

    Args:
        path: YAML or JSON workflow file. Relative paths within the file are
            resolved against its parent directory.
        session: Session to process; None creates a new session.
        emg_adapter: EMG adapter used when creating a new session.
        eit_loader: Custom EIT loader of a new session (see
            ``M3Session(eit_loader=...)``), for ``eit.load_custom``.
        event_sink: Optional synchronous progress-event receiver.
        cancellation_token: Optional flag checked between steps.
        defaults_file: A defaults file with changed step settings that
            replaces the ``defaults_file`` of the workflow for this run. A
            relative path is resolved against the current working directory.

    Returns:
        WorkflowResult: The executed workflow's results, with its resolved
            output directory and manifest path when configured. Automatic mode
            exports the successful session; explicit mode uses the declared
            export steps. Requested figures are saved for successful runs in
            either mode. With outputs.dir and a mode other than none, writes
            run_manifest.json before execution and replaces it with the terminal
            run state before applying automatic exports.

    Raises:
        WorkflowSpecError: If the spec or workflow bindings are invalid.
        UnknownStepError: If the first structural error names an unknown step.
        WorkflowExecutionError: If a step function fails. The failure is written
            to the configured manifest before this error is re-raised.
        OSError: If the spec cannot be read or an output cannot be written.
    """

    from m3resp.workflows.manifest import build_manifest, write_manifest_atomic
    from m3resp.workflows.utils import default_run_timestamp, resolve_output_dir

    parsed = load_spec(path, defaults_file=defaults_file)
    mode, inferred = _resolve_output_mode(parsed)
    if inferred:
        warnings.warn(
            f"Workflow outputs.mode was not set; inferred {mode!r} from the "
            "presence/absence of an 'export.*' step. This becomes required "
            "once 'schema_version' is set.",
            OldNameWarning,
            stacklevel=2,
        )

    run_timestamp = default_run_timestamp()
    resolved_output_dir = (
        resolve_output_dir(
            parsed.outputs.dir,
            timestamped=parsed.outputs.timestamped,
            timestamp=run_timestamp,
        )
        if parsed.outputs.dir is not None and mode != "none"
        else None
    )
    extra: dict[str, Any] = {
        "_spec_outputs": parsed.outputs,
        "_spec_experiment": parsed.experiment,
        RESOLVED_OUTPUT_DIR_KEY: resolved_output_dir,
        "_run_timestamp": run_timestamp if parsed.outputs.timestamped else None,
    }

    run_id = new_run_id()
    manifest_path = (
        resolved_output_dir / "run_manifest.json"
        if resolved_output_dir is not None
        else None
    )
    if manifest_path is not None:
        started_at = utc_now_iso()
        write_manifest_atomic(
            manifest_path,
            build_manifest(
                run_id=run_id,
                status="running",
                workflow_name=parsed.name,
                spec=parsed,
                started_at=started_at,
                output_dir=resolved_output_dir,
            ),
        )

    try:
        result = run_workflow(
            parsed,
            session=session,
            emg_adapter=emg_adapter,
            eit_loader=eit_loader,
            extra_context=extra,
            event_sink=event_sink,
            cancellation_token=cancellation_token,
            run_id=run_id,
        )
    except WorkflowExecutionError as exc:
        if manifest_path is not None:
            _write_failed_manifest(manifest_path, parsed, exc)
        raise

    if manifest_path is not None:
        result.manifest_path = _write_result_manifest(
            manifest_path, parsed, result, resolved_output_dir
        )

    _apply_outputs(parsed, result, mode=mode)
    return result


def _write_failed_manifest(
    manifest_path: Path, spec: WorkflowSpec, exc: WorkflowExecutionError
) -> None:
    """Write a failed-run manifest with the error and gathered step records."""

    from m3resp.workflows.manifest import build_manifest, write_manifest_atomic

    write_manifest_atomic(
        manifest_path,
        build_manifest(
            run_id=exc.run_id or "unknown",
            status="failed",
            workflow_name=spec.name,
            spec=spec,
            started_at=exc.started_at,
            finished_at=utc_now_iso(),
            step_records=exc.step_records,
            error={
                "step_id": exc.step_id,
                "position": exc.position,
                "operation_id": exc.operation_id,
                "message": str(exc),
            },
        ),
    )


def _write_result_manifest(
    manifest_path: Path,
    spec: WorkflowSpec,
    result: WorkflowResult,
    output_dir: Path | None,
) -> Path:
    """Write the completed run's state, records and optional file checksums."""

    from m3resp.workflows.manifest import (
        build_manifest,
        collect_input_checksums,
        write_manifest_atomic,
    )

    checksums = collect_input_checksums(result) if spec.outputs.checksums else None
    return write_manifest_atomic(
        manifest_path,
        build_manifest(
            run_id=result.run_id or "unknown",
            status=result.status,
            workflow_name=spec.name,
            spec=spec,
            started_at=result.started_at,
            finished_at=result.finished_at,
            duration_seconds=result.duration_seconds,
            output_dir=output_dir,
            step_records=result.step_records,
            diagnostics=result.diagnostics,
            warnings=result.warnings,
            execution_context=result.execution_context,
            checksums=checksums,
        ),
    )


def _apply_outputs(spec: WorkflowSpec, result: WorkflowResult, *, mode: str) -> None:
    """Apply configured figures and automatic session exports after execution.

    A successful run with an output directory may save figures in automatic
    or explicit mode. Automatic mode also writes the configured session files.
    Cancelled runs skip these exports; mode none skips this output handling.
    """

    out = spec.outputs
    if out.dir is None or mode == "none":
        return

    output_dir = result.context.values.get(RESOLVED_OUTPUT_DIR_KEY) or Path(out.dir)

    if out.figures and result.status == "succeeded":
        output_dir.mkdir(parents=True, exist_ok=True)
        from m3resp.visualization.eit_figures import save_eit_figures

        save_eit_figures(result.context.values, output_dir, session=result.session)

    if mode == "explicit":
        return

    if result.status != "succeeded":
        return

    output_dir.mkdir(parents=True, exist_ok=True)

    session = result.session

    _maybe_assemble_eit(result)

    from m3resp.export.session_export import export_session_summary

    export_session_summary(
        session,
        output_dir,
        summary_json=out.summary_json,
        event_csvs=out.event_csvs,
        parameters_csv=out.parameters_csv,
        postprocessing=out.postprocessing,
        structured_export=out.structured_export,
        processing_run_id=result.processing_run_id,
    )

    _maybe_log_summary(session, output_dir, spec)


def _maybe_assemble_eit(result: WorkflowResult) -> None:
    """Store the available EIT context outputs in session.processed when raw_eit exists."""

    section_keys = (
        {
            key
            for step in result.compiled_workflow.steps
            if step.scope
            for key in step.output_bindings.values()
        }
        if result.compiled_workflow
        else set()
    )
    ctx = {
        key: value
        for key, value in result.context.values.items()
        if key not in section_keys
    }
    if "raw_eit" not in ctx:
        return

    filtered_eit = ctx.get("filtered_eit")
    result.session.processed["eit"] = {
        "raw_eit": ctx.get("raw_eit"),
        "filter_mode": _infer_filter_mode(filtered_eit),
        "filter_captures": ctx.get("filter_captures", {}),
        "rate_detector": ctx.get("rate_detector"),
        "rate_captures": ctx.get("rate_captures", {}),
        "respiratory_rate_hz": ctx.get("respiratory_rate_hz"),
        "heart_rate_hz": ctx.get("heart_rate_hz"),
        "filtered_eit": filtered_eit,
        "filtered_global_impedance": ctx.get("global_impedance"),
        "breath_intervals": ctx.get("breath_intervals"),
        "continuous_tiv": ctx.get("continuous_tiv_result"),
        "eeli": ctx.get("eeli_result"),
        "pixel_tiv": ctx.get("pixel_tiv_result"),
        "pixel_eeli": ctx.get("pixel_eeli_result"),
        "pixel_breaths": ctx.get("pixel_breaths"),
        "tiv_lungspace_mask": ctx.get("tiv_lungspace_result"),
        "amplitude_lungspace_mask": ctx.get("amplitude_lungspace_result"),
        "watershed_lungspace_mask": ctx.get("watershed_lungspace_result"),
        "size_filtered_roi_mask": ctx.get("size_filtered_roi_result"),
    }


def _infer_filter_mode(filtered_eit: Any) -> str:
    """Return the filter that made the filtered pixel impedance.

    Args:
        filtered_eit (Any): The ``filtered_eit`` output of a workflow: a
            ``Signal`` from ``eit.mdn_filter`` or ``eit.butterworth_filter``
            (the step name is in ``metadata["operation"]``), or None.

    Returns:
        str: ``"mdn"``, the Butterworth mode (``"lowpass"``, ``"highpass"``,
            ``"bandpass"`` or ``"bandstop"``), ``"sections"`` for mixed filtering,
            or ``"none"``.
    """

    if filtered_eit is None:
        return "none"
    metadata = getattr(filtered_eit, "metadata", None) or {}
    operation = metadata.get("operation")
    if "recombination" in metadata:
        sections = metadata["recombination"]
        modes = {
            "mdn"
            if piece.get("operation") == "eit.mdn_filter"
            else piece.get("parameters", {}).get("mode", "none")
            for piece in sections["sections"]
        }
        if len(modes) == 1 and not sections["filled_ranges"]:
            return str(next(iter(modes)))
        return "sections"
    if operation == "eit.mdn_filter":
        return "mdn"
    if operation == "eit.butterworth_filter":
        return str(metadata.get("parameters", {}).get("mode", "none"))
    return "none"


def _maybe_log_summary(
    session: M3Session, output_dir: Path, spec: WorkflowSpec
) -> None:
    """Log a compact workflow summary if loguru is available."""

    try:
        from loguru import logger

        from m3resp.workflows.utils import log_workflow_summary
    except ImportError:
        return

    from m3resp.workflows.summaries import (
        summarize_eit,
        summarize_emg,
        summarize_multimodal,
    )

    has_eit = "eit" in session.processed
    has_emg = "emg" in session.processed
    if has_eit and has_emg:
        summary = summarize_multimodal(session, include_eit=True, include_emg=True)
    elif has_eit:
        summary = summarize_eit(session)
    elif has_emg:
        summary = summarize_emg(session)
    else:
        summary = {}

    if summary:
        log_workflow_summary(spec.name, output_dir, summary)
    else:
        logger.success("{} complete. Output: {}", spec.name, output_dir)
