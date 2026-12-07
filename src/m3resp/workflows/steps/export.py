"""Registered export workflow steps."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Any

from m3resp.core.session import M3Session
from m3resp.export.session_export import export_session_summary
from m3resp.workflows.context import RESOLVED_OUTPUT_DIR_KEY
from m3resp.workflows.registry import StepArtifact, register_step
from m3resp.workflows.step_settings import Setting
from m3resp.workflows.utils import write_json


@register_step(
    "export.scalar_file",
    reads={"value": "value"},
    summary="Write a single scalar value to a text file.",
    description="Write a single scalar value to a plain text file, formatted to a fixed decimal precision.",
    category="export",
    input_artifacts=(
        StepArtifact(
            name="value",
            artifact_type="scalar_metric",
            description="Scalar value to write.",
        ),
    ),
    output_artifacts=(
        StepArtifact(
            name="result_path",
            artifact_type="file_path",
            description="Path to the written text file.",
        ),
    ),
)
def scalar_file(
    value: float,
    *,
    path: Annotated[str, Setting(path="file")],
    precision: Annotated[int, Setting(minimum=0)] = 8,
) -> dict[str, Any]:
    """Write a single scalar value to a text file.

    Args:
        value (float): Scalar value to write.
        path (str): Output file path.
        precision (int): Number of decimal places written.

    Returns:
        dict[str, Any]: The output ``result_path``.
    """

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(f"{float(value):.{precision}f}", encoding="utf-8")
    return {"result_path": str(target)}


@register_step(
    "export.json_file",
    reads={"payload": "summary"},
    summary="Write a mapping payload to a JSON file.",
    description="Write a JSON-safe mapping payload to disk as a formatted JSON file.",
    category="export",
    input_artifacts=(
        StepArtifact(
            name="payload",
            artifact_type="mapping",
            description="JSON-safe mapping to write.",
        ),
    ),
    output_artifacts=(
        StepArtifact(
            name="json_path",
            artifact_type="file_path",
            description="Path to the written JSON file.",
        ),
    ),
)
def json_file(
    payload: dict[str, Any], *, path: Annotated[str, Setting(path="file")]
) -> dict[str, Any]:
    """Write a mapping payload to a JSON file.

    Args:
        payload (dict[str, Any]): JSON-safe mapping to write.
        path (str): Output file path.

    Returns:
        dict[str, Any]: The output ``json_path``.
    """

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    write_json(target, payload)
    return {"json_path": str(target)}


@register_step(
    "export.session_summary",
    reads={"session": "session"},
    summary="Export the session summary (JSON, event CSVs, parameters) to disk.",
    description=(
        "Export the full session summary to a directory: JSON summary, event "
        "CSVs, parameters CSV, postprocessing artifacts, and/or the "
        "structured (array + scalar) export, each independently toggleable."
    ),
    category="export",
    session_reads=(
        "session.parameter_results",
        "session.interval_data",
        "session.pixel_masks",
        "session.quality",
        "session.signals",
        "session.events",
        "session.processing_history",
    ),
    input_artifacts=(
        StepArtifact(
            name="session",
            artifact_type="m3session",
            default_context_key="session",
            description="Session whose accumulated results are exported.",
            public=False,
        ),
    ),
    output_artifacts=(
        StepArtifact(
            name="output_dir",
            artifact_type="directory_path",
            description="Directory the summary was written into.",
        ),
    ),
)
def session_summary(
    session: M3Session,
    *,
    output_dir: Annotated[str, Setting(path="directory")],
    summary_json: bool = True,
    event_csvs: bool = True,
    parameters_csv: bool = True,
    postprocessing: bool = True,
    structured_export: bool = True,
) -> dict[str, Any]:
    """Export session summaries and scientific results to a directory.

    Args:
        session: Session containing the results to export.
        output_dir (str): Directory the summary is written into (created if missing).
        summary_json (bool): Write a JSON session summary.
        event_csvs (bool): Write one CSV per event collection.
        parameters_csv (bool): Write a CSV of scalar derived parameters.
        postprocessing (bool): Write postprocessing (figure/report) artifacts.
        structured_export (bool): Write the structured scalar-CSV plus array-archive
            export.

    Returns:
        dict[str, Any]: ``output_dir`` as the path used for the export.

    Raises:
        ValueError: If per-interval array values have different shapes.
        OSError: If the directory or files cannot be written.
    """

    target = Path(output_dir)
    target.mkdir(parents=True, exist_ok=True)
    export_session_summary(
        session,
        target,
        summary_json=summary_json,
        event_csvs=event_csvs,
        parameters_csv=parameters_csv,
        postprocessing=postprocessing,
        structured_export=structured_export,
    )
    return {"output_dir": str(target)}


@register_step(
    "export.rotarc_result",
    reads={
        "value": "cv",
        "_spec_outputs": "_spec_outputs",
        "_spec_experiment": "_spec_experiment",
        "_resolved_output_dir": RESOLVED_OUTPUT_DIR_KEY,
        "session": "session",
    },
    summary="Write ROTARC breath-duration CV to a named result file and rotarc_summary.json.",
    description=(
        "ROTARC-specific export: derives the output path from the spec's "
        "'experiment:'/'outputs:' sections, writes the scalar result plus "
        "'rotarc_summary.json', and runs the same session export as "
        "'export.session_summary' alongside it."
    ),
    category="export",
    session_reads=(
        "session.parameter_results",
        "session.interval_data",
        "session.pixel_masks",
        "session.quality",
        "session.signals",
        "session.events",
        "session.processing_history",
    ),
    input_artifacts=(
        StepArtifact(
            name="value",
            artifact_type="scalar_metric",
            description="Breath-duration CV to write.",
        ),
        StepArtifact(
            name="session",
            artifact_type="m3session",
            default_context_key="session",
            description="Session whose accumulated results are exported alongside the result file.",
            public=False,
        ),
        StepArtifact(
            name="_spec_outputs",
            artifact_type="spec_outputs_config",
            default_context_key="_spec_outputs",
            description="The spec's own 'outputs:' section, auto-injected by run_spec (internal engine plumbing, not user-bindable).",
            public=False,
            compatibility_only=True,
        ),
        StepArtifact(
            name="_spec_experiment",
            artifact_type="spec_experiment_config",
            default_context_key="_spec_experiment",
            description="The spec's own 'experiment:' section, auto-injected by run_spec (internal engine plumbing, not user-bindable).",
            public=False,
            compatibility_only=True,
        ),
        StepArtifact(
            name="_resolved_output_dir",
            artifact_type="directory_path",
            default_context_key=RESOLVED_OUTPUT_DIR_KEY,
            description="The run's one resolved output directory, auto-injected by run_spec (see RESOLVED_OUTPUT_DIR_KEY).",
            public=False,
        ),
    ),
    output_artifacts=(
        StepArtifact(
            name="result_path",
            artifact_type="file_path",
            description="Path to the written per-subject result file.",
        ),
    ),
)
def rotarc_result(
    value: float,
    _spec_outputs: Any,
    _spec_experiment: Any,
    _resolved_output_dir: Path | None,
    session: M3Session,
    *,
    precision: Annotated[int, Setting(minimum=0)] = 8,
) -> dict[str, Any]:
    """Write a ROTARC breath-duration CV and the accompanying session results.

    Files are placed under the shared run output directory in
    ``subject_results/<run_identifier>``. The result filename combines the
    subject, mode, optional timepoint and selection labels.

    Args:
        value: Breath-duration coefficient of variation, as a fraction.
        _spec_outputs: Export settings supplied by run_spec.
        _spec_experiment: Study labels supplied by run_spec.
        _resolved_output_dir: Shared run output directory, including its timestamp
            subdirectory when configured.
        session: Session supplying the accompanying summary and result tables.
        precision (int): Number of decimal places written to the result file.

    Returns:
        dict[str, Any]: result_path as a string. Also writes rotarc_summary.json
            and session files selected by _spec_outputs. Existing files with
            the same names are replaced.

    Raises:
        ValueError: If the output directory, subject_id or run_identifier is
            missing, or per-interval arrays have different shapes.
        OSError: If an output directory or file cannot be written.
    """

    from m3resp.workflows.utils import subject_result_filename

    exp = _spec_experiment
    out = _spec_outputs

    if _resolved_output_dir is None:
        msg = "export.rotarc_result requires 'outputs.dir' to be set in the workflow spec."
        raise ValueError(msg)
    for field_name, field_val in [
        ("experiment.subject_id", exp.subject_id),
        ("experiment.run_identifier", exp.run_identifier),
    ]:
        if not field_val:
            msg = f"export.rotarc_result requires '{field_name}' in the workflow spec."
            raise ValueError(msg)

    output_dir = (
        Path(_resolved_output_dir) / "subject_results" / str(exp.run_identifier)
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    result_filename = subject_result_filename(
        str(exp.subject_id),
        str(exp.mode),
        exp.timepoint,
        str(exp.selection),
    )
    result_path = output_dir / result_filename
    result_path.write_text(f"{float(value):.{precision}f}", encoding="utf-8")

    rotarc_summary = {
        "subject_id": exp.subject_id,
        "mode": exp.mode,
        "timepoint": exp.timepoint,
        "selection": exp.selection,
        "run_identifier": exp.run_identifier,
        "result_path": str(result_path),
        "breath_duration_cv": float(value),
    }
    write_json(output_dir / "rotarc_summary.json", rotarc_summary)

    export_session_summary(
        session,
        output_dir,
        summary_json=out.summary_json,
        event_csvs=out.event_csvs,
        parameters_csv=out.parameters_csv,
        postprocessing=out.postprocessing,
        structured_export=out.structured_export,
    )

    return {"result_path": str(result_path)}


__all__ = ["json_file", "rotarc_result", "scalar_file", "session_summary"]
