"""Calls for 2 · Design: the steps that a workflow can use, and workflow graphs.

A workflow graph is a workflow file as steps (nodes) and links (edges). The
interface opens a workflow file, or a ready-made workflow, as a graph,
changes the graph, and sends it back to be checked. The service turns the
graph into a workflow with the same functions that write and read workflow
files, so the checks give the same answer as ``m3resp validate`` on the saved
file.
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Annotated, Any

import yaml
from fastapi import APIRouter, Depends, Query, Request, status

from m3resp.core.exceptions import UnknownStepError, WorkflowEditError
from m3resp.core.path_helper import expand_path, resolve_optional_path
from m3resp.gui.access import require_token
from m3resp.gui.errors import ServiceError
from m3resp.gui.workflow_models import (
    AddStepEdit,
    ArtifactTypeRules,
    CompiledWorkflowView,
    CompileGraphRequest,
    EditGraphRequest,
    EditGraphResult,
    ImportWorkflowRequest,
    LinkChangeView,
    LinkEdit,
    OutputSettings,
    RemoveStepsEdit,
    RenameStepEdit,
    SetParametersEdit,
    SetWorkflowEdit,
    StepCapability,
    UnlinkEdit,
    ValidateGraphRequest,
    ValidationResult,
    WorkflowEdit,
    WorkflowGraphView,
    WorkflowTemplate,
)
from m3resp.workflows import graph_edit
from m3resp.workflows.graph import (
    GraphNode,
    WorkflowGraph,
    graph_to_spec,
    spec_to_graph,
)
from m3resp.workflows.registry import ACCEPTED_ARTIFACT_TYPES, ANY_ARTIFACT_TYPE
from m3resp.workflows.service import WorkflowService
from m3resp.workflows.spec import (
    SpecExecutionConfig,
    SpecExperimentConfig,
    SpecOutputsConfig,
    WorkflowSpec,
    load_spec,
    spec_to_dict,
)
from m3resp.workflows.templates import template_files

capabilities_router = APIRouter(
    tags=["capabilities"], dependencies=[Depends(require_token)]
)
graph_router = APIRouter(
    prefix="/graph", tags=["graph"], dependencies=[Depends(require_token)]
)
templates_router = APIRouter(
    prefix="/workflows/templates",
    tags=["workflows"],
    dependencies=[Depends(require_token)],
)

# Order of the modalities in the summary of a ready-made workflow.
MODALITY_ORDER = ("eit", "emg", "ventilator")

_service = WorkflowService()

# Largest workflow file that the service opens, in bytes. A workflow file is a
# few kB; the limit stops a recording, chosen by mistake, from being read.
MAX_WORKFLOW_FILE_BYTES = 5 * 1024 * 1024


@capabilities_router.get("/capabilities")
def list_capabilities(
    prefix: Annotated[str | None, Query(min_length=1)] = None,
) -> list[StepCapability]:
    """List the steps that a workflow can use, sorted by name.

    Args:
        prefix (str | None): Only the steps whose name starts with this text,
            for example ``"eit."``.

    Returns:
        list[StepCapability]: The settings, inputs, outputs and state of
        each step.
    """

    return [
        StepCapability.model_validate(step)
        for step in _service.list_capabilities(prefix=prefix)
    ]


@capabilities_router.get("/capabilities/{operation_id}")
def read_capability(operation_id: str) -> StepCapability:
    """Describe one step.

    Args:
        operation_id (str): Name of the step, for example ``"eit.load"``. An
            old name of a step gives the step with its new name.

    Returns:
        StepCapability: The settings, inputs, outputs and state of the step.

    Raises:
        ServiceError: Status 404 when no step has this name.
    """

    try:
        step = _service.describe_capability(operation_id)
    except UnknownStepError as exc:
        raise ServiceError(
            "unknown_step",
            f"M3Resp has no step named '{operation_id}'.",
            status_code=status.HTTP_404_NOT_FOUND,
            hint="Check the name of the step.",
        ) from exc
    return StepCapability.model_validate(step)


@capabilities_router.get("/artifact-types")
def read_artifact_types() -> ArtifactTypeRules:
    """Tell which output types fit which input types.

    The canvas uses these rules to refuse a link between data types that do
    not fit. The check of the workflow applies the same rules.

    Returns:
        ArtifactTypeRules: The type that takes any data, and the types that
        each group type of an input takes.
    """

    return ArtifactTypeRules(
        any_type=ANY_ARTIFACT_TYPE,
        accepted={
            group: sorted(types) for group, types in ACCEPTED_ARTIFACT_TYPES.items()
        },
    )


@graph_router.get("/new")
def new_workflow(request: Request) -> WorkflowGraphView:
    """Give a workflow without steps, as the start of a new one.

    Returns:
        WorkflowGraphView: The workflow with its default settings. ``root`` is
        the M3Resp data folder.
    """

    data_dir: Path = request.app.state.data_dir
    spec = WorkflowSpec(name="New workflow", schema_version=1, root=data_dir)
    return WorkflowGraphView.model_validate(spec_to_graph(spec).as_dict())


@graph_router.post("/import")
def import_workflow(body: ImportWorkflowRequest) -> WorkflowGraphView:
    """Open a workflow file as a graph of steps and links.

    Args:
        body (ImportWorkflowRequest): Full path of the workflow file.

    Returns:
        WorkflowGraphView: The steps, the links between them and the settings
        of the workflow. Relative paths of the workflow stay as written; they
        are read against ``root``, the folder of the file.

    Raises:
        ServiceError: Status 404 when the file does not exist, status 400
            when it cannot be read, is larger than 5 MB, or is not a YAML or
            JSON file of a workflow.
    """

    path = expand_path(body.path)
    if not path.is_file():
        raise ServiceError(
            "file_not_found",
            f"There is no file at {path}.",
            status_code=status.HTTP_404_NOT_FOUND,
            hint="Check the path of the workflow file.",
        )
    if path.stat().st_size > MAX_WORKFLOW_FILE_BYTES:
        raise ServiceError(
            "invalid_workflow",
            f"{path.name} is too large for a workflow file.",
            hint="Open a workflow file, for example one that ends in .workflow.yaml.",
        )
    try:
        spec = load_spec(path)
    except OSError as exc:
        raise ServiceError(
            "file_unreadable",
            f"M3Resp cannot read {path.name}: {exc.strerror or exc}.",
            hint="Check that you have permission to read the file.",
        ) from exc
    except (yaml.YAMLError, json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise ServiceError(
            "invalid_workflow",
            f"M3Resp cannot read {path.name}: it is not a YAML or JSON file.",
            hint="Open a workflow file, for example one that ends in .workflow.yaml.",
        ) from exc
    return WorkflowGraphView.model_validate(spec_to_graph(spec).as_dict())


@graph_router.post("/validate")
def validate_graph(body: ValidateGraphRequest) -> ValidationResult:
    """Check the steps and links of a workflow graph.

    Args:
        body (ValidateGraphRequest): The graph, and whether to also check the
            packages and input files.

    Returns:
        ValidationResult: The problems found. A problem of a step names the
        step, so the interface can select it on the canvas.
    """

    report = _service.validate_workflow(
        _workflow_spec(body.graph), readiness=body.readiness
    )
    return ValidationResult.model_validate(report)


@graph_router.post("/edit")
def edit_graph(body: EditGraphRequest) -> EditGraphResult:
    """Make one change in a workflow graph.

    Args:
        body (EditGraphRequest): The graph and the change.

    Returns:
        EditGraphResult: The changed graph, its problems, the id of a new
        step, and the data that other steps now read from another step.

    Raises:
        ServiceError: Status 409 when the change cannot be made, for example
            a link between data types that do not fit.
    """

    before = spec_to_graph(_workflow_spec(body.graph))
    try:
        after = _apply_edit(before, body.edit)
    except WorkflowEditError as exc:
        raise ServiceError(
            "edit_refused",
            str(exc),
            status_code=status.HTTP_409_CONFLICT,
            step_id=exc.step_id,
        ) from exc

    new_step_id = None
    if isinstance(body.edit, AddStepEdit):
        old_ids = {node.id for node in before.nodes}
        new_step_id = next(node.id for node in after.nodes if node.id not in old_ids)
    changed_links = (
        []
        if isinstance(body.edit, RenameStepEdit)
        else graph_edit.changed_links(before, after)
    )
    return EditGraphResult(
        graph=WorkflowGraphView.model_validate(after.as_dict()),
        validation=ValidationResult.model_validate(
            _service.validate_workflow(graph_to_spec(after))
        ),
        new_step_id=new_step_id,
        changed_links=[
            LinkChangeView.model_validate(change.as_dict()) for change in changed_links
        ],
    )


@graph_router.post("/compile")
def compile_graph(body: CompileGraphRequest) -> CompiledWorkflowView:
    """Make the run plan of a workflow graph.

    Args:
        body (CompileGraphRequest): The graph.

    Returns:
        CompiledWorkflowView: The steps in run order, with all settings,
        default values filled in and full paths.
    """

    return CompiledWorkflowView.model_validate(
        _service.compile_workflow(_workflow_spec(body.graph))
    )


@templates_router.get("")
def list_workflow_templates(request: Request) -> list[WorkflowTemplate]:
    """List the ready-made workflows that the user can open as a start.

    Returns:
        list[WorkflowTemplate]: Name, description, modalities and number of
        steps of each ready-made workflow, sorted by id.
    """

    modality_of = {
        step["name"]: step["modality"] for step in _service.list_capabilities()
    }
    templates = []
    for template_id in template_files():
        spec = _template_spec(template_id, request)
        used = {modality_of.get(step.uses) for step in spec.steps}
        templates.append(
            WorkflowTemplate(
                id=template_id,
                name=spec.name,
                description=spec.description,
                modalities=[name for name in MODALITY_ORDER if name in used],
                step_count=len(spec.steps),
            )
        )
    return templates


@templates_router.get("/{template_id}")
def open_workflow_template(template_id: str, request: Request) -> WorkflowGraphView:
    """Open a ready-made workflow as a graph of steps and links.

    Args:
        template_id (str): Short name of the workflow, for example ``"eit"``.

    Returns:
        WorkflowGraphView: The steps, the links between them and the settings
        of the workflow. ``root`` is the M3Resp data folder, so the results go
        to a folder in it.

    Raises:
        ServiceError: Status 404 when no ready-made workflow has this name.
    """

    if template_id not in template_files():
        raise ServiceError(
            "unknown_template",
            f"M3Resp has no ready-made workflow named '{template_id}'.",
            status_code=status.HTTP_404_NOT_FOUND,
            hint="Choose a workflow from the list of ready-made workflows.",
        )
    spec = _template_spec(template_id, request)
    return WorkflowGraphView.model_validate(spec_to_graph(spec).as_dict())


def _template_spec(template_id: str, request: Request) -> WorkflowSpec:
    """Read a ready-made workflow, with its relative paths in the data folder.

    Args:
        template_id (str): Short name of the workflow, for example ``"eit"``.
        request (Request): The call, to find the data folder of the service.

    Returns:
        WorkflowSpec: The workflow.
    """

    data_dir: Path = request.app.state.data_dir
    return load_spec(template_files()[template_id], root=data_dir)


def _apply_edit(graph: WorkflowGraph, edit: WorkflowEdit) -> WorkflowGraph:
    """Make one change with the matching function of the engine.

    Args:
        graph (WorkflowGraph): The workflow.
        edit (WorkflowEdit): The change.

    Returns:
        WorkflowGraph: The changed workflow.

    Raises:
        WorkflowEditError: When the change cannot be made.
    """

    match edit:
        case AddStepEdit():
            return graph_edit.add_step(
                graph, edit.operation_id, after=edit.after, ui=edit.ui
            )
        case RemoveStepsEdit():
            return graph_edit.remove_steps(graph, edit.step_ids)
        case LinkEdit():
            return graph_edit.link(
                graph, edit.source, edit.output, edit.target, edit.input
            )
        case UnlinkEdit():
            return graph_edit.unlink(graph, edit.target, edit.input)
        case SetParametersEdit():
            return graph_edit.set_parameters(
                graph, edit.step_id, edit.values, reset=edit.reset
            )
        case RenameStepEdit():
            return graph_edit.rename_step(graph, edit.step_id, edit.new_id)
        case SetWorkflowEdit():
            changes: dict[str, Any] = {
                name: value
                for name, value in (
                    ("name", edit.name),
                    ("description", edit.description),
                    ("inputs", edit.inputs),
                )
                if value is not None
            }
            if edit.execution is not None:
                changes["seed"] = edit.execution.seed
            if edit.outputs is not None:
                changes["outputs"] = _outputs_config(edit.outputs, graph.root)
            if edit.experiment is not None:
                changes["experiment"] = SpecExperimentConfig(
                    **edit.experiment.model_dump()
                )
            return graph_edit.set_workflow(graph, **changes)


def _outputs_config(view: OutputSettings, root: Path) -> SpecOutputsConfig:
    """Make the ``outputs:`` part, with the results folder read against ``root``."""

    outputs = view.model_dump()
    return SpecOutputsConfig(
        dir=resolve_optional_path(root, outputs.pop("dir")), **outputs
    )


def _workflow_spec(view: WorkflowGraphView) -> WorkflowSpec:
    """Make the workflow of a graph, as if it were saved and read again.

    The graph goes through the same functions as a saved workflow file: the
    workflow is written as the content of a file and then read back against
    the folder ``view.root``. A file must have a step, so a graph without
    steps goes through with a loader step that is then removed.

    Args:
        view (WorkflowGraphView): The graph from the interface.

    Returns:
        WorkflowSpec: The workflow.

    Raises:
        WorkflowSpecError: When the workflow is not valid as a file.
    """

    root = expand_path(view.root).resolve()
    graph = WorkflowGraph(
        name=view.name,
        schema_version=view.schema_version,
        description=view.description,
        inputs=dict(view.inputs),
        metadata=dict(view.metadata),
        execution=SpecExecutionConfig(**view.execution.model_dump()),
        outputs=_outputs_config(view.outputs, root),
        experiment=SpecExperimentConfig(**view.experiment.model_dump()),
        root=root,
        nodes=tuple(GraphNode(**node.model_dump()) for node in view.nodes),
        ui=dict(view.ui),
    )
    content = spec_to_dict(graph_to_spec(graph))
    if view.nodes:
        return load_spec(content, root=root)
    content["steps"] = [{"uses": "eit.load"}]
    return replace(load_spec(content, root=root), steps=())
