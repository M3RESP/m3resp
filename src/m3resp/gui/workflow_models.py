"""Shapes of the workflow data that the service and the interface send.

The classes describe the steps that a workflow can use, a workflow as a graph
of steps and links, and the answers of the checks of a workflow. Each class
holds the same fields as the dictionary that the engine gives for it, so
FastAPI checks every answer of the engine against its class.
"""

from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field

_ENGINE_FIELDS = ConfigDict(
    extra="forbid", json_schema_serialization_defaults_required=True
)


class StepParameterView(BaseModel):
    """One setting of a step (a value under ``with:`` in a workflow file).

    Attributes:
        name (str): Name of the setting.
        value_type (Literal[...]): Kind of value: ``"boolean"``,
            ``"integer"``, ``"number"``, ``"string"``, ``"path"``,
            ``"choice"``, ``"mapping"`` or ``"list"``.
        required (bool): True when the workflow must give a value.
        default (Any): Value when the workflow gives none.
        unit (str | None): Unit of the value, for example ``"Hz"``.
        minimum (float | None): Lowest allowed value.
        maximum (float | None): Highest allowed value.
        choices (list[Any] | None): The allowed values of a ``"choice"``.
        description (str): What the setting does.
        path_kind (str | None): ``"file"`` or ``"directory"`` for a path.
        allow_list (bool): True when a path setting also takes a list of paths.
        advanced (bool): True for a setting that the form hides at first.
    """

    model_config = _ENGINE_FIELDS

    name: str
    value_type: Literal[
        "boolean", "integer", "number", "string", "path", "choice", "mapping", "list"
    ]
    required: bool
    default: Any
    unit: str | None
    minimum: float | None
    maximum: float | None
    choices: list[Any] | None
    description: str
    path_kind: str | None
    allow_list: bool
    advanced: bool


class StepArtifactView(BaseModel):
    """One input or output of a step.

    Attributes:
        name (str): Name of the input or output.
        artifact_type (str): Type of the data, for example
            ``"eit_pixel_signal"``. Two steps can be linked when the type of
            the output fits the type of the input (see
            :class:`ArtifactTypeRules`).
        required (bool): True when the step cannot run without this input.
        default_context_key (str | None): Name of the shared value that the
            step reads when the workflow names none.
        description (str): What the data is.
        unit (str | None): Unit of the values.
        axes (list[str] | None): Names of the axes of an array.
        shape_hint (str | None): Shape of an array, in words.
        public (bool): True when the data is part of the results of the step.
        compatibility_only (bool): True for a temporary object of an
            outside package that the results leave out.
    """

    model_config = _ENGINE_FIELDS

    name: str
    artifact_type: str
    required: bool
    default_context_key: str | None
    description: str
    unit: str | None
    axes: list[str] | None
    shape_hint: str | None
    public: bool
    compatibility_only: bool


class StepCapability(BaseModel):
    """A step that a workflow can use, as the step list of the engine gives it.

    Attributes:
        name (str): Name of the step, for example ``"eit.mdn_filter"``.
        summary (str): What the step does, in one line.
        description (str): What the step does, in more words.
        modality (str | None): ``"eit"``, ``"emg"``, ``"ventilator"``, or
            None for a step of all modalities.
        category (str | None): Group of the step, for example
            ``"preprocessing"``.
        parameters (list[StepParameterView]): The settings of the step.
        parameters_reviewed (bool): True when the list of settings is complete.
        input_artifacts (list[StepArtifactView]): The data that the step reads.
        output_artifacts (list[StepArtifactView]): The data that the step writes.
        alternatives (list[str]): Other steps that give the same kind of result.
        optional_packages (list[str]): Extra Python packages that the step needs.
        resource_profile (str | None): For example ``"long_running"``.
        version (str | None): Version of the step.
        deprecated_since (str | None): The M3Resp version that replaced the step.
        capability (Literal[...]): ``"available"``,
            ``"missing_optional_dependency"`` when a package is missing, or
            ``"deprecated"``.
    """

    model_config = _ENGINE_FIELDS

    name: str
    summary: str
    description: str
    modality: str | None
    category: str | None
    parameters: list[StepParameterView]
    parameters_reviewed: bool
    input_artifacts: list[StepArtifactView]
    output_artifacts: list[StepArtifactView]
    alternatives: list[str]
    optional_packages: list[str]
    resource_profile: str | None
    version: str | None
    deprecated_since: str | None
    capability: Literal["available", "missing_optional_dependency", "deprecated"]


class ArtifactTypeRules(BaseModel):
    """Which output types fit which input types, for the links of the canvas.

    An output fits an input when the two types are the same, when one of them
    is ``any_type``, or when ``accepted`` lists the output type under the
    input type.

    Attributes:
        any_type (str): The type of an input or output that takes any data.
        accepted (dict[str, list[str]]): For each group type of an input, the
            other types that it takes. For example, an input of type
            ``"signal"`` also takes ``"eit_pixel_signal"``.
    """

    any_type: str
    accepted: dict[str, list[str]]


class GraphNodeView(BaseModel):
    """One step of a workflow, as a node of the canvas.

    Attributes:
        id (str): Name of the step in the workflow, unique in the workflow.
        operation_id (str): The step that it runs, for example ``"eit.load"``.
        position (int): Place of the step in the run order, from 0.
        inputs (dict[str, str | None]): The ``in:`` links of the workflow
            file: input name to the name of a shared value. None gives the
            input no data.
        parameters (dict[str, Any]): The ``with:`` settings of the workflow
            file, as written there.
        outputs (dict[str, str]): The ``out:`` names of the workflow file.
        ui (dict[str, Any]): Place and look of the node on the canvas, kept
            in the workflow file.
    """

    model_config = _ENGINE_FIELDS

    id: str
    operation_id: str
    position: int = Field(ge=0)
    inputs: dict[str, str | None]
    parameters: dict[str, Any]
    outputs: dict[str, str]
    ui: dict[str, Any]


class GraphEdgeView(BaseModel):
    """A link from the output of one step to the input of a later step.

    Attributes:
        source_node (str): Id of the step that writes the data, or
            ``"spec_input:<name>"`` for a value of the ``inputs:`` part of the
            workflow file.
        source_handle (str): Name of the output, or the shared session data
            that the step writes.
        target_node (str): Id of the step that reads the data.
        target_handle (str): Name of the input, or the shared session data
            that the step reads.
        context_key (str): Name of the shared value that carries the data.
        kind (Literal["artifact", "session", "spec_input"]): ``"artifact"``
            for data from step to step, ``"session"`` for data that the steps
            share through the session, ``"spec_input"`` for a value of the
            ``inputs:`` part.
    """

    model_config = _ENGINE_FIELDS

    source_node: str
    source_handle: str
    target_node: str
    target_handle: str
    context_key: str
    kind: Literal["artifact", "session", "spec_input"]


class ExecutionSettings(BaseModel):
    """The ``execution:`` part of a workflow file.

    Attributes:
        error_policy (Literal["fail_fast"]): The run stops at the first error.
        seed (int | None): Seed of the random numbers of the run.
    """

    model_config = _ENGINE_FIELDS

    error_policy: Literal["fail_fast"]
    seed: int | None


class OutputSettings(BaseModel):
    """The ``outputs:`` part of a workflow file: where and what a run writes.

    Attributes:
        dir (str | None): Output folder, as a full path.
        mode (Literal["automatic", "explicit", "none"] | None): How the run
            chooses the files that it writes.
        timestamped (bool): Put the run in a folder named after its start time.
        summary_json (bool): Write the summary of the run as JSON.
        event_csvs (bool): Write the detected events as CSV files.
        parameters_csv (bool): Write the parameters as a CSV file.
        postprocessing (bool): Run the steps after the analysis.
        structured_export (bool): Write the results in folders per type.
        figures (bool): Draw the figures.
        checksums (bool): Write a checksum of each output file.
    """

    model_config = _ENGINE_FIELDS

    dir: str | None
    mode: Literal["automatic", "explicit", "none"] | None
    timestamped: bool
    summary_json: bool
    event_csvs: bool
    parameters_csv: bool
    postprocessing: bool
    structured_export: bool
    figures: bool
    checksums: bool


class ExperimentSettings(BaseModel):
    """The ``experiment:`` part of a workflow file, for the output file names.

    Attributes:
        subject_id (str | None): First part of the output file names.
        mode (str | None): Second part, for example ``"PS"``.
        timepoint (str | None): Third part.
        run_identifier (str | None): Name of the run.
        selection (str): Label of the part of the recording that was analysed.
    """

    model_config = _ENGINE_FIELDS

    subject_id: str | None
    mode: str | None
    timepoint: str | None
    run_identifier: str | None
    selection: str


class WorkflowGraphView(BaseModel):
    """A workflow as steps (nodes) and links (edges), with its settings.

    The nodes hold the full workflow: the service makes the workflow from the
    nodes in the order of ``position``. The edges show the links on the
    canvas; the service makes them again from the nodes.

    Attributes:
        name (str): Name of the workflow.
        schema_version (int | None): Version of the file format.
        description (str): What the workflow does.
        inputs (dict[str, Any]): The ``inputs:`` part, for example the paths
            of the recordings.
        metadata (dict[str, Any]): Free notes of the workflow file.
        execution (ExecutionSettings): The ``execution:`` part.
        outputs (OutputSettings): The ``outputs:`` part.
        experiment (ExperimentSettings): The ``experiment:`` part.
        root (str): Folder against which relative paths of the workflow are
            read: the folder of the workflow file.
        nodes (list[GraphNodeView]): The steps.
        edges (list[GraphEdgeView]): The links between the steps.
        ui (dict[str, Any]): The rest of the picture on the canvas: notes,
            arrows and boxes. A run does not use them.
    """

    model_config = _ENGINE_FIELDS

    name: str
    schema_version: int | None
    description: str
    inputs: dict[str, Any]
    metadata: dict[str, Any]
    execution: ExecutionSettings
    outputs: OutputSettings
    experiment: ExperimentSettings
    root: str
    nodes: list[GraphNodeView]
    edges: list[GraphEdgeView]
    ui: dict[str, Any]


class WorkflowTemplate(BaseModel):
    """A ready-made workflow that the user can open as a start.

    Attributes:
        id (str): Short name of the workflow, for example ``"eit"``. Open it
            with ``GET /api/workflows/templates/{id}``.
        name (str): Name of the workflow, as in the workflow file.
        description (str): What the workflow does.
        modalities (list[str]): The modalities that the steps read, in the
            order ``"eit"``, ``"emg"``, ``"ventilator"``.
        step_count (int): Number of steps.
    """

    id: str
    name: str
    description: str
    modalities: list[str]
    step_count: int = Field(ge=1)


class ImportWorkflowRequest(BaseModel):
    """Body of ``POST /api/graph/import``.

    Attributes:
        path (str): Full path of a workflow file (YAML or JSON).
    """

    model_config = ConfigDict(extra="forbid")

    path: str = Field(min_length=1)


class ValidateGraphRequest(BaseModel):
    """Body of ``POST /api/graph/validate``.

    Attributes:
        graph (WorkflowGraphView): The workflow to check.
        readiness (bool): Also check that the extra packages are installed and
            that the input files exist.
    """

    model_config = ConfigDict(extra="forbid")

    graph: WorkflowGraphView
    readiness: bool = False


class CompileGraphRequest(BaseModel):
    """Body of ``POST /api/graph/compile``.

    Attributes:
        graph (WorkflowGraphView): The workflow to prepare for a run.
    """

    model_config = ConfigDict(extra="forbid")

    graph: WorkflowGraphView


class DiagnosticView(BaseModel):
    """One problem or note that a check of a workflow found.

    Attributes:
        severity (Literal["error", "warning", "info"]): How serious it is.
        code (str): Short fixed name of the problem.
        message (str): What the problem is.
        step_id (str | None): The step of the problem.
        step_position (int | None): Place of that step in the run order.
        operation_id (str | None): The step type, for example ``"eit.load"``.
        document_path (str | None): Place of the problem in the workflow file.
        suggestion (str | None): What the user can do.
    """

    model_config = _ENGINE_FIELDS

    severity: Literal["error", "warning", "info"]
    code: str
    message: str
    step_id: str | None
    step_position: int | None
    operation_id: str | None
    document_path: str | None
    suggestion: str | None


class ValidationResult(BaseModel):
    """Answer of ``POST /api/graph/validate``.

    Attributes:
        is_valid (bool): True when the workflow has no structural error.
        structural (list[DiagnosticView]): Problems of the steps and links.
        readiness (list[DiagnosticView]): Missing packages and input files.
            Empty when the request did not ask for this check.
    """

    model_config = _ENGINE_FIELDS

    is_valid: bool
    structural: list[DiagnosticView]
    readiness: list[DiagnosticView]


class AddStepEdit(BaseModel):
    """Add a step with its default settings.

    Attributes:
        kind (Literal["add_step"]): Kind of change.
        operation_id (str): The step to add, for example ``"eit.load"``.
        after (str | None): Id of the step that it must follow in the run
            order. None: the service chooses the place.
        ui (dict[str, Any]): Place and look of the step on the canvas.
    """

    model_config = ConfigDict(extra="forbid")

    kind: Literal["add_step"]
    operation_id: str
    after: str | None = None
    ui: dict[str, Any] = Field(default_factory=dict)


class RemoveStepsEdit(BaseModel):
    """Remove steps.

    Attributes:
        kind (Literal["remove_steps"]): Kind of change.
        step_ids (list[str]): Ids of the steps.
    """

    model_config = ConfigDict(extra="forbid")

    kind: Literal["remove_steps"]
    step_ids: list[str] = Field(min_length=1)


class LinkEdit(BaseModel):
    """Give the output of one step to the input of another step.

    Attributes:
        kind (Literal["link"]): Kind of change.
        source (str): Id of the step that gives the data.
        output (str): Name of its output.
        target (str): Id of the step that reads the data.
        input (str): Name of its input. An earlier link of it is replaced.
    """

    model_config = ConfigDict(extra="forbid")

    kind: Literal["link"]
    source: str
    output: str
    target: str
    input: str


class UnlinkEdit(BaseModel):
    """Give an input no data.

    Attributes:
        kind (Literal["unlink"]): Kind of change.
        target (str): Id of the step that reads the data.
        input (str): Name of its input.
    """

    model_config = ConfigDict(extra="forbid")

    kind: Literal["unlink"]
    target: str
    input: str


class SetParametersEdit(BaseModel):
    """Change settings of a step.

    Attributes:
        kind (Literal["set_parameters"]): Kind of change.
        step_id (str): Id of the step.
        values (dict[str, Any]): New values by name of the setting.
        reset (list[str]): Settings that go back to their default value.
    """

    model_config = ConfigDict(extra="forbid")

    kind: Literal["set_parameters"]
    step_id: str
    values: dict[str, Any] = Field(default_factory=dict)
    reset: list[str] = Field(default_factory=list)


class RenameStepEdit(BaseModel):
    """Give a step another id.

    Attributes:
        kind (Literal["rename_step"]): Kind of change.
        step_id (str): Present id of the step.
        new_id (str): New id.
    """

    model_config = ConfigDict(extra="forbid")

    kind: Literal["rename_step"]
    step_id: str
    new_id: str


class SetWorkflowEdit(BaseModel):
    """Change the settings of the workflow itself. None keeps the present value.

    Attributes:
        kind (Literal["set_workflow"]): Kind of change.
        name (str | None): Name of the workflow.
        description (str | None): What the workflow does.
        inputs (dict[str, Any] | None): All workflow inputs, for example the
            paths of the recordings.
        execution (ExecutionSettings | None): The ``execution:`` part.
        outputs (OutputSettings | None): The ``outputs:`` part.
        experiment (ExperimentSettings | None): The ``experiment:`` part.
    """

    model_config = ConfigDict(extra="forbid")

    kind: Literal["set_workflow"]
    name: str | None = None
    description: str | None = None
    inputs: dict[str, Any] | None = None
    execution: ExecutionSettings | None = None
    outputs: OutputSettings | None = None
    experiment: ExperimentSettings | None = None


WorkflowEdit = Annotated[
    AddStepEdit
    | RemoveStepsEdit
    | LinkEdit
    | UnlinkEdit
    | SetParametersEdit
    | RenameStepEdit
    | SetWorkflowEdit,
    Field(discriminator="kind"),
]


class EditGraphRequest(BaseModel):
    """Body of ``POST /api/graph/edit``.

    Attributes:
        graph (WorkflowGraphView): The workflow to change. It may have no steps.
        edit (WorkflowEdit): The change.
    """

    model_config = ConfigDict(extra="forbid")

    graph: WorkflowGraphView
    edit: WorkflowEdit


class LinkChangeView(BaseModel):
    """An input, or shared session data, that comes from another step than before.

    Attributes:
        step_id (str): The step that reads the data.
        input (str): Name of the input, or of the session data.
        before (str | None): The step that gave the data; None for no data.
        after (str | None): The step that gives the data now; None for no data.
    """

    model_config = _ENGINE_FIELDS

    step_id: str
    input: str
    before: str | None
    after: str | None


class EditGraphResult(BaseModel):
    """Answer of ``POST /api/graph/edit``.

    Attributes:
        graph (WorkflowGraphView): The changed workflow, with its links.
        validation (ValidationResult): The problems of the changed workflow,
            without the check of packages and input files.
        new_step_id (str | None): Id of the step that ``add_step`` added.
        changed_links (list[LinkChangeView]): The data that the other steps
            now read from another step. Empty after ``rename_step``.
    """

    model_config = _ENGINE_FIELDS

    graph: WorkflowGraphView
    validation: ValidationResult
    new_step_id: str | None
    changed_links: list[LinkChangeView]


class CompiledStepView(BaseModel):
    """One step of a workflow that is ready to run.

    Attributes:
        id (str): Name of the step in the workflow.
        position (int): Place in the run order, from 0.
        operation_id (str): The step type, for example ``"eit.load"``.
        summary (str): What the step does, in one line.
        input_bindings (dict[str, str]): Input name to the shared value it reads.
        output_bindings (dict[str, str]): Output name to the shared value it
            writes.
        parameters (dict[str, Any]): All settings, with the default values
            filled in and the paths made full.
        input_artifacts (list[StepArtifactView]): The data that the step reads.
        output_artifacts (list[StepArtifactView]): The data that the step writes.
        optional_packages (list[str]): Extra Python packages that the step needs.
        modality (str | None): Modality of the step.
        category (str | None): Group of the step.
    """

    model_config = _ENGINE_FIELDS

    id: str
    position: int
    operation_id: str
    summary: str
    input_bindings: dict[str, str]
    output_bindings: dict[str, str]
    parameters: dict[str, Any]
    input_artifacts: list[StepArtifactView]
    output_artifacts: list[StepArtifactView]
    optional_packages: list[str]
    modality: str | None
    category: str | None


class CompiledWorkflowView(BaseModel):
    """Answer of ``POST /api/graph/compile``: the run plan of a workflow.

    Attributes:
        name (str): Name of the workflow.
        schema_version (int | None): Version of the file format.
        steps (list[CompiledStepView]): The steps in run order.
    """

    model_config = _ENGINE_FIELDS

    name: str
    schema_version: int | None
    steps: list[CompiledStepView]
