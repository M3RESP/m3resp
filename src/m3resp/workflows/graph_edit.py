"""Change the steps, links and settings of a workflow graph.

Each function takes a `WorkflowGraph` and returns a new one with its links
found again. The given graph stays as it is. A change that would also give
another step different data is refused with a `WorkflowEditError`.

A step gets its data in two ways. A link is a name: an input reads the data
that the latest earlier step wrote under this name. The steps also share data
through the session, for example the raw recordings. Both depend on the order
of the steps, so these functions also choose the place of a step in the order.
"""

from __future__ import annotations

from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

from m3resp.core.exceptions import WorkflowEditError, WorkflowSpecError
from m3resp.workflows.context import iter_input_references
from m3resp.workflows.engine.diagnostics import (
    RESERVED_ENGINE_KEYS,
    check_static_parameters,
)
from m3resp.workflows.graph import (
    SPEC_INPUT_NODE_PREFIX,
    GraphNode,
    WorkflowGraph,
    graph_to_spec,
    spec_to_graph,
)
from m3resp.workflows.registry import (
    StepArtifact,
    StepDefinition,
    artifact_types_fit,
    get_step,
)
from m3resp.workflows.session_deps import (
    iter_context_key_producers,
    resolve_step_definitions,
    resources_match,
)
from m3resp.workflows.spec import (
    SpecExperimentConfig,
    SpecOutputsConfig,
    StepSpec,
    load_spec,
    spec_to_dict,
)

#: Session data to which each step adds its own entries. A later step keeps
#: the entries of an earlier one, so the order of the writers has no effect
#: on what a reader finds. All other session data holds the latest value only.
_COLLECTED_SESSION_DATA = (
    "session.signals",
    "session.parameter_results",
    "session.interval_data",
    "session.pixel_masks",
    "session.quality",
    "session.processing_history",
)

#: Processed signals that a step gives out and also puts in the session. A
#: new filter step must not change which one the breath detection reads.
_PROCESSED_SESSION_DATA = "session.processed"

#: Session data with one entry per recording. A loader adds the entry of its
#: own recording; a synchronization or slice step changes the entries.
_SESSION_DATA_PER_RECORDING = ("session.start_times", "session.sync_methods")

#: Marks an argument of `set_workflow` that the caller left out.
_KEEP: Any = object()

_ResolvedSteps = list[tuple[int, StepSpec, StepDefinition]]

#: What one step reads: the step id, the input or session data, and, for
#: session data, the name under which the source wrote it.
_LinkEnd = tuple[str, str, str | None]


@dataclass(frozen=True)
class LinkChange:
    """An input, or session data, that a step reads from another step than before.

    Attributes:
        step_id (str): The step that reads the data.
        input (str): Name of the input, or of the session data.
        before (str | None): The step that gave the data, or None for no data.
        after (str | None): The step that gives the data now, or None for no
            data.
    """

    step_id: str
    input: str
    before: str | None
    after: str | None

    def as_dict(self) -> dict[str, Any]:
        """Return the four attributes by name.

        Returns:
            dict[str, Any]: The attributes.
        """

        return {
            "step_id": self.step_id,
            "input": self.input,
            "before": self.before,
            "after": self.after,
        }


def add_step(
    graph: WorkflowGraph,
    operation_id: str,
    *,
    after: str | None = None,
    ui: Mapping[str, Any] | None = None,
) -> WorkflowGraph:
    """Add a step with its default settings.

    The inputs of the new step link themselves by their default names. An
    output whose name is in use gets a number, for example ``baseline_2``.

    Without ``after``, the step goes behind the last step that it gets data
    from. A step that gets no data goes in front of the first step that waits
    for its data. In all other cases it goes to the end.

    Args:
        graph (WorkflowGraph): The workflow.
        operation_id (str): The step to add, for example ``"eit.eeli"``.
        after (str | None): Id of the step that the new step must follow.
        ui (Mapping[str, Any] | None): Place and look on the canvas.

    Returns:
        WorkflowGraph: The workflow with the new step. A step that changes a
        recording, for example ``eit.slice_recording``, gives its data to the
        steps behind it; `changed_links` lists them.

    Raises:
        UnknownStepError: If no step has this name.
        WorkflowEditError: If ``after`` is not a step of the workflow, or if
            another step would get different data at that place.
    """

    before = _with_links(graph)
    definition = get_step(operation_id)
    node = GraphNode(
        id=_free_step_id(before, definition),
        operation_id=definition.name,
        position=0,
        outputs=_free_output_names(before, definition),
        ui=dict(ui or {}),
    )

    if after is not None:
        edited = _insert(before, node, _node(before, after).position + 1)
        change = _unwanted_change_of_new_step(before, edited, node.id, definition)
        if change is not None:
            raise WorkflowEditError(
                f"'{node.id}' cannot run directly after '{after}', because "
                f"{_describe(change)}.",
                step_id=change.step_id,
            )
        return edited

    edited = _insert(before, node, _place_of_new_step(before, node, definition))
    if _unwanted_change_of_new_step(before, edited, node.id, definition) is not None:
        return _insert(before, node, len(before.nodes))
    return edited


def remove_steps(graph: WorkflowGraph, step_ids: Collection[str]) -> WorkflowGraph:
    """Remove steps.

    An input that used the data of a removed step keeps the name of the data.
    It then reads from the latest earlier step that writes this name. Without
    such a step, it has no data.

    Args:
        graph (WorkflowGraph): The workflow.
        step_ids (Collection[str]): Ids of the steps to remove.

    Returns:
        WorkflowGraph: The workflow without the steps.

    Raises:
        WorkflowEditError: If an id is not a step of the workflow.
    """

    before = _with_links(graph)
    removed = {_node(before, step_id).id for step_id in step_ids}
    return _rebuilt(before, [node for node in before.nodes if node.id not in removed])


def link(
    graph: WorkflowGraph, source: str, output: str, target: str, input: str
) -> WorkflowGraph:
    """Give the output of one step to the input of another step.

    The new link replaces the link that the input had. When the target runs
    before the source, the steps change places. Either the target moves to
    directly behind the source, together with the steps that need it, or the
    source moves to directly in front of the target, together with the steps
    that it needs. The order that keeps the data of all other steps is chosen.

    Session data can still come from another step than before. For example,
    when an envelope step moves behind the ECG removal, the breath detection
    reads the envelope. `changed_links` lists these changes.

    Args:
        graph (WorkflowGraph): The workflow.
        source (str): Id of the step that gives the data.
        output (str): Name of its output.
        target (str): Id of the step that reads the data.
        input (str): Name of its input.

    Returns:
        WorkflowGraph: The workflow with the link.

    Raises:
        WorkflowEditError: If a step, output or input does not exist, the
            types do not fit, the source needs the result of the target, or
            another step would get different data.
    """

    before = _with_links(graph)
    source_node, target_node = _node(before, source), _node(before, target)
    _check_fit(source_node, output, target_node, input)
    if target in _steps_needed_by(before, source) | {source}:
        raise WorkflowEditError(
            f"'{target}' cannot read from '{source}', because '{source}' needs "
            f"the result of '{target}'.",
            step_id=target,
        )

    name = source_node.outputs.get(output, output)
    default_name = get_step(target_node.operation_id).reads[input]
    inputs = {key: value for key, value in target_node.inputs.items() if key != input}
    if name != default_name:
        inputs[input] = name
    nodes = [
        replace(node, inputs=inputs) if node.id == target else node
        for node in before.nodes
    ]
    link_end = (target, input, None)
    candidates = []
    for order in _orders_for_link(before, nodes, source, target):
        edited = _rebuilt(before, order)
        actual_source = _links(edited).get(link_end)
        if actual_source != source:
            raise WorkflowEditError(
                f"'{target}' cannot read '{output}' of '{source}', because "
                f"'{actual_source}' runs between them and replaces this data. "
                f"Link from '{actual_source}'.",
                step_id=target,
            )
        changes = [
            change
            for change in _changes(before, edited, skip=link_end)
            if change.before is not None
        ]
        candidates.append((edited, changes))

    candidates.sort(key=lambda candidate: len(candidate[1]))
    refused: LinkChange | None = None
    for edited, changes in candidates:
        unwanted = _unwanted_change_of_link(edited, source, target, changes)
        if unwanted is None:
            return edited
        refused = refused or unwanted
    assert refused is not None
    raise WorkflowEditError(
        f"'{target}' must run after '{source}' for this link. Then "
        f"{_describe(refused)}.",
        step_id=refused.step_id,
    )


def unlink(graph: WorkflowGraph, target: str, input: str) -> WorkflowGraph:
    """Give an input no data.

    An optional input is then left out of the run. A required input is a
    problem that the check of the workflow reports. A name in ``node.inputs``
    that is not an input of the step is removed.

    Args:
        graph (WorkflowGraph): The workflow.
        target (str): Id of the step that reads the data.
        input (str): Name of its input.

    Returns:
        WorkflowGraph: The workflow without the link.

    Raises:
        WorkflowEditError: If the step or the input does not exist.
    """

    before = _with_links(graph)
    node = _node(before, target)
    reads = get_step(node.operation_id).reads
    inputs = dict(node.inputs)
    if input in reads or input not in inputs:
        _input_artifact(node, input)
    if reads.get(input) is None:
        inputs.pop(input, None)
    else:
        inputs[input] = None
    return _with_node(before, target, replace(node, inputs=inputs))


def set_parameters(
    graph: WorkflowGraph,
    step_id: str,
    values: Mapping[str, Any],
    *,
    reset: Collection[str] = (),
) -> WorkflowGraph:
    """Change settings of a step.

    Args:
        graph (WorkflowGraph): The workflow.
        step_id (str): Id of the step.
        values (Mapping[str, Any]): New values by name of the setting. A
            value ``"@name"`` takes the value of the workflow input ``name``.
        reset (Collection[str]): Settings that go back to their default
            value. A name that the step does not know is removed.

    Returns:
        WorkflowGraph: The workflow with the settings.

    Raises:
        WorkflowEditError: If the step or a setting does not exist, a value
            is not allowed, a setting is in both ``values`` and ``reset``, or
            two settings exclude each other.
    """

    before = _with_links(graph)
    node = _node(before, step_id)
    definition = get_step(node.operation_id)
    known = {parameter.name for parameter in definition.parameters}
    for name in (*values, *(name for name in reset if name not in node.parameters)):
        if name not in known:
            raise WorkflowEditError(
                f"'{step_id}' has no setting '{name}'.", step_id=step_id
            )
    for name in values:
        if name in reset:
            raise WorkflowEditError(
                f"The setting '{name}' of '{step_id}' has a new value and must "
                "also go back to its default. Choose one of the two.",
                step_id=step_id,
            )

    changed = StepSpec(uses=node.operation_id, id=step_id, params=dict(values))
    problems = check_static_parameters(
        changed, definition, before.inputs, node.position, f"'{step_id}'"
    )
    if problems:
        raise WorkflowEditError(problems[0].message, step_id=step_id)

    parameters = {
        name: value
        for name, value in {**node.parameters, **values}.items()
        if name not in reset
    }
    for group in definition.mutually_exclusive_parameters:
        given = [name for name in group if name in parameters]
        if len(given) > 1 and not set(given).isdisjoint(values):
            raise WorkflowEditError(
                f"'{step_id}' takes only one of the settings "
                f"{' and '.join(repr(name) for name in given)}.",
                step_id=step_id,
            )
    return _with_node(before, step_id, replace(node, parameters=parameters))


def rename_step(graph: WorkflowGraph, step_id: str, new_id: str) -> WorkflowGraph:
    """Give a step another id.

    Args:
        graph (WorkflowGraph): The workflow.
        step_id (str): Present id of the step.
        new_id (str): New id. Spaces at the start and end are removed.

    Returns:
        WorkflowGraph: The workflow with the new id.

    Raises:
        WorkflowEditError: If the step does not exist, or the new id is empty
            or in use.
    """

    before = _with_links(graph)
    node = _node(before, step_id)
    new_id = new_id.strip()
    if not new_id or new_id.startswith(SPEC_INPUT_NODE_PREFIX):
        raise WorkflowEditError(
            f"'{new_id}' cannot be the name of a step.", step_id=step_id
        )
    if new_id != step_id and any(other.id == new_id for other in before.nodes):
        raise WorkflowEditError(
            f"The workflow already has a step '{new_id}'.", step_id=step_id
        )
    return _with_node(before, step_id, replace(node, id=new_id))


def set_workflow(
    graph: WorkflowGraph,
    *,
    name: str = _KEEP,
    description: str = _KEEP,
    inputs: Mapping[str, Any] = _KEEP,
    outputs: SpecOutputsConfig = _KEEP,
    experiment: SpecExperimentConfig = _KEEP,
    seed: int | None = _KEEP,
) -> WorkflowGraph:
    """Change the settings of the workflow itself.

    An argument that is left out keeps its present value.

    Args:
        graph (WorkflowGraph): The workflow.
        name (str): Name of the workflow.
        description (str): What the workflow does.
        inputs (Mapping[str, Any]): All workflow inputs, for example the
            paths of the recordings.
        outputs (SpecOutputsConfig): Where and what a run writes.
        experiment (SpecExperimentConfig): Study details for the file names.
        seed (int | None): Seed that the run records.

    Returns:
        WorkflowGraph: The workflow with the new settings.

    Raises:
        WorkflowEditError: If the name is empty, a removed input is in use, a
            new input has the name of an output, the results folder and the
            output mode do not agree, or a value has the wrong type.
    """

    before = _with_links(graph)
    changes: dict[str, Any] = {}
    if name is not _KEEP:
        if not isinstance(name, str) or not name.strip():
            raise WorkflowEditError("Give the workflow a name.")
        changes["name"] = name.strip()
    if description is not _KEEP:
        changes["description"] = description
    if inputs is not _KEEP:
        if not isinstance(inputs, Mapping):
            raise WorkflowEditError("Give the workflow inputs as names with values.")
        _check_workflow_inputs(before, inputs)
        changes["inputs"] = dict(inputs)
    if outputs is not _KEEP:
        if outputs.dir is None and outputs.mode in ("automatic", "explicit"):
            raise WorkflowEditError("Choose a folder for the results.")
        if outputs.dir is not None and outputs.mode is None:
            raise WorkflowEditError(
                "Choose which files the run writes to the results folder."
            )
        changes["outputs"] = outputs
    if experiment is not _KEEP:
        changes["experiment"] = experiment
    if seed is not _KEEP:
        changes["execution"] = replace(before.execution, seed=seed)
    edited = replace(before, **changes)
    _check_workflow_settings(edited)
    return _with_links(edited)


def changed_links(before: WorkflowGraph, after: WorkflowGraph) -> list[LinkChange]:
    """Compare what each step reads in two versions of a workflow.

    Args:
        before (WorkflowGraph): The workflow before a change.
        after (WorkflowGraph): The workflow after the change.

    Returns:
        list[LinkChange]: The inputs and session data that come from another
        step than before, for the steps that both versions have. Session data
        to which each step adds its own entries, for example the quality
        flags, are left out.
    """

    return _changes(_with_links(before), _with_links(after))


# --------------------------------------------------------------------------- #
# Graphs and nodes                                                            #
# --------------------------------------------------------------------------- #


def _rebuilt(graph: WorkflowGraph, nodes: Sequence[GraphNode]) -> WorkflowGraph:
    """Return the graph with these nodes, in this order, and their links."""

    ordered = tuple(
        replace(node, position=position) for position, node in enumerate(nodes)
    )
    return spec_to_graph(graph_to_spec(replace(graph, nodes=ordered)))


def _with_links(graph: WorkflowGraph) -> WorkflowGraph:
    """Return the graph with its steps in run order and its links found again."""

    return _rebuilt(graph, sorted(graph.nodes, key=lambda node: node.position))


def _with_node(graph: WorkflowGraph, step_id: str, new: GraphNode) -> WorkflowGraph:
    """Return the graph with ``new`` in the place of a step."""

    return _rebuilt(graph, [new if n.id == step_id else n for n in graph.nodes])


def _insert(graph: WorkflowGraph, node: GraphNode, position: int) -> WorkflowGraph:
    """Return the graph with one more step at this position in the order."""

    nodes = list(graph.nodes)
    nodes.insert(position, node)
    return _rebuilt(graph, nodes)


def _node(graph: WorkflowGraph, step_id: str) -> GraphNode:
    """Return a step by its id; raise WorkflowEditError if there is none."""

    for node in graph.nodes:
        if node.id == step_id:
            return node
    raise WorkflowEditError(f"The workflow has no step '{step_id}'.")


def _resolved_steps(graph: WorkflowGraph) -> _ResolvedSteps:
    return resolve_step_definitions(graph_to_spec(graph))


# --------------------------------------------------------------------------- #
# Inputs and outputs                                                          #
# --------------------------------------------------------------------------- #


def _input_artifact(node: GraphNode, input: str) -> StepArtifact | None:
    """Return the description of an input that can have a link.

    Raises WorkflowEditError for a name that is not an input, or that the
    engine fills in itself, such as ``session``.
    """

    definition = get_step(node.operation_id)
    if (
        input not in definition.reads
        or definition.reads[input] in RESERVED_ENGINE_KEYS
        or input in node.parameters
    ):
        raise WorkflowEditError(
            f"'{node.id}' has no input '{input}' for a link.", step_id=node.id
        )
    return _artifact(definition.input_artifacts, input)


def _artifact(artifacts: Iterable[StepArtifact], name: str) -> StepArtifact | None:
    return next((artifact for artifact in artifacts if artifact.name == name), None)


def _check_fit(source: GraphNode, output: str, target: GraphNode, input: str) -> None:
    source_definition = get_step(source.operation_id)
    if output not in source_definition.writes:
        raise WorkflowEditError(
            f"'{source.id}' has no output '{output}'.", step_id=source.id
        )
    given = _artifact(source_definition.output_artifacts, output)
    wanted = _input_artifact(target, input)
    if given is None or wanted is None:
        return
    if not artifact_types_fit(given.artifact_type, wanted.artifact_type):
        raise WorkflowEditError(
            f"The output '{output}' of '{source.id}' does not fit the input "
            f"'{input}' of '{target.id}': it gives '{given.artifact_type}', and "
            f"the input takes '{wanted.artifact_type}'.",
            step_id=target.id,
        )


def _output_names(graph: WorkflowGraph) -> set[str]:
    """Return the names under which the steps write their outputs."""

    return {
        node.outputs.get(name, name)
        for node in graph.nodes
        for name in get_step(node.operation_id).writes
    }


def _free_output_names(
    graph: WorkflowGraph, definition: StepDefinition
) -> dict[str, str]:
    """Return a new name for each output whose own name is in use.

    An output that replaces the data of an earlier step keeps its name.
    """

    in_use = _output_names(graph) | set(graph.inputs)
    return {
        name: _numbered(name, in_use | set(definition.writes))
        for name in definition.writes
        if name in in_use and name not in definition.replaces
    }


def _free_step_id(graph: WorkflowGraph, definition: StepDefinition) -> str:
    """Return ``detect_breaths``, ``emg_detect_breaths`` or a name with a number."""

    used = {node.id for node in graph.nodes}
    modality, _, action = definition.name.partition(".")
    for step_id in (action, f"{modality}_{action}"):
        if step_id not in used:
            return step_id
    return _numbered(f"{modality}_{action}", used)


def _numbered(name: str, used: Collection[str]) -> str:
    number = 2
    while f"{name}_{number}" in used:
        number += 1
    return f"{name}_{number}"


def _check_workflow_settings(graph: WorkflowGraph) -> None:
    """Refuse settings of the workflow that its file could not hold."""

    content = spec_to_dict(graph_to_spec(graph))
    content["steps"] = [{"uses": "eit.load"}]  # only the other settings count here
    try:
        load_spec(content, root=graph.root)
    except WorkflowSpecError as error:
        raise WorkflowEditError(str(error)) from error


def _check_workflow_inputs(graph: WorkflowGraph, inputs: Mapping[str, Any]) -> None:
    """Refuse to remove an input in use, or to add one under the name of an output."""

    for node in graph.nodes:
        names = set(iter_input_references(node.parameters))
        names |= {
            edge.context_key
            for edge in graph.edges
            if edge.target_node == node.id and edge.kind == "spec_input"
        }
        for name in sorted(names & set(graph.inputs)):
            if name not in inputs:
                raise WorkflowEditError(
                    f"'{node.id}' uses the workflow input '{name}'.", step_id=node.id
                )
    occupied = _output_names(graph) | RESERVED_ENGINE_KEYS
    for name in inputs:
        if name not in graph.inputs and name in occupied:
            raise WorkflowEditError(
                f"'{name}' is already the name of data in this workflow. "
                "Choose another name for the input."
            )


# --------------------------------------------------------------------------- #
# Order of the steps                                                          #
# --------------------------------------------------------------------------- #


def _sources(steps: _ResolvedSteps) -> list[set[int]]:
    """For each step, the positions of the steps that it gets data from.

    Session data counts from every earlier step that writes it, because some
    session data collects the entries of several steps.
    """

    sources: list[set[int]] = []
    for position, step, definition, produced_at in iter_context_key_producers(steps):
        names = {step.inputs.get(key, name) for key, name in definition.reads.items()}
        names.update(definition.requires)
        found = {produced_at[name][0] for name in names if name in produced_at}
        found.update(
            writer_position
            for writer_position, _writer, writer_definition in steps[:position]
            if _shares_session_data(writer_definition, definition)
        )
        sources.append(found)
    return sources


def _shares_session_data(writer: StepDefinition, reader: StepDefinition) -> bool:
    return any(
        resources_match(written, read)
        for written in writer.session_writes
        for read in reader.session_reads
    )


def _steps_needed_by(graph: WorkflowGraph, step_id: str) -> set[str]:
    """Return the ids of the steps that a step gets data from, directly or not."""

    sources = _sources(_resolved_steps(graph))
    needed: set[int] = set()
    waiting = [_node(graph, step_id).position]
    while waiting:
        new = sources[waiting.pop()] - needed
        needed |= new
        waiting.extend(new)
    return {graph.nodes[position].id for position in needed}


def _orders_for_link(
    graph: WorkflowGraph, nodes: Sequence[GraphNode], source: str, target: str
) -> list[list[GraphNode]]:
    """Return the orders of the nodes in which ``source`` runs before ``target``.

    The present order when it already does. Otherwise two orders: the target
    and the steps that need it behind the source, and the source and the
    steps that it needs in front of the target.
    """

    first, last = _node(graph, target).position, _node(graph, source).position
    if last < first:
        return [list(nodes)]

    needs_target = {first}
    sources = _sources(_resolved_steps(graph))
    for position in range(first + 1, last):
        if sources[position] & needs_target:
            needs_target.add(position)
    needed = _steps_needed_by(graph, source) | {source}
    between = range(first, last + 1)
    return [
        [
            *nodes[:first],
            *(nodes[p] for p in between if (p in moved) is moved_first),
            *(nodes[p] for p in between if (p in moved) is not moved_first),
            *nodes[last + 1 :],
        ]
        for moved, moved_first in (
            (needs_target, False),
            ({p for p in between if graph.nodes[p].id in needed}, True),
        )
    ]


def _place_of_new_step(
    graph: WorkflowGraph, node: GraphNode, definition: StepDefinition
) -> int:
    """Return the position in the order for a new step (see `add_step`)."""

    steps = _resolved_steps(graph)
    writer_of = {
        step.outputs.get(name, name): position
        for position, step, step_definition in steps
        for name in step_definition.writes
    }
    wanted = {*definition.reads.values(), *definition.requires}
    sources = {writer_of[name] for name in wanted if name in writer_of}
    sources.update(
        position
        for position, _step, step_definition in steps
        if _shares_session_data(step_definition, definition)
    )
    if sources:
        return max(sources) + 1

    written = {node.outputs.get(name, name) for name in definition.writes}
    for position, step, step_definition, produced_at in iter_context_key_producers(
        steps
    ):
        names = {
            step.inputs.get(key, name) for key, name in step_definition.reads.items()
        }
        if (names & written) - set(produced_at) or _shares_session_data(
            definition, step_definition
        ):
            return position
    return len(steps)


# --------------------------------------------------------------------------- #
# Compare what the steps read                                                 #
# --------------------------------------------------------------------------- #


def _links(graph: WorkflowGraph) -> dict[_LinkEnd, str]:
    """Return the source step of each input and of all session data that is read."""

    links: dict[_LinkEnd, str] = {
        (edge.target_node, edge.target_handle, None): edge.source_node
        for edge in graph.edges
        if edge.kind != "session"
    }
    steps = _resolved_steps(graph)
    for position, step, definition in steps:
        for read in definition.session_reads:
            for _position, writer, writer_definition in steps[:position]:
                for written in writer_definition.session_writes:
                    if resources_match(written, read) and not _adds_entries(
                        writer_definition, written
                    ):
                        links[(step.id, read, written)] = writer.id
    return links


def _adds_entries(writer: StepDefinition, resource: str) -> bool:
    """Whether a step adds its own entries to this session data and keeps the rest."""

    is_loader = not writer.session_reads
    return resource.startswith(_COLLECTED_SESSION_DATA) or (
        is_loader and resource in _SESSION_DATA_PER_RECORDING
    )


def _changes(
    before: WorkflowGraph, after: WorkflowGraph, *, skip: _LinkEnd | None = None
) -> list[LinkChange]:
    """List the links that differ, for the steps that both graphs have."""

    old, new = _links(before), _links(after)
    in_both = {node.id for node in before.nodes} & {node.id for node in after.nodes}
    return [
        LinkChange(end[0], end[2] or end[1], old.get(end), new.get(end))
        for end in dict.fromkeys((*old, *new))
        if end[0] in in_both and end != skip and old.get(end) != new.get(end)
    ]


def _unwanted_change_of_new_step(
    before: WorkflowGraph,
    after: WorkflowGraph,
    new_id: str,
    definition: StepDefinition,
) -> LinkChange | None:
    """Return the first link that the new step must not take over, if any.

    A step may take over data that it reads itself and passes on changed, for
    example a cut recording. Processed signals are different: the user links
    them from filter to filter.
    """

    needed = _steps_needed_by(after, new_id)
    for change in _changes(before, after):
        if change.before is None:
            continue
        passes_on = change.before in needed or bool(definition.replaces)
        if change.input.startswith(_PROCESSED_SESSION_DATA):
            return change
        if not passes_on:
            return change
    return None


def _unwanted_change_of_link(
    after: WorkflowGraph, source: str, target: str, changes: Sequence[LinkChange]
) -> LinkChange | None:
    """Return the first link that a new link must not change, if any.

    Session data may come from another step in two cases: that step works on
    the data of the earlier one, or the reader now depends on that step
    through the new link.
    """

    behind_the_link = _steps_needed_by(after, source) | {source}
    for change in changes:
        if change.after is None or not change.input.startswith("session."):
            return change
        works_on_it = change.before in _steps_needed_by(after, change.after)
        through_the_link = (
            change.after in behind_the_link
            and target in _steps_needed_by(after, change.step_id)
        )
        if not (works_on_it or through_the_link):
            return change
    return None


def _describe(change: LinkChange) -> str:
    if change.after is None:
        return f"'{change.step_id}' would lose the data of '{change.before}'"
    return (
        f"'{change.step_id}' would read from '{change.after}' and no longer "
        f"from '{change.before}'"
    )
