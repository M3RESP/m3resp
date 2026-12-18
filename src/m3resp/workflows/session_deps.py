"""Track dependencies through workflow values and shared session resources.

Declared inputs use the most recent preceding output with the same context
key. Declared session reads use the most recent preceding matching resource
writer. These relationships identify possible ordering conflicts and steps
that depend on a changed result.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

from m3resp.core.exceptions import UnknownStepError
from m3resp.workflows.diagnostics import Diagnostic
from m3resp.workflows.registry import (
    SEQUENCE_SET_ARTIFACT_TYPE,
    StepDefinition,
    get_step,
)
from m3resp.workflows.spec import StepSpec, WorkflowSpec

#: One resolved context-key producer: the position, ``StepSpec``, and
#: natural output ``name`` (from ``StepDefinition.writes``) of the step
#: that most recently wrote it.
ContextKeyProducer = tuple[int, StepSpec, str]


def resources_match(write: str, read: str) -> bool:
    """Whether a step's declared ``session_writes`` entry ``write`` covers
    another step's declared ``session_reads`` entry ``read``.

    A resource name is an ancestor of any more specific dotted name sharing
    its prefix, so either side may declare whichever granularity it
    actually audited: a coarse writer (``"session.raw"``) covers a specific
    reader (``"session.raw.eit"``), and a specific writer
    (``"session.raw.eit"``) covers a coarse reader (``"session.raw"``).
    """

    return write == read or write.startswith(read + ".") or read.startswith(write + ".")


def resolve_step_definitions(
    spec: WorkflowSpec,
) -> list[tuple[int, StepSpec, StepDefinition]]:
    """Return (position, spec step, registered definition) in workflow order.

    Unregistered operations are skipped; structural diagnostics report them.
    """

    resolved: list[tuple[int, StepSpec, StepDefinition]] = []
    for position, step_spec in enumerate(spec.steps):
        try:
            definition = get_step(step_spec.uses)
        except UnknownStepError:
            continue
        resolved.append((position, step_spec, definition))
    return resolved


def iter_context_key_producers(
    steps: list[tuple[int, StepSpec, StepDefinition]],
) -> Iterator[tuple[int, StepSpec, StepDefinition, dict[str, ContextKeyProducer]]]:
    """Yield each resolved step alongside the context-key producer map as it
    stands immediately *before* that step runs - i.e. incorporating every
    earlier step's ``writes``, not this one's.

    This is the "most recent preceding writer" rule ``engine/diagnostics.py``
    already applies for context keys, factored out as a reusable primitive so
    other producer-tracking consumers (this module's own
    :func:`_build_dependency_edges`, and ``m3resp.workflows.graph``) can't
    silently drift from it.
    """

    produced_at: dict[str, ContextKeyProducer] = {}
    for position, step_spec, definition in steps:
        yield position, step_spec, definition, produced_at
        for name in definition.writes:
            context_key = step_spec.outputs.get(name, name)
            produced_at[context_key] = (position, step_spec, name)


def most_recent_matching_session_writer(
    steps: list[tuple[int, StepSpec, StepDefinition]],
    position: int,
    read_resource: str,
    scopes: dict[int, tuple[str, ...]] | None = None,
) -> tuple[int, StepSpec, str] | None:
    """The latest step before ``position`` whose declared ``session_writes``
    matches ``read_resource`` (see :func:`resources_match`), as
    ``(position, step_spec, matched_write_resource)``, or ``None``.
    """

    best: tuple[int, StepSpec, str] | None = None
    for writer_position, writer_step_spec, writer_definition in steps:
        if writer_position >= position:
            break
        if scopes:
            target = scopes[position]
            writer_scope = scopes[writer_position]
            if target[: len(writer_scope)] != writer_scope:
                continue
        for write_resource in writer_definition.session_writes:
            if resources_match(write_resource, read_resource):
                best = (writer_position, writer_step_spec, write_resource)
    return best


@dataclass(frozen=True)
class SessionDependencyConflict:
    """One step whose declared ``session_reads`` resource is not satisfied
    by anything earlier in the spec, but *is* satisfied by a later step -
    meaning the spec's step order silently reordered a session mutation the
    reader actually depends on.
    """

    resource: str
    reader_position: int
    reader_step_id: str
    reader_uses: str
    writer_position: int
    writer_step_id: str
    writer_uses: str


def find_session_dependency_conflicts(
    spec: WorkflowSpec,
) -> list[SessionDependencyConflict]:
    """Find reads satisfied by a later session writer but no earlier writer.

    Args:
        spec: Ordered workflow with declared session reads and writes.

    Returns:
        list[SessionDependencyConflict]: Reader and first later matching writer
            for each potentially reordered dependency. Resources with no writer
            anywhere in the workflow are skipped because they may be supplied
            on the session by the caller.
    """

    steps = resolve_step_definitions(spec)
    conflicts: list[SessionDependencyConflict] = []

    for position, step_spec, definition in steps:
        for read_resource in definition.session_reads:
            if _has_matching_writer_before(steps, position, read_resource):
                continue

            writer = _first_matching_writer_after(steps, position, read_resource)
            if writer is None:
                continue
            writer_position, writer_step_spec, _resource = writer
            conflicts.append(
                SessionDependencyConflict(
                    resource=read_resource,
                    reader_position=position,
                    reader_step_id=step_spec.id,
                    reader_uses=step_spec.uses,
                    writer_position=writer_position,
                    writer_step_id=writer_step_spec.id,
                    writer_uses=writer_step_spec.uses,
                )
            )

    return conflicts


def _has_matching_writer_before(
    steps: list[tuple[int, StepSpec, StepDefinition]],
    position: int,
    read_resource: str,
) -> bool:
    for writer_position, _writer_step_spec, writer_definition in steps:
        if writer_position >= position:
            break
        for write_resource in writer_definition.session_writes:
            if resources_match(write_resource, read_resource):
                return True
    return False


def _first_matching_writer_after(
    steps: list[tuple[int, StepSpec, StepDefinition]],
    position: int,
    read_resource: str,
) -> tuple[int, StepSpec, str] | None:
    for writer_position, writer_step_spec, writer_definition in steps:
        if writer_position <= position:
            continue
        for write_resource in writer_definition.session_writes:
            if resources_match(write_resource, read_resource):
                return writer_position, writer_step_spec, write_resource
    return None


def downstream_step_positions(spec: WorkflowSpec, start_position: int) -> set[int]:
    """Find all steps that depend on a given step's outputs or session changes.

    Args:
        spec: Ordered workflow with registered input/output and session metadata.
        start_position: Zero-based position of the step being changed or rerun.

    Returns:
        set[int]: Zero-based positions of direct and indirect consumers. Reads
            use the most recent preceding output or matching session writer.
            Unregistered operations are skipped.
    """

    steps = resolve_step_definitions(spec)
    scopes, _ = sequence_scopes(spec)
    edges = _build_dependency_edges(steps, scopes)

    downstream: set[int] = set()
    frontier = {start_position}
    while frontier:
        next_frontier: set[int] = set()
        for position in frontier:
            for consumer in edges.get(position, ()):
                if consumer not in downstream:
                    downstream.add(consumer)
                    next_frontier.add(consumer)
        frontier = next_frontier
    return downstream


def _build_dependency_edges(
    steps: list[tuple[int, StepSpec, StepDefinition]],
    scopes: dict[int, tuple[str, ...]],
) -> dict[int, set[int]]:
    """Producer position -> set of consumer positions, from both explicit
    context-key bindings and declared session resources.
    """

    edges: dict[int, set[int]] = {}

    def add_edge(producer: int, consumer: int) -> None:
        edges.setdefault(producer, set()).add(consumer)

    # Explicit context keys: each read binds to the most recent preceding
    # writer of the same context key (mirrors engine/diagnostics.py).
    for position, step_spec, definition, produced_at in iter_context_key_producers(
        steps
    ):
        for param, default in definition.reads.items():
            context_key = step_spec.inputs.get(param, default)
            if context_key is not None and context_key in produced_at:
                add_edge(produced_at[context_key][0], position)
        for context_key in definition.requires:
            if context_key in produced_at:
                add_edge(produced_at[context_key][0], position)

    # Session resources: each read binds to the most recent preceding
    # writer whose resource matches (see resources_match()).
    for position, _step_spec, definition in steps:
        for read_resource in definition.session_reads:
            writer = most_recent_matching_session_writer(
                steps, position, read_resource, scopes
            )
            if writer is not None:
                add_edge(writer[0], position)

    return edges


# Each key identifies the output supplying a sequence set, from parent to child.
Scope = tuple[str, ...]


def sequence_scopes(
    spec: WorkflowSpec, *, extra_sets: tuple[str, ...] = ()
) -> tuple[dict[int, Scope], list[Diagnostic]]:
    """Follow signal and session dependencies to determine where each step runs.

    A sequence set creates a branch only when used for selection. A collector
    consumes that branch and returns one value to the parent. A clock copied
    into a cut belongs to that cut, so independent cuts use the original clock.
    """
    steps = resolve_step_definitions(spec)
    selections = set(extra_sets)
    scopes: dict[int, Scope] = {}
    diagnostics: list[Diagnostic] = []
    active = False
    for pos, step, definition, producers in iter_context_key_producers(steps):
        bindings = {k: step.inputs.get(k, v) for k, v in definition.reads.items()}
        keys = [key for key in (*bindings.values(), *definition.requires) if key]
        inputs = {key: scopes[producers[key][0]] for key in keys if key in producers}
        selection = bindings.get("sequence")
        branches = {value for value in inputs.values() if value}
        scope = max(branches, key=len, default=())

        def report(
            code: str,
            message: str,
            *,
            warning: bool = False,
            step: StepSpec = step,
            pos: int = pos,
        ) -> None:
            diagnostics.append(
                Diagnostic(
                    severity="warning" if warning else "error",
                    code=code,
                    message=f"Step '{step.id}' ({step.uses}) {message}",
                    step_id=step.id,
                    step_position=pos,
                    operation_id=step.uses,
                )
            )

        if any(scope[: len(other)] != other for other in branches):
            report(
                "sequence_mismatch",
                f"combines unrelated selections {inputs}. Recombine them first.",
            )
        if definition.category == "export":
            if scope:
                report(
                    "sequence_export",
                    f"reads per-sequence values {inputs}. Collect the values or export the session.",
                )
            scope = ()
        elif definition.collects:
            if definition.name == "sync.recombine_signal":
                if bindings.get("signals") == bindings.get("reference"):
                    report(
                        "missing_sections",
                        "requires distinct reference and section inputs.",
                    )
                for param in ("reference", "fill"):
                    if scope and inputs.get(bindings.get(param) or "") == scope:
                        report(
                            "sequence_mismatch", f"needs a parent signal for '{param}'."
                        )
            scope = scope[:-1]
            active = False
        elif selection in selections and selection is not None:
            if selection not in scope:
                scope = (*scope, selection)
            active = True
        else:
            if selections and not scope:
                for resource in definition.session_reads:
                    if resource in ("session.clock", "session.parts"):
                        continue
                    writer_scopes = {
                        scopes[p]
                        for p, _, d in steps
                        if p < pos
                        and any(resources_match(w, resource) for w in d.session_writes)
                    }
                    if inputs and () in writer_scopes:
                        continue
                    if len(writer_scopes) > 1:
                        report(
                            "ambiguous_session_read",
                            f"can read {resource} in several selections. Connect the intended result.",
                        )
                    elif writer_scopes:
                        branches.update(writer_scopes)
                scope = max(branches, key=len, default=())
                if any(scope[: len(s)] != s for s in branches):
                    report(
                        "sequence_mismatch",
                        "reads session data from unrelated selections.",
                    )
            if active and not scope and definition.name != "sync.read_sequences":
                report(
                    "whole_recording_step",
                    "runs once on the whole recording. Connect a cut output to run it per section.",
                    warning=True,
                )
        scopes[pos] = scope
        for artifact in definition.output_artifacts:
            if artifact.artifact_type == SEQUENCE_SET_ARTIFACT_TYPE:
                selections.add(step.outputs.get(artifact.name, artifact.name))
    return scopes, diagnostics
