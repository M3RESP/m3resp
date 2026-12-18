"""Spec validation and compile-time diagnostics (`validate_spec`, `collect_diagnostics`)."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from m3resp.core.exceptions import UnknownStepError, WorkflowSpecError
from m3resp.data.categories import is_category
from m3resp.workflows.context import (
    RESOLVED_OUTPUT_DIR_KEY,
    SESSION_KEY,
    iter_input_references,
    resolve_value,
)
from m3resp.workflows.defaults import (
    StepDefaults,
    load_defaults_document,
    merge_step_defaults,
)
from m3resp.workflows.diagnostics import Diagnostic
from m3resp.workflows.registry import (
    ACCEPTED_ARTIFACT_TYPES,
    ANY_ARTIFACT_TYPE,
    StepArtifact,
    StepDefinition,
    StepParameter,
    get_step,
)
from m3resp.workflows.session_deps import (
    find_session_dependency_conflicts,
    sequence_scopes,
)
from m3resp.workflows.spec import StepSpec, WorkflowSpec

from ._shared import _ensure_steps_registered


def _is_number(value: Any) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool)


def _is_number_or_mapping_of_numbers(value: Any) -> bool:
    """A ``number`` parameter also accepts a ``{key: number}`` mapping - the
    recurring "single value, or a per-key override" pattern (e.g.
    ``sync.raw_modalities``'s ``offset_seconds``: one offset, or one per
    modality).
    """

    if isinstance(value, dict):
        return all(_is_number(v) for v in value.values())
    return _is_number(value)


def _is_path_or_path_list(value: Any) -> bool:
    """One path, or a nonempty list of paths."""

    if isinstance(value, list):
        return bool(value) and all(isinstance(v, str) for v in value)
    return isinstance(value, str)


_PARAM_TYPE_CHECKS: dict[str, Any] = {
    "boolean": lambda v: isinstance(v, bool),
    "integer": lambda v: isinstance(v, int) and not isinstance(v, bool),
    "number": _is_number_or_mapping_of_numbers,
    "string": lambda v: isinstance(v, str),
    "path": lambda v: isinstance(v, str),
    "mapping": lambda v: isinstance(v, dict),
    "list": lambda v: isinstance(v, list),
}


_RESERVED_ENGINE_KEYS = frozenset(
    (
        SESSION_KEY,
        "_spec_outputs",
        "_spec_experiment",
        RESOLVED_OUTPUT_DIR_KEY,
        "_run_timestamp",
    )
)


def validate_spec(spec: WorkflowSpec, *, available: set[str] | None = None) -> None:
    """Check workflow structure and raise for its first error.

    Args:
        spec: Parsed workflow to inspect.
        available: Additional context keys supplied before execution.

    Raises:
        UnknownStepError: If the first error concerns an unregistered operation.
        WorkflowSpecError: If the first error concerns inputs, outputs, parameter
            references, values or other workflow structure.

    Use `collect_diagnostics` to obtain the complete diagnostic list.
    """

    diagnostics = collect_diagnostics(spec, available=available)
    errors = [d for d in diagnostics if d.severity == "error"]
    if errors:
        first = errors[0]
        if first.code == "unknown_step":
            raise UnknownStepError(first.message)
        raise WorkflowSpecError(first.message)


def collect_diagnostics(
    spec: WorkflowSpec,
    *,
    available: set[str] | None = None,
    defaults: Mapping[str, Mapping[str, Any]] | None = None,
) -> list[Diagnostic]:
    """Collect structural errors and warnings for all resolvable workflow steps.

    Args:
        spec: Parsed workflow with ordered steps and declared inputs.
        available: Additional context keys supplied before execution.
        defaults: Changed step settings with a lower priority than the
            defaults file and the ``defaults`` section of the workflow, for
            example those of the session that runs it.

    Returns:
        list[Diagnostic]: Findings about unknown operations, input/output bindings,
            declared parameter types and limits, input references, duplicate
            output keys and session-dependency order. Empty when no issues are
            found. Checks use registered metadata and leave scientific data
            processing to execution.
    """

    _ensure_steps_registered()
    diagnostics: list[Diagnostic] = []
    step_defaults = _workflow_defaults(spec, defaults, diagnostics)
    # _spec_outputs, _spec_experiment, _resolved_output_dir, and _run_timestamp
    # are always injected by run_spec before the workflow executes, so treat
    # them as globally available. Pre-seeded keys are exempt from
    # duplicate-write detection.
    seeded: set[str] = {
        SESSION_KEY,
        "_spec_outputs",
        "_spec_experiment",
        RESOLVED_OUTPUT_DIR_KEY,
        "_run_timestamp",
        *spec.inputs,
        *(available or set()),
    }
    # Maps context key -> label of the step that produced it, for messages.
    produced: dict[str, str] = dict.fromkeys(seeded, "workflow seed")
    # Maps context key -> declared StepArtifact.artifact_type of whatever
    # produced it, for the artifact-type compatibility check below. Only
    # populated where a producer actually declares one (additive metadata),
    # so an undeclared key is simply skipped, never flagged.
    produced_artifact_type: dict[str, str] = {SESSION_KEY: "m3session"}
    # Maps context key -> declared StepArtifact.quantity of its producer, for
    # the quantity check.
    produced_quantity: dict[str, str] = {}

    for position, step_spec in enumerate(spec.steps):
        step_label = f"step #{position} '{step_spec.uses}'"

        try:
            definition = get_step(step_spec.uses)
        except UnknownStepError as exc:
            diagnostics.append(
                Diagnostic(
                    severity="error",
                    code="unknown_step",
                    message=str(exc),
                    step_id=step_spec.id,
                    step_position=position,
                    operation_id=step_spec.uses,
                )
            )
            continue  # cannot check bindings without a definition

        diagnostics.extend(
            _check_bindings(
                step_spec,
                definition,
                position,
                step_label,
                produced,
                produced_artifact_type,
                produced_quantity,
                step_defaults.get(step_spec.uses, {}),
            )
        )
        diagnostics.extend(
            _check_static_parameters(
                step_spec, definition, spec.inputs, position, step_label
            )
        )
        diagnostics.extend(
            _check_mutually_exclusive_parameters(
                step_spec, definition, position, step_label
            )
        )

        output_artifacts_by_name = {a.name: a for a in definition.output_artifacts}
        for name in definition.writes:
            context_key = step_spec.outputs.get(name, name)
            if (
                context_key in produced
                and context_key not in seeded
                and name not in definition.replaces
            ):
                diagnostics.append(
                    Diagnostic(
                        severity="error",
                        code="duplicate_output",
                        message=(
                            f"{step_label} writes to context key '{context_key}', "
                            f"which was already produced by {produced[context_key]}. "
                            "Use 'out:' to rename one of the outputs."
                        ),
                        step_id=step_spec.id,
                        step_position=position,
                        operation_id=step_spec.uses,
                    )
                )
            produced[context_key] = step_label
            artifact = output_artifacts_by_name.get(name)
            if artifact is not None:
                passthrough = {
                    "sync.cut_to_sequence": "signal",
                    "sync.recombine_signal": "reference",
                }.get(step_spec.uses)
                source = (
                    step_spec.inputs.get(passthrough, definition.reads.get(passthrough))
                    if passthrough
                    else None
                )
                if source and source in produced_artifact_type:
                    produced_artifact_type[context_key] = produced_artifact_type[source]
                    if source in produced_quantity:
                        produced_quantity[context_key] = produced_quantity[source]
                    continue
                produced_artifact_type[context_key] = artifact.artifact_type
                if artifact.quantity is not None:
                    produced_quantity[context_key] = artifact.quantity
                else:
                    produced_quantity.pop(context_key, None)

    diagnostics.extend(_check_session_dependencies(spec))
    diagnostics.extend(sequence_scopes(spec)[1])

    return diagnostics


def _check_session_dependencies(spec: WorkflowSpec) -> list[Diagnostic]:
    """Warn when a session resource is read before its first declared writer.

    The warning allows for a caller having supplied the resource on the session
    before the workflow starts.
    """

    diagnostics: list[Diagnostic] = []
    for conflict in find_session_dependency_conflicts(spec):
        reader_label = f"step #{conflict.reader_position} '{conflict.reader_uses}'"
        writer_label = f"step #{conflict.writer_position} '{conflict.writer_uses}'"
        diagnostics.append(
            Diagnostic(
                severity="warning",
                code="session_dependency_reordered",
                message=(
                    f"{reader_label} reads session resource "
                    f"'{conflict.resource}' before it is written by "
                    f"{writer_label}, which runs later in this spec. If "
                    f"{reader_label} depends on {writer_label}'s output, "
                    "move it after; if it depends on state supplied "
                    "outside this spec, this warning can be ignored."
                ),
                step_id=conflict.reader_step_id,
                step_position=conflict.reader_position,
                operation_id=conflict.reader_uses,
            )
        )
    return diagnostics


def _check_bindings(
    step_spec: StepSpec,
    definition: StepDefinition,
    position: int,
    step_label: str,
    produced: dict[str, str],
    produced_artifact_type: dict[str, str],
    produced_quantity: dict[str, str],
    changed_defaults: Mapping[str, Any],
) -> list[Diagnostic]:
    diagnostics: list[Diagnostic] = []
    input_artifacts_by_name = {a.name: a for a in definition.input_artifacts}

    for param in step_spec.inputs:
        if param not in definition.reads:
            diagnostics.append(
                Diagnostic(
                    severity="error",
                    code="unknown_input_binding",
                    message=(
                        f"{step_label} binds unknown parameter '{param}' via 'in:'."
                    ),
                    step_id=step_spec.id,
                    step_position=position,
                    operation_id=step_spec.uses,
                    suggestion=f"Known 'in:' parameters: {sorted(definition.reads)}",
                )
            )

    for name in step_spec.outputs:
        if name not in definition.writes:
            diagnostics.append(
                Diagnostic(
                    severity="error",
                    code="unknown_output_binding",
                    message=(
                        f"{step_label} renames unknown output '{name}' via 'out:'."
                    ),
                    step_id=step_spec.id,
                    step_position=position,
                    operation_id=step_spec.uses,
                    suggestion=f"Declared outputs: {list(definition.writes)}",
                )
            )

    for name in definition.writes:
        output_context_key = step_spec.outputs.get(name, name)
        if output_context_key in _RESERVED_ENGINE_KEYS:
            diagnostics.append(
                Diagnostic(
                    severity="error",
                    code="reserved_context_key_overwrite",
                    message=(
                        f"{step_label} writes output '{name}' to reserved "
                        f"context key '{output_context_key}', which the engine "
                        "seeds before any step runs. Rename this output via "
                        "'out:' to a different context key."
                    ),
                    step_id=step_spec.id,
                    step_position=position,
                    operation_id=step_spec.uses,
                )
            )

    for param in sorted(set(step_spec.inputs) & set(step_spec.params)):
        diagnostics.append(
            Diagnostic(
                severity="error",
                code="duplicate_binding",
                message=(
                    f"{step_label} binds parameter '{param}' through both "
                    "'in' and 'with'."
                ),
                step_id=step_spec.id,
                step_position=position,
                operation_id=step_spec.uses,
            )
        )

    for param, default in definition.reads.items():
        context_key = step_spec.inputs.get(param, default)
        if context_key is None and param in definition.optional_reads:
            # An optional input with no default key is passed only when
            # 'in:' binds it.
            continue
        if context_key is None:
            diagnostics.append(
                Diagnostic(
                    severity="error",
                    code="missing_binding",
                    message=(
                        f"{step_label} requires an explicit 'in: {{{param}: ...}}' "
                        "binding — this parameter has no default context key."
                    ),
                    step_id=step_spec.id,
                    step_position=position,
                    operation_id=step_spec.uses,
                )
            )
        elif context_key not in produced:
            if param in definition.optional_reads:
                # Absent is allowed: the step runs without the argument.
                continue
            diagnostics.append(
                Diagnostic(
                    severity="error",
                    code="unproduced_context_key",
                    message=(
                        f"{step_label} reads context key '{context_key}', which is "
                        "not produced by an earlier step or declared in inputs."
                    ),
                    step_id=step_spec.id,
                    step_position=position,
                    operation_id=step_spec.uses,
                )
            )
        else:
            diagnostics.extend(
                _check_artifact_type_compatibility(
                    param,
                    context_key,
                    input_artifacts_by_name,
                    produced_artifact_type,
                    step_spec,
                    position,
                    step_label,
                )
            )
            diagnostics.extend(
                _check_quantity(
                    param,
                    context_key,
                    input_artifacts_by_name,
                    produced_quantity,
                    produced,
                    step_spec,
                    position,
                    step_label,
                )
            )
    for group in definition.one_of_reads:
        present = [
            param
            for param in group
            if step_spec.inputs.get(param, definition.reads[param]) in produced
        ]
        if not present:
            diagnostics.append(
                Diagnostic(
                    severity="error",
                    code="missing_one_of_inputs",
                    message=(
                        f"{step_label} needs one of the inputs {list(group)}, "
                        "but none is produced by an earlier step or declared "
                        "in inputs."
                    ),
                    step_id=step_spec.id,
                    step_position=position,
                    operation_id=step_spec.uses,
                    suggestion=(
                        "Bind one of them with 'in:', or add the step that produces it."
                    ),
                )
            )
    for context_key in definition.requires:
        if context_key not in produced:
            diagnostics.append(
                Diagnostic(
                    severity="error",
                    code="unproduced_context_key",
                    message=(
                        f"{step_label} reads context key '{context_key}', which is "
                        "not produced by an earlier step or declared in inputs."
                    ),
                    step_id=step_spec.id,
                    step_position=position,
                    operation_id=step_spec.uses,
                )
            )

    for parameter in definition.parameters:
        if (
            parameter.required
            and parameter.name not in step_spec.params
            and parameter.name not in changed_defaults
        ):
            diagnostics.append(
                Diagnostic(
                    severity="error",
                    code="missing_required_parameter",
                    message=(
                        f"{step_label} is missing required parameter "
                        f"'{parameter.name}' in 'with:'."
                    ),
                    step_id=step_spec.id,
                    step_position=position,
                    operation_id=step_spec.uses,
                )
            )

    return diagnostics


def _workflow_defaults(
    spec: WorkflowSpec,
    base: Mapping[str, Mapping[str, Any]] | None,
    diagnostics: list[Diagnostic],
) -> StepDefaults:
    """Return the changed step settings of a workflow and report problems.

    A defaults file or section with an error is left out of the result.
    """

    from_file: Any = {}
    if spec.defaults_file is not None:
        source = f"defaults file {spec.defaults_file}"
        try:
            from_file = load_defaults_document(spec.defaults_file)
        except (OSError, WorkflowSpecError) as exc:
            diagnostics.append(
                Diagnostic(
                    severity="error",
                    code="invalid_defaults_file",
                    message=f"The {source} cannot be read: {exc}",
                    document_path="defaults_file",
                )
            )
            from_file = {}
        else:
            found = step_defaults_diagnostics(from_file, source=source)
            diagnostics.extend(found)
            if any(d.severity == "error" for d in found):
                from_file = {}
    section: Any = spec.defaults
    found = step_defaults_diagnostics(section, source="the 'defaults' section")
    diagnostics.extend(found)
    if any(d.severity == "error" for d in found):
        section = {}
    return merge_step_defaults(base, from_file, section)


def step_defaults_diagnostics(defaults: Any, *, source: str) -> list[Diagnostic]:
    """Check changed default settings against the registered steps.

    Args:
        defaults (Any): The content of a defaults file or of the
            ``defaults`` section of a workflow: step name -> setting name ->
            value.
        source (str): Where the values come from, for the messages.

    Returns:
        list[Diagnostic]: One error for a wrong shape, an unknown step or
            setting, a reference to a workflow input, two settings of a
            mutually exclusive group, and each value of the wrong type or
            outside the limits of its setting. Empty when all is correct.
    """

    _ensure_steps_registered()
    diagnostics: list[Diagnostic] = []

    def error(code: str, message: str, step: str | None = None) -> None:
        diagnostics.append(
            Diagnostic(
                severity="error",
                code=code,
                message=message,
                operation_id=step,
                document_path="defaults",
            )
        )

    if not isinstance(defaults, Mapping):
        error(
            "invalid_defaults",
            f"The {source} must map step names to their settings; got "
            f"{type(defaults).__name__}.",
        )
        return diagnostics

    for step, settings in defaults.items():
        try:
            definition = get_step(str(step))
        except UnknownStepError:
            error(
                "unknown_default_step", f"The {source} names an unknown step {step!r}."
            )
            continue
        if not isinstance(settings, Mapping):
            error(
                "invalid_defaults",
                f"The {source} must give a mapping of settings for step "
                f"{step!r}; got {type(settings).__name__}.",
                step,
            )
            continue
        parameters = {p.name: p for p in definition.parameters}
        step_label = f"The {source}, step '{step}',"
        for name, value in settings.items():
            parameter = parameters.get(name)
            if parameter is None:
                error(
                    "unknown_default_setting",
                    f"{step_label} has no setting {name!r}. Its settings are: "
                    f"{', '.join(parameters) or '(none)'}.",
                    step,
                )
                continue
            if any(True for _ in iter_input_references(value)):
                error(
                    "default_input_reference",
                    f"{step_label} setting {name!r} refers to a workflow input "
                    f"({value!r}). A default is a plain value; give the "
                    "reference in the 'with:' block of the step.",
                    step,
                )
                continue
            if value is None:
                continue
            for found in _check_parameter_value(
                parameter,
                value,
                StepSpec(uses=str(step), id=f"defaults.{step}"),
                -1,
                step_label,
            ):
                error(found.code, found.message, step)
        for group in definition.mutually_exclusive_parameters:
            given = [name for name in group if settings.get(name) is not None]
            if len(given) > 1:
                error(
                    "mutually_exclusive_parameters_conflict",
                    f"{step_label} sets more than one of the mutually "
                    f"exclusive settings {list(group)}: {given}. Set at most one.",
                    step,
                )
    return diagnostics


def _check_artifact_type_compatibility(
    param: str,
    context_key: str,
    input_artifacts_by_name: dict[str, StepArtifact],
    produced_artifact_type: dict[str, str],
    step_spec: StepSpec,
    position: int,
    step_label: str,
) -> list[Diagnostic]:
    """A step's declared input artifact type must match whatever
    produced the context key it's bound to ("compilation validates
    ... artifact compatibility"), unless either side
    declares :data:`ANY_ARTIFACT_TYPE` (a genuine passthrough, e.g.
    ``eit.slice_signal``). The check runs only when both sides declare a
    type. An input of a group type (``"signal"``, ``"breaths"``) also
    accepts the types listed for it in :data:`ACCEPTED_ARTIFACT_TYPES`.
    """

    consumer_artifact = input_artifacts_by_name.get(param)
    if consumer_artifact is None:
        return []
    consumer_type = consumer_artifact.artifact_type
    producer_type = produced_artifact_type.get(context_key)
    if producer_type is None:
        return []
    if ANY_ARTIFACT_TYPE in (consumer_type, producer_type):
        return []
    if consumer_type == producer_type:
        return []
    if producer_type in ACCEPTED_ARTIFACT_TYPES.get(consumer_type, frozenset()):
        return []
    return [
        Diagnostic(
            severity="error",
            code="artifact_type_mismatch",
            message=(
                f"{step_label} parameter '{param}' expects artifact type "
                f"'{consumer_type}', but context key '{context_key}' was "
                f"produced with artifact type '{producer_type}'."
            ),
            step_id=step_spec.id,
            step_position=position,
            operation_id=step_spec.uses,
        )
    ]


def _check_quantity(
    param: str,
    context_key: str,
    input_artifacts_by_name: dict[str, StepArtifact],
    produced_quantity: dict[str, str],
    produced: dict[str, str],
    step_spec: StepSpec,
    position: int,
    step_label: str,
) -> list[Diagnostic]:
    """Warn when a connected output holds another quantity than an input needs.

    The check runs when the input and the output that writes the context key
    both have a ``quantity``. The output quantity must be the input quantity
    or a category under it in the category tree (`is_category`).

    Returns:
        list[Diagnostic]: One ``quantity_mismatch`` warning, or nothing.
    """

    consumer_artifact = input_artifacts_by_name.get(param)
    if consumer_artifact is None or consumer_artifact.quantity is None:
        return []
    produced_as = produced_quantity.get(context_key)
    if produced_as is None or is_category(produced_as, consumer_artifact.quantity):
        return []
    return [
        Diagnostic(
            severity="warning",
            code="quantity_mismatch",
            message=(
                f"{step_label} input '{param}' needs {consumer_artifact.quantity} "
                f"data, but context key '{context_key}' from "
                f"{produced[context_key]} holds {produced_as} data."
            ),
            step_id=step_spec.id,
            step_position=position,
            operation_id=step_spec.uses,
            suggestion=(
                f"Connect an output with {consumer_artifact.quantity} data, or "
                "check that this step fits the data."
            ),
        )
    ]


def _check_mutually_exclusive_parameters(
    step_spec: StepSpec,
    definition: StepDefinition,
    position: int,
    step_label: str,
) -> list[Diagnostic]:
    """Reject a spec that sets more than one parameter from a
    declared mutually-exclusive group (e.g. ``emg.ecg_gating``'s
    ``gate_width_seconds``/``gate_width_samples``) in the same step
    invocation - a structural, compile-time version of what would otherwise
    only surface as a runtime ``ValueError`` once the step actually executes.
    "Set" means present as a key in ``with:``, regardless of its resolved
    value - an unset parameter is never passed at all.
    """

    diagnostics: list[Diagnostic] = []
    for group in definition.mutually_exclusive_parameters:
        set_names = [name for name in group if name in step_spec.params]
        if len(set_names) > 1:
            diagnostics.append(
                Diagnostic(
                    severity="error",
                    code="mutually_exclusive_parameters_conflict",
                    message=(
                        f"{step_label} sets more than one of mutually-exclusive "
                        f"parameters {list(group)} in 'with:': {set_names}. Set "
                        "at most one."
                    ),
                    step_id=step_spec.id,
                    step_position=position,
                    operation_id=step_spec.uses,
                )
            )
    return diagnostics


def _check_static_parameters(
    step_spec: StepSpec,
    definition: StepDefinition,
    spec_inputs: dict[str, Any],
    position: int,
    step_label: str,
) -> list[Diagnostic]:
    """Check resolved parameter values against their declared types and limits.

    Unknown input references are reported by _check_references. Values without
    parameter metadata and None values skip type and limit checks.
    """

    diagnostics: list[Diagnostic] = []
    parameters_by_name = {p.name: p for p in definition.parameters}

    for param_name, raw_value in step_spec.params.items():
        diagnostics.extend(
            _check_references(raw_value, spec_inputs, step_spec, position, step_label)
        )

        parameter = parameters_by_name.get(param_name)
        if parameter is None:
            continue
        try:
            value = resolve_value(raw_value, spec_inputs)
        except WorkflowSpecError:
            continue  # already reported by _check_references

        if value is None:
            continue  # None means "unset"; required-ness is checked separately
        diagnostics.extend(
            _check_parameter_value(parameter, value, step_spec, position, step_label)
        )

    return diagnostics


def _check_references(
    raw_value: Any,
    spec_inputs: dict[str, Any],
    step_spec: StepSpec,
    position: int,
    step_label: str,
) -> list[Diagnostic]:
    diagnostics: list[Diagnostic] = []
    for ref in iter_input_references(raw_value):
        if ref not in spec_inputs:
            available_inputs = ", ".join(sorted(spec_inputs)) or "(none)"
            diagnostics.append(
                Diagnostic(
                    severity="error",
                    code="unknown_input_reference",
                    message=(
                        f"{step_label} references unknown input '@{ref}'. "
                        f"Declared inputs: {available_inputs}."
                    ),
                    step_id=step_spec.id,
                    step_position=position,
                    operation_id=step_spec.uses,
                )
            )
    return diagnostics


def _check_parameter_value(
    parameter: StepParameter,
    value: Any,
    step_spec: StepSpec,
    position: int,
    step_label: str,
) -> list[Diagnostic]:
    diagnostics: list[Diagnostic] = []
    checker = _PARAM_TYPE_CHECKS.get(parameter.value_type)
    if parameter.value_type == "path" and parameter.allow_list:
        checker = _is_path_or_path_list
    if checker is not None and not checker(value):
        diagnostics.append(
            Diagnostic(
                severity="error",
                code="parameter_type_mismatch",
                message=(
                    f"{step_label} parameter '{parameter.name}' must be of type "
                    f"'{parameter.value_type}'; got {type(value).__name__} "
                    f"({value!r})."
                ),
                step_id=step_spec.id,
                step_position=position,
                operation_id=step_spec.uses,
            )
        )
        return diagnostics  # range/choice checks assume a well-typed value

    if parameter.choices is not None and value not in parameter.choices:
        diagnostics.append(
            Diagnostic(
                severity="error",
                code="parameter_choice_violation",
                message=(
                    f"{step_label} parameter '{parameter.name}' value {value!r} "
                    f"is not one of {list(parameter.choices)}."
                ),
                step_id=step_spec.id,
                step_position=position,
                operation_id=step_spec.uses,
            )
        )
    if isinstance(value, int | float) and not isinstance(value, bool):
        if parameter.minimum is not None and value < parameter.minimum:
            diagnostics.append(
                Diagnostic(
                    severity="error",
                    code="parameter_range_violation",
                    message=(
                        f"{step_label} parameter '{parameter.name}' value {value!r} "
                        f"is below its minimum {parameter.minimum!r}."
                    ),
                    step_id=step_spec.id,
                    step_position=position,
                    operation_id=step_spec.uses,
                )
            )
        if parameter.maximum is not None and value > parameter.maximum:
            diagnostics.append(
                Diagnostic(
                    severity="error",
                    code="parameter_range_violation",
                    message=(
                        f"{step_label} parameter '{parameter.name}' value {value!r} "
                        f"is above its maximum {parameter.maximum!r}."
                    ),
                    step_id=step_spec.id,
                    step_position=position,
                    operation_id=step_spec.uses,
                )
            )
    return diagnostics
