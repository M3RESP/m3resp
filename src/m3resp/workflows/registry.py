"""Step registry for declarative M3Resp workflows."""

from __future__ import annotations

import functools
import importlib.util
import json
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, fields
from inspect import Parameter, signature
from typing import Any, Literal

from m3resp.core.exceptions import StepMetadataError, UnknownStepError
from m3resp.data.categories import normalize_category
from m3resp.workflows.lifecycle import optional_package_version
from m3resp.workflows.step_settings import settings_from_function

# A step callable receives bound keyword arguments and returns a mapping of
# {output_name: value}. ``None`` is treated as "no outputs".
StepCallable = Callable[..., Mapping[str, Any] | None]

#: Output key a step registered with ``record=True`` uses for its own
#: provenance details (settings used, source function, ...). The step's
#: wrapper takes this key out of the outputs and adds the details to the
#: step's provenance record. Steps write the key as the text
#: ``"_provenance"``; the registry and the workflow engine use this name
#: to look for it.
PROVENANCE_KEY = "_provenance"

#: Allowed ``StepParameter.value_type`` values.
ParameterType = Literal[
    "boolean", "integer", "number", "string", "path", "choice", "mapping", "list"
]

_PARAMETER_TYPES: frozenset[str] = frozenset(
    ("boolean", "integer", "number", "string", "path", "choice", "mapping", "list")
)

#: A step name is ``<prefix>.<operation>``, both lowercase snake_case.
_NAME_PATTERN = re.compile(r"^[a-z][a-z0-9_]*\.[a-z][a-z0-9_]*$")

#: Context/output names reserved by the engine; a step must not write to them.
_RESERVED_OUTPUT_NAMES = frozenset(("session",))

#: ``StepArtifact.artifact_type`` for a step that accepts and returns any
#: signal type (e.g. ``eit.slice_signal``). The compiler skips the artifact
#: type check for a value on whichever side declares it.
ANY_ARTIFACT_TYPE = "any"

#: Artifact types of a ``Signal`` with a known content: pixel impedance
#: (frames, rows, columns) and an impedance waveform (one value per frame).
#: A step input of type ``"signal"`` accepts each of them; an input of one of
#: these types accepts only that type.
SIGNAL_ARTIFACT_TYPES = frozenset(("eit_pixel_signal", "eit_impedance_waveform"))

#: Artifact type of a step input that takes breaths of any modality. It
#: accepts each type in :data:`BREATH_ARTIFACT_TYPES`: a list of
#: ``BreathEvent``s, or an ``IntervalData`` of breaths.
BREATHS_ARTIFACT_TYPE = "breaths"
BREATH_ARTIFACT_TYPES = frozenset(("breath_event_list", "interval_data"))

#: Artifact type of a ``PixelBreaths``: the global breaths with the start,
#: end of inspiration and end time of the breath of each pixel. An input of
#: this type accepts only a ``PixelBreaths``.
PIXEL_BREATHS_ARTIFACT_TYPE = "pixel_breaths"

#: Artifact type of one sequence (``sync.read_sequence``), a
#: ``RecordingSequence``.
SEQUENCE_ARTIFACT_TYPE = "sequence_bundle"

#: Artifact type of several sequences (``sync.read_sequences``): a
#: dictionary of ``RecordingSequence`` objects by name. A ``sequence`` input
#: accepts it. Steps that use its results run for each selected window.
SEQUENCE_SET_ARTIFACT_TYPE = "sequence_set"

#: The artifact types each group input type accepts, besides its own type.
ACCEPTED_ARTIFACT_TYPES: Mapping[str, frozenset[str]] = {
    "signal": SIGNAL_ARTIFACT_TYPES,
    BREATHS_ARTIFACT_TYPE: BREATH_ARTIFACT_TYPES,
    SEQUENCE_ARTIFACT_TYPE: frozenset((SEQUENCE_SET_ARTIFACT_TYPE,)),
}


@dataclass(frozen=True)
class StepParameter:
    """Describes one static (``with:``) parameter for GUI/discovery use."""

    name: str
    value_type: ParameterType
    required: bool = False
    default: Any = None
    unit: str | None = None
    minimum: float | None = None
    maximum: float | None = None
    choices: tuple[Any, ...] | None = None
    description: str = ""
    #: When ``value_type == "path"``: ``"file"``, ``"directory"``, or ``None``.
    path_kind: str | None = None
    #: When ``value_type == "path"``: True if the parameter also takes a list
    #: of paths (several files read as one recording).
    allow_list: bool = False
    #: Hint that a GUI may hide this behind an "advanced" toggle by default.
    advanced: bool = False

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "value_type": self.value_type,
            "required": self.required,
            "default": self.default,
            "unit": self.unit,
            "minimum": self.minimum,
            "maximum": self.maximum,
            "choices": list(self.choices) if self.choices is not None else None,
            "description": self.description,
            "path_kind": self.path_kind,
            "allow_list": self.allow_list,
            "advanced": self.advanced,
        }


@dataclass(frozen=True)
class StepArtifact:
    """Describes one input or output artifact for GUI/discovery use."""

    name: str
    artifact_type: str
    required: bool = True
    default_context_key: str | None = None
    description: str = ""
    unit: str | None = None
    axes: tuple[str, ...] | None = None
    shape_hint: str | None = None
    #: Whether this artifact is part of the native/public result contract.
    public: bool = True
    #: True for a temporary upstream/adapter object that a GUI leaves out of
    #: its results by default.
    compatibility_only: bool = False
    #: The physical quantity, a category of `m3resp.data.categories`, for
    #: example ``"impedance"`` or ``"pressure"``. On an input it is the
    #: quantity the step needs: a connected value of another quantity gives a
    #: warning. On an output it is the quantity the step makes. None for any
    #: quantity.
    quantity: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "artifact_type": self.artifact_type,
            "required": self.required,
            "default_context_key": self.default_context_key,
            "description": self.description,
            "unit": self.unit,
            "axes": list(self.axes) if self.axes is not None else None,
            "shape_hint": self.shape_hint,
            "public": self.public,
            "compatibility_only": self.compatibility_only,
            "quantity": self.quantity,
        }


@dataclass(frozen=True, kw_only=True)
class StepInfo:
    """The fields that describe a registered step.

    :class:`StepDefinition` and :class:`StepDescription` both build on this
    class. A field added here reaches the registry, ``describe_step`` and
    its JSON output; add the matching keyword to :func:`register_step`.
    """

    name: str
    summary: str = ""
    #: Longer, GUI-facing description. ``describe_step`` uses ``summary``
    #: when this is empty.
    description: str = ""
    #: Owning modality, e.g. ``"eit"``, ``"emg"``, or ``None`` for a
    #: cross-modality/generic step.
    modality: str | None = None
    #: Free-form grouping for GUI menus, e.g. ``"preprocessing"``, ``"quality"``.
    category: str | None = None
    #: Static (``with:``) parameter descriptions.
    parameters: tuple[StepParameter, ...] = ()
    #: Descriptions of the ``reads``/``requires`` context keys.
    input_artifacts: tuple[StepArtifact, ...] = ()
    #: Descriptions of the ``writes`` context keys.
    output_artifacts: tuple[StepArtifact, ...] = ()
    #: Other step names that produce a compatible result (explicit
    #: alternatives selected in YAML, never auto-selected by the engine).
    alternatives: tuple[str, ...] = ()
    #: Optional third-party packages this step needs at execution time.
    #: Declared for capability discovery; never imported for that purpose.
    optional_packages: tuple[str, ...] = ()
    #: Descriptive-only resource hint, e.g. ``"long_running"``, ``"memory_heavy"``.
    resource_profile: str | None = None
    version: str | None = None
    deprecated_since: str | None = None


@dataclass(frozen=True, kw_only=True)
class StepDefinition(StepInfo):
    """A registered step: the :class:`StepInfo` fields, the function, and
    the context keys it reads and writes.
    """

    func: StepCallable

    @property
    def collects(self) -> bool:
        """A collect step receives all members of its selected input together."""
        return self.category == "collect"

    #: parameter name -> default context key, or None if the binding is required
    #: and must be supplied via ``in:`` in the spec.
    reads: Mapping[str, str | None] = field(default_factory=dict)
    #: natural output names the step returns (default context keys it writes).
    writes: tuple[str, ...] = ()
    #: names from ``writes`` whose value replaces the value an earlier step
    #: wrote under the same context key. For a step that changes data an
    #: earlier step gave out, e.g. ``eit.slice_recording`` gives the cut
    #: recording under the names ``eit.load`` used, so the steps after it
    #: read the cut part. Every other context key is written once.
    replaces: tuple[str, ...] = ()
    #: parameter names in ``reads`` whose context key may be absent. The step
    #: is then called without the argument and uses its own default. For an
    #: input that improves a result when present, e.g. the EMG baseline that
    #: ``emg.detect_breaths`` sets its threshold against.
    optional_reads: tuple[str, ...] = ()
    #: Groups of names from ``optional_reads`` of which at least one must be
    #: present, checked when a workflow is compiled. For a step that takes
    #: its input from one of two places, e.g. ``eit.eeli`` reads the given
    #: ``breaths`` or finds them with the ``breath_detector``.
    one_of_reads: tuple[tuple[str, ...], ...] = ()
    #: context keys that must already exist before the step runs, but are not
    #: passed as arguments (e.g. an in-place mutated sequence).
    requires: tuple[str, ...] = ()
    #: Groups of parameter names that must not be set together in the same
    #: step invocation (e.g. ``emg.ecg_gating``'s ``gate_width_seconds``/
    #: ``gate_width_samples``), checked when a workflow is compiled. Every
    #: name in every group must be a declared parameter; checked at
    #: registration time.
    mutually_exclusive_parameters: tuple[tuple[str, ...], ...] = ()
    #: Dotted resource names this step reads from the shared ``M3Session``
    #: object itself, outside its ``reads``/``in:`` context keys - e.g.
    #: ``"session.processed.emg"`` for a step that calls
    #: ``session.detect_emg_breaths()``, which reads whatever the most
    #: recent preprocessing/ECG-removal step left on the session. See
    #: ``m3resp.workflows.session_deps``.
    session_reads: tuple[str, ...] = ()
    #: Dotted resource names this step writes onto the shared ``M3Session``
    #: object, e.g. ``"session.raw.eit"`` for a loader, or
    #: ``"session.quality"`` for a step that calls ``session.quality.add``.
    #: A resource name is an ancestor of any more specific name sharing its
    #: dotted prefix (``"session.raw"`` covers ``"session.raw.eit"``), so a
    #: step may declare whichever level of detail was checked.
    session_writes: tuple[str, ...] = ()
    #: Whether each call adds one provenance record to the session; see
    #: ``register_step(..., record=True)``.
    record: bool = False

    @property
    def operation_id(self) -> str:
        """Stable backend-neutral identifier. Currently the registered name."""

        return self.name


STEP_REGISTRY: dict[str, StepDefinition] = {}

#: Retired step name -> the canonical name it now resolves to. Populated by
#: ``register_step(..., aliases=...)``.
#:
#: Aliases resolve silently and are left out of `available_steps`,
#: `describe_steps` and the "available steps" text of `UnknownStepError`: an
#: existing spec keeps running unchanged, while discovery and any GUI built on
#: it only ever offer the current name.
STEP_ALIASES: dict[str, str] = {}


def register_step(
    name: str,
    *,
    reads: Mapping[str, str | None] | None = None,
    optional_reads: tuple[str, ...] = (),
    one_of_reads: tuple[tuple[str, ...], ...] = (),
    writes: tuple[str, ...] | None = None,
    replaces: tuple[str, ...] = (),
    requires: tuple[str, ...] = (),
    summary: str = "",
    description: str = "",
    parameters: tuple[StepParameter, ...] | None = None,
    mutually_exclusive_parameters: tuple[tuple[str, ...], ...] = (),
    input_artifacts: tuple[StepArtifact, ...] = (),
    output_artifacts: tuple[StepArtifact, ...] = (),
    session_reads: tuple[str, ...] = (),
    session_writes: tuple[str, ...] = (),
    modality: str | None = None,
    category: str | None = None,
    alternatives: tuple[str, ...] = (),
    optional_packages: tuple[str, ...] = (),
    resource_profile: str | None = None,
    version: str | None = None,
    deprecated_since: str | None = None,
    record: bool = False,
    aliases: tuple[str, ...] = (),
) -> Callable[[StepCallable], StepCallable]:
    """Register a function and its workflow inputs, outputs and descriptions.

    A step is a named operation. It reads values from the workflow context
    (mapped onto its argument names) and writes values back. A workflow file
    lists steps by name and joins them, so a workflow runs from a YAML or JSON
    file without new Python code. The descriptions of the settings, inputs and
    outputs (``StepParameter``, ``StepArtifact``) serve the step list and the
    GUI.

    Args:
        name: Operation name in lowercase prefix.operation form.
        reads: Function arguments mapped to default context keys. None values
            require explicit input bindings in the spec; for a name in
            optional_reads, None means the input is used only when the spec
            binds it.
        optional_reads: Names from reads that may be absent at execution time.
        one_of_reads: Groups of names from optional_reads of which at least
            one must be present.
        writes: Output names returned by the step, renameable through ``out:``.
            None gives the names of output_artifacts.
        replaces: Names from writes whose value replaces the value an earlier
            step wrote under the same context key.
        requires: Additional context keys required before execution.
        summary: Short description; defaults to the function docstring's first line.
        description: Longer description for step discovery.
        parameters: Static parameter descriptions, including units and limits.
            None reads them from the function: every argument that is not in
            reads and not ``session`` is a setting, with the name, type,
            default and ``Args:`` docstring entry of the argument and the
            :class:`~m3resp.workflows.step_settings.Setting` marker on its
            type.
        mutually_exclusive_parameters: Groups with at most one setting per invocation.
        input_artifacts: Descriptions of values read by the step.
        output_artifacts: Descriptions of values returned by the step.
        session_reads: Dotted names of session resources read directly.
        session_writes: Dotted names of session resources changed directly.
        modality: Device or technique associated with the step.
        category: Processing or measurement category.
        alternatives: Names of related operations.
        optional_packages: Package names used to report availability.
        resource_profile: Optional description of processing resources needed.
        version: Optional operation version.
        deprecated_since: Version from which this operation is deprecated.
        record: Add one provenance record to ``session.provenance`` after
            each call. The record holds the step name, its reads and writes,
            the installed version of its first optional package (None for a
            step without one), and the details the step returns under the
            output key ``"_provenance"``. That key is removed from the
            outputs. The step must read ``session``.
        aliases: Former operation names that resolve to this registration and
            are omitted from step discovery.

    Returns:
        Callable: Decorator that validates metadata, adds the definition and
            aliases to the registries, and returns the supplied function, or
            with ``record=True`` the function wrapped to record each call.

    Raises:
        ValueError: When applying the decorator, if a name or alias conflicts
            with a registration, optional_reads names an undeclared input,
            a one_of_reads group has fewer than two names or a name outside
            optional_reads, or replaces names an undeclared output.
        StepMetadataError: When applying the decorator, if names, parameters,
            input/output descriptions or their JSON representation are
            invalid, or ``record=True`` is set for a step that does not read
            ``session``.
    """

    def decorator(func: StepCallable) -> StepCallable:
        """Validate and register the step definition and aliases, returning
        func (wrapped when ``record=True``).
        """

        if name in STEP_REGISTRY:
            msg = f"Workflow step '{name}' is already registered."
            raise ValueError(msg)
        for alias in aliases:
            if alias in STEP_REGISTRY:
                msg = (
                    f"Cannot alias '{alias}' to '{name}': '{alias}' is itself a "
                    "registered step."
                )
                raise ValueError(msg)
            if STEP_ALIASES.get(alias) not in (None, name):
                msg = (
                    f"Workflow step alias '{alias}' is already mapped to "
                    f"'{STEP_ALIASES[alias]}'."
                )
                raise ValueError(msg)
        unknown_optional = set(optional_reads) - set(reads or {})
        if unknown_optional:
            msg = (
                f"Workflow step '{name}' declares optional_reads "
                f"{sorted(unknown_optional)} that are not in 'reads'."
            )
            raise ValueError(msg)
        for group in one_of_reads:
            if len(group) < 2 or not set(group) <= set(optional_reads):
                raise ValueError(
                    f"Workflow step '{name}' declares one_of_reads group "
                    f"{tuple(group)!r}; a group needs two or more names from "
                    "'optional_reads'."
                )
        if writes is None:
            step_writes = tuple(artifact.name for artifact in output_artifacts)
        else:
            step_writes = tuple(writes)
        if parameters is None:
            step_parameters = tuple(
                StepParameter(**setting)
                for setting in settings_from_function(
                    func, step_name=name, inputs=reads or {}
                )
            )
        else:
            step_parameters = tuple(parameters)
        unknown_replaces = set(replaces) - set(step_writes)
        if unknown_replaces:
            msg = (
                f"Workflow step '{name}' declares replaces "
                f"{sorted(unknown_replaces)} that are not in 'writes'."
            )
            raise ValueError(msg)
        if record and "session" not in (reads or {}):
            msg = f"Workflow step '{name}' sets record=True, so it must read 'session'."
            raise StepMetadataError(msg)
        step_func = _record_each_call(name, func) if record else func
        definition = StepDefinition(
            name=name,
            func=step_func,
            reads=dict(reads or {}),
            optional_reads=tuple(optional_reads),
            one_of_reads=tuple(tuple(group) for group in one_of_reads),
            writes=step_writes,
            replaces=tuple(replaces),
            requires=tuple(requires),
            summary=summary or (func.__doc__ or "").strip().split("\n", 1)[0],
            description=description,
            parameters=step_parameters,
            mutually_exclusive_parameters=tuple(
                tuple(group) for group in mutually_exclusive_parameters
            ),
            input_artifacts=tuple(input_artifacts),
            output_artifacts=tuple(output_artifacts),
            session_reads=tuple(session_reads),
            session_writes=tuple(session_writes),
            modality=modality,
            category=category,
            alternatives=tuple(alternatives),
            optional_packages=tuple(optional_packages),
            resource_profile=resource_profile,
            version=version,
            deprecated_since=deprecated_since,
            record=record,
        )
        _validate_step_definition(definition)
        STEP_REGISTRY[name] = definition
        for alias in aliases:
            STEP_ALIASES[alias] = name
        return step_func

    return decorator


def _record_each_call(name: str, func: StepCallable) -> StepCallable:
    """Wrap a step so that each call adds one provenance record to its session.

    The record is added after the step returns, with the fields described
    under ``record`` in :func:`register_step`.
    """

    func_signature = signature(func)

    @functools.wraps(func)
    def run_and_record(*args: Any, **kwargs: Any) -> Mapping[str, Any] | None:
        result = func(*args, **kwargs)
        if result is None:
            outputs: dict[str, Any] = {}
        else:
            outputs = dict(result)
        details = outputs.pop(PROVENANCE_KEY, {})
        session = func_signature.bind_partial(*args, **kwargs).arguments.get("session")
        if session is None:
            msg = (
                f"Workflow step '{name}' records each call in the session's "
                "provenance, so it needs a session."
            )
            raise TypeError(msg)
        definition = STEP_REGISTRY[name]
        session._record(
            name,
            definition.modality,
            parameters={
                "step": name,
                "reads": sorted(definition.reads),
                "writes": list(definition.writes),
                "upstream_version": (
                    optional_package_version(definition.optional_packages[0])
                    if definition.optional_packages
                    else None
                ),
                **details,
            },
        )
        return None if result is None else outputs

    return run_and_record


def _validate_step_definition(definition: StepDefinition) -> None:
    """Checks run when a step is registered.

    The step name and output names are checked for every step. Parameter
    and artifact descriptions are checked when the step declares them.
    """

    if not _NAME_PATTERN.match(definition.name):
        msg = (
            f"Step name '{definition.name}' must look like "
            "'<prefix>.<operation>' using lowercase snake_case."
        )
        raise StepMetadataError(msg)

    for output_name in (
        *definition.writes,
        *(a.name for a in definition.output_artifacts),
    ):
        if output_name in _RESERVED_OUTPUT_NAMES or output_name.startswith("_"):
            msg = (
                f"Step '{definition.name}' writes to reserved output name "
                f"'{output_name}'."
            )
            raise StepMetadataError(msg)

    _validate_parameters(definition)
    _validate_mutually_exclusive_parameters(definition)
    _validate_artifacts(definition.name, "input_artifacts", definition.input_artifacts)
    _validate_artifacts(
        definition.name, "output_artifacts", definition.output_artifacts
    )
    _validate_json_safe(definition)


def _validate_parameters(definition: StepDefinition) -> None:
    if not definition.parameters:
        return

    seen: set[str] = set()
    for param in definition.parameters:
        if param.name in seen:
            msg = (
                f"Step '{definition.name}' declares duplicate parameter '{param.name}'."
            )
            raise StepMetadataError(msg)
        seen.add(param.name)

        if param.name in definition.reads:
            msg = (
                f"Step '{definition.name}' parameter '{param.name}' collides "
                "with a declared context read of the same name."
            )
            raise StepMetadataError(msg)
        if param.value_type not in _PARAMETER_TYPES:
            msg = (
                f"Step '{definition.name}' parameter '{param.name}' has "
                f"unknown value_type '{param.value_type}'."
            )
            raise StepMetadataError(msg)
        if (
            param.minimum is not None
            and param.maximum is not None
            and param.minimum > param.maximum
        ):
            msg = (
                f"Step '{definition.name}' parameter '{param.name}' has "
                f"minimum {param.minimum} greater than maximum {param.maximum}."
            )
            raise StepMetadataError(msg)
        if (
            param.choices is not None
            and param.default is not None
            and param.default not in param.choices
        ):
            msg = (
                f"Step '{definition.name}' parameter '{param.name}' default "
                f"{param.default!r} is not one of its declared choices."
            )
            raise StepMetadataError(msg)

    _validate_parameters_against_signature(definition)


def _validate_parameters_against_signature(definition: StepDefinition) -> None:
    """When declared, a parameter must name a real keyword of the callable —
    unless the callable accepts ``**kwargs``, in which case we can't tell.
    """

    try:
        sig = signature(definition.func)
    except (TypeError, ValueError):
        return
    if any(p.kind is Parameter.VAR_KEYWORD for p in sig.parameters.values()):
        return
    accepted = set(sig.parameters)
    for param in definition.parameters:
        if param.name not in accepted:
            msg = (
                f"Step '{definition.name}' declares parameter '{param.name}', "
                "which is not a keyword argument of its function."
            )
            raise StepMetadataError(msg)


def _validate_mutually_exclusive_parameters(definition: StepDefinition) -> None:
    if not definition.mutually_exclusive_parameters:
        return

    declared = {p.name for p in definition.parameters}
    for group in definition.mutually_exclusive_parameters:
        if len(group) < 2:
            msg = (
                f"Step '{definition.name}' declares a mutually-exclusive "
                f"parameter group with fewer than two names: {group!r}."
            )
            raise StepMetadataError(msg)
        for name in group:
            if name not in declared:
                msg = (
                    f"Step '{definition.name}' declares mutually-exclusive "
                    f"group {group!r}, but '{name}' is not a declared parameter."
                )
                raise StepMetadataError(msg)


def _validate_artifacts(
    step_name: str, field_name: str, artifacts: tuple[StepArtifact, ...]
) -> None:
    seen: set[str] = set()
    for artifact in artifacts:
        if artifact.name in seen:
            msg = (
                f"Step '{step_name}' declares duplicate {field_name} entry "
                f"'{artifact.name}'."
            )
            raise StepMetadataError(msg)
        seen.add(artifact.name)
        if (
            artifact.quantity is not None
            and normalize_category(artifact.quantity) != artifact.quantity
        ):
            msg = (
                f"Step '{step_name}' gives {field_name} entry '{artifact.name}' "
                f"the quantity {artifact.quantity!r}, which is not a category "
                "name of m3resp.data.categories."
            )
            raise StepMetadataError(msg)


def _validate_json_safe(definition: StepDefinition) -> None:
    payload = {
        "parameters": [p.as_dict() for p in definition.parameters],
        "input_artifacts": [a.as_dict() for a in definition.input_artifacts],
        "output_artifacts": [a.as_dict() for a in definition.output_artifacts],
    }
    try:
        json.dumps(payload)
    except TypeError as exc:
        msg = (
            f"Step '{definition.name}' has non-JSON-safe parameter/artifact "
            f"metadata: {exc}."
        )
        raise StepMetadataError(msg) from exc


def get_step(name: str) -> StepDefinition:
    """Return a registered step definition, resolving former names through aliases.

    Raises UnknownStepError if the name is unregistered, listing current names.
    """

    definition = STEP_REGISTRY.get(name)
    if definition is not None:
        return definition

    canonical = STEP_ALIASES.get(name)
    if canonical is not None and canonical in STEP_REGISTRY:
        return STEP_REGISTRY[canonical]

    available = ", ".join(sorted(STEP_REGISTRY)) or "(none registered)"
    msg = f"Unknown workflow step '{name}'. Available steps: {available}."
    raise UnknownStepError(msg)


def available_steps() -> dict[str, str]:
    """Return a mapping of registered step name -> one-line summary."""

    # Ensure the built-in step package is imported so the registry is populated.
    from m3resp.workflows import steps  # noqa: F401

    return {name: step.summary for name, step in sorted(STEP_REGISTRY.items())}


@dataclass(frozen=True, kw_only=True)
class StepDescription(StepInfo):
    """What the command line and a GUI get for one registered step: the
    :class:`StepInfo` fields plus ``capability``. All values are JSON-safe,
    and :meth:`as_dict` gives them as a dictionary.
    """

    #: ``"available"``, ``"missing_optional_dependency"`` or ``"deprecated"``,
    #: from :func:`step_capability_state`.
    capability: str

    def as_dict(self) -> dict[str, Any]:
        """Every field by name; tuples become lists, and parameter and
        artifact descriptions become dictionaries.
        """

        return {
            item.name: _json_value(getattr(self, item.name)) for item in fields(self)
        }


def _json_value(value: Any) -> Any:
    """A field value as JSON-safe data: tuples become lists, and objects
    with an ``as_dict`` method become dictionaries.
    """

    if isinstance(value, tuple):
        return [_json_value(item) for item in value]
    if hasattr(value, "as_dict"):
        return value.as_dict()
    return value


def step_capability_state(name: str) -> str:
    """Report step availability without importing its optional packages.

    One of ``"available"``, ``"missing_optional_dependency"``, or
    ``"deprecated"``. ``"unavailable_in_build"`` is reserved for a future
    build-time capability distinction and is not produced by this generic
    implementation.
    """

    definition = get_step(name)
    if definition.deprecated_since is not None:
        return "deprecated"
    for package in definition.optional_packages:
        if importlib.util.find_spec(package) is None:
            return "missing_optional_dependency"
    return "available"


def describe_step(name: str) -> StepDescription:
    """Return the JSON-safe discovery description for one registered step."""

    # Ensure the built-in step package is imported, like available_steps()/
    # describe_steps() already do - otherwise a fresh process that calls
    # this directly (e.g. `m3resp describe <op>`) sees an empty registry.
    from m3resp.workflows import steps  # noqa: F401

    definition = get_step(name)
    shared = {item.name: getattr(definition, item.name) for item in fields(StepInfo)}
    shared["description"] = definition.description or definition.summary
    return StepDescription(**shared, capability=step_capability_state(name))


def describe_steps(*, prefix: str | None = None) -> list[StepDescription]:
    """Return discovery descriptions for every registered step, sorted by name.

    ``prefix`` restricts the result to names starting with e.g. ``"eit."``.
    """

    from m3resp.workflows import steps  # noqa: F401

    names = sorted(STEP_REGISTRY)
    if prefix is not None:
        names = [name for name in names if name.startswith(prefix)]
    return [describe_step(name) for name in names]
