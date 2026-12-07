"""Changed default settings of the workflow steps.

Every step setting has a built-in default in m3resp. A defaults file lists,
for each step, only the settings that get another value, for example for all
the analyses of one study group:

.. code-block:: yaml

    eit.butterworth_filter:
      order: 5
    emg.envelope:
      window_seconds: 0.2

A workflow file gives such a file with ``defaults_file:`` and can hold the
same kind of list in its ``defaults:`` section. ``M3Session(defaults=...)``
uses the list for the session methods. When the same setting has a value in
more than one place, this order applies, from low to high priority:

1. the built-in default of m3resp,
2. the defaults given to the session (``M3Session(defaults=...)``),
3. the defaults file (``defaults_file:``, or ``m3resp run --defaults``),
4. the ``defaults:`` section of the workflow file,
5. the value in the ``with:`` block of the step.

``m3resp defaults`` writes all built-in defaults in this format.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

import yaml

from m3resp.core.exceptions import WorkflowSpecError

if TYPE_CHECKING:
    import os

    from m3resp.workflows.spec import WorkflowSpec

#: Step name -> setting name -> value.
StepDefaults = dict[str, dict[str, Any]]

__all__ = [
    "StepDefaults",
    "builtin_step_defaults",
    "check_step_defaults",
    "exclusive_partners",
    "format_step_defaults",
    "load_defaults_document",
    "merge_step_defaults",
    "read_step_defaults",
    "session_method_defaults",
    "workflow_step_defaults",
]


def read_step_defaults(path: str | os.PathLike[str]) -> StepDefaults:
    """Read a defaults file and check it against the registered steps.

    Args:
        path (str | os.PathLike[str]): A YAML file, or a JSON file when the
            name ends in ``.json``. It maps step names to the settings that
            change.

    Returns:
        StepDefaults: The changed settings of each step.

    Raises:
        OSError: If the file cannot be read.
        WorkflowSpecError: If the text is not valid YAML or JSON, is not a
            mapping of step names to mappings of settings, names an unknown
            step or setting, or gives a value of the wrong type or outside
            the limits of the setting.
    """

    file_path = Path(path).expanduser().resolve()
    return check_step_defaults(
        load_defaults_document(file_path), source=f"defaults file {file_path}"
    )


def load_defaults_document(path: str | os.PathLike[str]) -> Any:
    """Read the content of a defaults file without checks.

    Args:
        path (str | os.PathLike[str]): A YAML file, or a JSON file when the
            name ends in ``.json``.

    Returns:
        Any: The content of the file; an empty dictionary for an empty file.

    Raises:
        OSError: If the file cannot be read.
        WorkflowSpecError: If the text is not valid YAML or JSON.
    """

    file_path = Path(path).expanduser().resolve()
    text = file_path.read_text(encoding="utf-8")
    try:
        raw = (
            json.loads(text)
            if file_path.suffix.lower() == ".json"
            else yaml.safe_load(text)
        )
    except (json.JSONDecodeError, yaml.YAMLError) as exc:
        msg = f"The defaults file {file_path} cannot be read: {exc}"
        raise WorkflowSpecError(msg) from exc
    return {} if raw is None else raw


def check_step_defaults(defaults: Any, *, source: str = "defaults") -> StepDefaults:
    """Check changed default settings against the registered steps.

    Args:
        defaults (Any): A mapping of step names to mappings of setting names
            and values.
        source (str): Where the values come from, for the error message.

    Returns:
        StepDefaults: A copy of ``defaults``.

    Raises:
        WorkflowSpecError: If ``defaults`` has the wrong shape, names an
            unknown step or setting, or gives a value of the wrong type or
            outside the limits of the setting. The message lists all
            problems.
    """

    from m3resp.workflows.engine.diagnostics import step_defaults_diagnostics

    problems = [
        d.message
        for d in step_defaults_diagnostics(defaults, source=source)
        if d.severity == "error"
    ]
    if problems:
        msg = "\n".join(problems)
        raise WorkflowSpecError(msg)
    return {step: dict(settings) for step, settings in defaults.items()}


def merge_step_defaults(
    *layers: Mapping[str, Mapping[str, Any]] | None,
) -> StepDefaults:
    """Combine lists of changed settings; a later list wins.

    Some steps take one of two settings for the same value, for example
    ``gate_width_seconds`` or ``gate_width_samples`` of ``emg.ecg_gating``.
    When a later list sets one of them, the other one of an earlier list is
    dropped.

    Args:
        *layers (Mapping[str, Mapping[str, Any]] | None): Lists of changed
            settings, from low to high priority. None is skipped.

    Returns:
        StepDefaults: For each step, the settings of all lists. A setting in
            a later list replaces the same setting of an earlier list.
    """

    merged: StepDefaults = {}
    for layer in layers:
        for step, settings in (layer or {}).items():
            current = merged.setdefault(step, {})
            for name in exclusive_partners(step, settings):
                current.pop(name, None)
            current.update(settings)
    return merged


def exclusive_partners(step: str, settings: Mapping[str, Any]) -> set[str]:
    """Return the settings that cannot be given together with ``settings``.

    Args:
        step (str): Name of a registered step. An unknown name gives an
            empty set.
        settings (Mapping[str, Any]): Settings given for the step. A
            setting with the value None counts as not given.

    Returns:
        set[str]: The other members of each group of mutually exclusive
            settings of which ``settings`` gives a member.
    """

    from m3resp.workflows.registry import STEP_REGISTRY

    definition = STEP_REGISTRY.get(step)
    if definition is None:
        return set()
    partners: set[str] = set()
    for group in definition.mutually_exclusive_parameters:
        given = [name for name in group if settings.get(name) is not None]
        if given:
            partners.update(name for name in group if name not in given)
    return partners


def builtin_step_defaults(prefix: str | None = None) -> StepDefaults:
    """Return the built-in default of every optional step setting.

    Settings that a step needs from the user (for example a file path) are
    left out.

    Args:
        prefix (str | None): Only steps whose name starts with this text,
            for example ``"emg."``. None gives all steps.

    Returns:
        StepDefaults: For each step with optional settings, their built-in
            defaults, in the order the step lists them. None means that the
            step chooses the value from the data.
    """

    from m3resp.workflows.engine._shared import _ensure_steps_registered
    from m3resp.workflows.registry import STEP_REGISTRY

    _ensure_steps_registered()
    result: StepDefaults = {}
    for name in sorted(STEP_REGISTRY):
        if prefix is not None and not name.startswith(prefix):
            continue
        settings = {
            parameter.name: _plain(parameter.default)
            for parameter in STEP_REGISTRY[name].parameters
            if not parameter.required and parameter.value_type != "path"
        }
        if settings:
            result[name] = settings
    return result


def format_step_defaults(defaults: Mapping[str, Mapping[str, Any]]) -> str:
    """Write changed or built-in settings as the text of a defaults file.

    Args:
        defaults (Mapping[str, Mapping[str, Any]]): Step name -> setting
            name -> value.

    Returns:
        str: YAML text that `read_step_defaults` reads back.
    """

    header = (
        "# Default settings of the m3resp workflow steps.\n"
        "# Keep only the settings you change; every other setting keeps its\n"
        "# built-in default. null means that the step chooses the value.\n"
    )
    body = yaml.safe_dump(
        {step: dict(settings) for step, settings in defaults.items()},
        sort_keys=False,
        default_flow_style=False,
        allow_unicode=True,
    )
    return header + body


def workflow_step_defaults(
    spec: WorkflowSpec,
    base: Mapping[str, Mapping[str, Any]] | None = None,
) -> StepDefaults:
    """Return the changed settings that apply to the steps of a workflow.

    Args:
        spec (WorkflowSpec): The workflow, with its ``defaults_file`` and its
            ``defaults`` section.
        base (Mapping[str, Mapping[str, Any]] | None): Changed settings with
            a lower priority than the file, for example those of the session
            that runs the workflow.

    Returns:
        StepDefaults: ``base``, then the defaults file, then the ``defaults``
            section, each later one winning.

    Raises:
        OSError: If the defaults file cannot be read.
        WorkflowSpecError: If the defaults file or the section is not valid.
    """

    from_file = (
        read_step_defaults(spec.defaults_file) if spec.defaults_file is not None else {}
    )
    section = check_step_defaults(spec.defaults, source="the 'defaults' section")
    return merge_step_defaults(base, from_file, section)


#: Session methods that take the settings of one step under the same names.
_SAME_NAME_STEPS: dict[str, str] = {
    "preprocess_emg": "emg.preprocess",
    "emg_moving_baseline": "emg.moving_baseline",
    "emg_slopesum_baseline": "emg.slopesum_baseline",
    "detect_emg_breaths": "emg.detect_breaths",
}

#: Session methods that take some of the settings of one or more steps,
#: under the same or another name: argument name -> (step name, setting name).
_RENAMED_SETTINGS: dict[str, dict[str, tuple[str, str]]] = {
    "preprocess_eit": {
        "subject_type": ("eit.detect_rates", "subject_type"),
        "welch_window_seconds": ("eit.detect_rates", "welch_window_seconds"),
        "min_respiratory_rate_hz": ("eit.detect_rates", "min_respiratory_rate_hz"),
        "max_respiratory_rate_hz": ("eit.detect_rates", "max_respiratory_rate_hz"),
        "min_heart_rate_hz": ("eit.detect_rates", "min_heart_rate_hz"),
        "max_heart_rate_hz": ("eit.detect_rates", "max_heart_rate_hz"),
        "lowpass_hz": ("eit.butterworth_filter", "lowpass_hz"),
        "highpass_hz": ("eit.butterworth_filter", "highpass_hz"),
        "filter_order": ("eit.butterworth_filter", "order"),
        "breath_min_duration_seconds": ("eit.detect_breaths", "min_duration_s"),
    },
    "detect_ventilator_breaths": {
        name: ("ventilator.detect_breaths", name)
        for name in (
            "breath_width_seconds",
            "threshold_fraction",
            "prominence_fraction",
            "threshold_refined_fraction",
            "prominence_refined_fraction",
        )
    },
    "postprocess_emg": {
        "baseline_window_seconds": ("emg.moving_baseline", "window_seconds"),
        "baseline_step_seconds": ("emg.moving_baseline", "step_seconds"),
        "baseline_percentile": ("emg.moving_baseline", "percentile"),
        "slope_window_seconds": (
            "emg.onoffpeak_slope_extrapolation",
            "slope_window_seconds",
        ),
        "aub_window_seconds": ("emg.area_under_baseline", "window_seconds"),
    },
}

#: Step settings that select a stored result; they are never taken from a
#: list of changed defaults by a session method.
_SESSION_OWN_SETTINGS = frozenset({"variant"})


def session_method_defaults(
    defaults: Mapping[str, Mapping[str, Any]], method: str
) -> dict[str, Any]:
    """Return the changed settings that apply to an `M3Session` method.

    A session method takes the settings of the step it runs, for example
    ``preprocess_emg`` those of ``emg.preprocess``. Some arguments have
    other names; ``preprocess_eit`` takes ``filter_order`` for the setting
    ``order`` of ``eit.butterworth_filter``.

    Args:
        defaults (Mapping[str, Mapping[str, Any]]): Changed settings: step
            name -> setting name -> value.
        method (str): Name of the session method, for example
            ``"preprocess_emg"``.

    Returns:
        dict[str, Any]: Argument name -> value for the changed settings that
            the method takes. Empty for a method without step settings.
    """

    result: dict[str, Any] = {}
    step = _SAME_NAME_STEPS.get(method)
    if step is not None:
        result.update(
            (name, value)
            for name, value in defaults.get(step, {}).items()
            if name not in _SESSION_OWN_SETTINGS
        )
    for argument, (step_name, setting) in _RENAMED_SETTINGS.get(method, {}).items():
        settings = defaults.get(step_name, {})
        if setting in settings:
            result[argument] = settings[setting]
    return result


def _plain(value: Any) -> Any:
    """Return a value that YAML writes as a plain list, number or text."""

    if isinstance(value, tuple):
        return [_plain(item) for item in value]
    return value
