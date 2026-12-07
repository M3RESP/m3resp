"""The description of every built-in step, compared with a stored copy.

``tests/snapshots/step_registry.json`` holds, for each built-in workflow
step, what :func:`~m3resp.workflows.registry.describe_step` gives (without
``capability``, which depends on the installed packages) and the context keys
the step reads and writes. A change to a step setting, an input, an output or
a text shows up here as a difference.

To write the file again after a planned change, run::

    python tests/test_step_registry_snapshot.py

and check the difference in the file before you commit it.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from m3resp.workflows.registry import STEP_ALIASES, STEP_REGISTRY, describe_step

SNAPSHOT_PATH = Path(__file__).resolve().parent / "snapshots" / "step_registry.json"

#: Module of the built-in steps. Steps that tests register are left out.
BUILTIN_MODULE = "m3resp.workflows.steps"

#: Fields of the step definition that ``describe_step`` does not give.
CONTEXT_FIELDS = (
    "reads",
    "writes",
    "replaces",
    "optional_reads",
    "one_of_reads",
    "requires",
    "mutually_exclusive_parameters",
    "session_reads",
    "session_writes",
    "record",
)


def _builtin_names() -> list[str]:
    from m3resp.workflows import steps  # noqa: F401

    return sorted(
        name
        for name, definition in STEP_REGISTRY.items()
        if definition.func.__module__.startswith(BUILTIN_MODULE)
    )


def registry_snapshot() -> dict[str, Any]:
    """Describe every built-in step as JSON data.

    Returns:
        dict[str, Any]: ``steps`` maps each step name to its description and
        context keys; ``aliases`` maps each former step name to the current
        name.
    """

    names = _builtin_names()
    steps: dict[str, Any] = {}
    for name in names:
        description = describe_step(name).as_dict()
        del description["capability"]
        definition = STEP_REGISTRY[name]
        for field_name in CONTEXT_FIELDS:
            description[field_name] = getattr(definition, field_name)
        steps[name] = description
    aliases = {old: new for old, new in sorted(STEP_ALIASES.items()) if new in steps}
    # One pass through JSON turns tuples into lists, as in the stored file.
    return json.loads(json.dumps({"steps": steps, "aliases": aliases}))


def _differences(expected: Any, actual: Any, path: str) -> list[str]:
    """List the places where two JSON values differ.

    Args:
        expected (Any): The stored value.
        actual (Any): The value from the current code.
        path (str): Where the values are, for example
            ``/steps/eit.load/parameters/vendor``.

    Returns:
        list[str]: One line per difference, with its place and both values.
    """

    if isinstance(expected, dict) and isinstance(actual, dict):
        lines = []
        for key in sorted(set(expected) | set(actual), key=str):
            if key not in actual:
                lines.append(f"{path}/{key}: missing in the code")
            elif key not in expected:
                lines.append(f"{path}/{key}: new in the code")
            else:
                lines += _differences(expected[key], actual[key], f"{path}/{key}")
        return lines
    if isinstance(expected, list) and isinstance(actual, list):
        if _all_named(expected) and _all_named(actual):
            lines = _differences(_by_name(expected), _by_name(actual), path)
            if [item["name"] for item in expected] != [item["name"] for item in actual]:
                lines.append(f"{path}: the names are in a different order")
            return lines
        if len(expected) == len(actual):
            lines = []
            for index, (old, new) in enumerate(zip(expected, actual, strict=True)):
                lines += _differences(old, new, f"{path}/{index}")
            return lines
    if expected == actual and type(expected) is type(actual):
        return []
    return [f"{path}: stored {expected!r}, code {actual!r}"]


def _all_named(items: list[Any]) -> bool:
    return bool(items) and all(
        isinstance(item, dict) and "name" in item for item in items
    )


def _by_name(items: list[dict[str, Any]]) -> dict[str, Any]:
    return {item["name"]: item for item in items}


def test_every_builtin_step_matches_the_stored_description():
    expected = json.loads(SNAPSHOT_PATH.read_text(encoding="utf-8"))

    differences = _differences(expected, registry_snapshot(), "")

    assert not differences, "\n".join(differences)


def test_the_snapshot_holds_every_builtin_step():
    stored = json.loads(SNAPSHOT_PATH.read_text(encoding="utf-8"))

    assert sorted(stored["steps"]) == _builtin_names()


def test_a_changed_setting_is_named_in_the_differences():
    stored = registry_snapshot()
    changed = json.loads(json.dumps(stored))
    [vendor] = [
        parameter
        for parameter in changed["steps"]["eit.load"]["parameters"]
        if parameter["name"] == "vendor"
    ]
    vendor["value_type"] = "string"

    differences = _differences(stored, changed, "")

    path = "/steps/eit.load/parameters/vendor/value_type"
    assert differences == [f"{path}: stored 'choice', code 'string'"]


if __name__ == "__main__":
    SNAPSHOT_PATH.write_text(
        json.dumps(registry_snapshot(), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(f"Wrote {SNAPSHOT_PATH}")
