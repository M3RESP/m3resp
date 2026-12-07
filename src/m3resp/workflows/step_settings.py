"""Read the settings of a workflow step from its function.

A setting of a step is an argument of the step function that is not an input
(a name in ``reads``) and not ``session``. The function gives the name, the
type, the default, and whether the setting is required (an argument without
a default). The ``Args:`` section of the function docstring gives the
description. A :class:`Setting` marker on the type gives the unit, the limits,
the path kind and the "advanced" flag::

    @register_step("emg.envelope", reads={"signal": "emg_filtered"}, ...)
    def envelope(
        signal,
        *,
        window_seconds: Annotated[float, Setting(unit="s", minimum=0)] = 0.2,
        method: Literal["rms", "arv"] = "rms",
    ):
        '''Compute the EMG envelope.

        Args:
            signal (Signal): The filtered EMG.
            window_seconds (float): Length of the moving window.
            method (str): How the envelope is calculated.
        '''

:func:`settings_from_function` gives one dictionary per setting, with the
fields of :class:`~m3resp.workflows.registry.StepParameter`.
"""

from __future__ import annotations

import collections.abc
import inspect
import re
import types
import typing
from collections.abc import Callable, Collection, Mapping
from dataclasses import dataclass
from typing import Annotated, Any, Literal

from m3resp.core.exceptions import StepMetadataError

__all__ = ["Setting", "docstring_arguments", "settings_from_function"]

_EMPTY = inspect.Parameter.empty

#: Types that give the value type ``"mapping"``.
_MAPPING_TYPES = (dict, Mapping, collections.abc.MutableMapping)

#: Types that give the value type ``"list"``.
_LIST_TYPES = (list, tuple, set, frozenset, collections.abc.Sequence)

#: A Google docstring entry: ``name (type): text`` or ``name: text``.
_ENTRY = re.compile(
    r"^\*{0,2}(?P<name>[A-Za-z_]\w*)\s*(?:\((?P<type>.*?)\))?\s*:(?:\s+(?P<text>.*))?$"
)


# eq=False: each marker equals only itself. Python keeps one copy of equal
# Annotated types, so two markers that compare equal (0 and 0.0) would share
# the values of the first one.
@dataclass(frozen=True, eq=False)
class Setting:
    """Unit, limits, path kind and "advanced" flag of a step setting.

    Put it on the type of the argument with ``Annotated``::

        outlier_percentile: Annotated[float, Setting(minimum=0, maximum=100)] = 33.0
        file_path: Annotated[str | list[str], Setting(path="file")]

    Attributes:
        unit (str | None): Unit of the value, for example ``"s"`` or ``"Hz"``.
        minimum (float | None): Smallest allowed value.
        maximum (float | None): Largest allowed value.
        advanced (bool): True for a setting that most users keep at its
            default. A GUI can hide it until the user asks for it.
        path (bool | str): ``"file"`` or ``"directory"`` for a path to a file
            or a folder, True for a path of either kind. The type
            ``str | list[str]`` also takes a list of paths.
    """

    unit: str | None = None
    minimum: float | None = None
    maximum: float | None = None
    advanced: bool = False
    path: bool | Literal["file", "directory"] = False

    def __post_init__(self) -> None:
        if self.path not in (True, False, "file", "directory"):
            msg = (
                f"Setting(path={self.path!r}): path must be 'file', "
                "'directory', True or False."
            )
            raise StepMetadataError(msg)


def docstring_arguments(func: Callable[..., Any]) -> dict[str, str]:
    """Read the ``Args:`` section of a Google style docstring.

    The text of an entry is its first line after the colon and all lines
    below it with a deeper indent, joined with one space.

    Args:
        func (Callable[..., Any]): Function with the docstring.

    Returns:
        dict[str, str]: Description of each argument, by argument name. Empty
        when the docstring has no ``Args:`` section.
    """

    lines = inspect.cleandoc(func.__doc__ or "").splitlines()
    starts = [index for index, line in enumerate(lines) if line.strip() == "Args:"]
    if not starts:
        return {}
    header_indent = _indent(lines[starts[0]])
    entries: dict[str, list[str]] = {}
    entry_indent: int | None = None
    current: list[str] | None = None
    for line in lines[starts[0] + 1 :]:
        if not line.strip():
            continue
        indent = _indent(line)
        if indent <= header_indent:
            break
        if entry_indent is None:
            entry_indent = indent
        if indent == entry_indent:
            match = _ENTRY.match(line.strip())
            if match is None:
                current = None
                continue
            current = entries.setdefault(match["name"], [])
            if match["text"]:
                current.append(match["text"].strip())
        elif current is not None:
            current.append(line.strip())
    return {name: " ".join(text) for name, text in entries.items()}


def settings_from_function(
    func: Callable[..., Any], *, step_name: str, inputs: Collection[str]
) -> list[dict[str, Any]]:
    """Describe the settings of a step function.

    Args:
        func (Callable[..., Any]): The step function.
        step_name (str): Name of the step, for the error messages.
        inputs (Collection[str]): Argument names that are step inputs.

    Returns:
        list[dict[str, Any]]: One dictionary per setting, in the order of the
        arguments, with the fields of ``StepParameter``. The description is
        empty for a setting without an ``Args:`` entry.

    Raises:
        StepMetadataError: If a setting has no type, a type without a value
            type, a type name that cannot be found in the module of the
            function, or more than one Setting marker.
    """

    descriptions = docstring_arguments(func)
    namespace = getattr(func, "__globals__", {})
    settings = []
    for argument in inspect.signature(func).parameters.values():
        if (
            argument.name in inputs
            or argument.name == "session"
            or argument.kind
            in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
        ):
            continue
        where = f"Setting '{argument.name}' of step '{step_name}'"
        hint = _resolve(argument.annotation, namespace, where)
        settings.append(
            {
                "name": argument.name,
                **_describe_type(hint, where),
                "required": argument.default is _EMPTY,
                "default": None if argument.default is _EMPTY else argument.default,
                "description": descriptions.get(argument.name, ""),
            }
        )
    return settings


def _indent(line: str) -> int:
    return len(line) - len(line.lstrip())


def _resolve(annotation: Any, namespace: dict[str, Any], where: str) -> Any:
    """The type of an argument. A type written as text is read in the module
    of the step function.
    """

    if annotation is _EMPTY:
        msg = f"{where} has no type. Give the argument a type, for example 'float'."
        raise StepMetadataError(msg)
    if not isinstance(annotation, str):
        return annotation
    try:
        return eval(annotation, dict(namespace))
    except Exception as exc:
        msg = (
            f"{where} has the type {annotation!r}, which cannot be read in the "
            f"module of the step function: {exc}."
        )
        raise StepMetadataError(msg) from exc


def _describe_type(hint: Any, where: str) -> dict[str, Any]:
    """The value type, choices and marker fields of one setting type."""

    markers: list[Setting] = []
    members = [
        _strip_annotated(member, markers)
        for member in _union_members(_strip_annotated(hint, markers))
    ]
    members = [member for member in members if member is not type(None)]
    if len(markers) > 1:
        msg = f"{where} has more than one Setting marker."
        raise StepMetadataError(msg)
    marker = markers[0] if markers else Setting()
    if not members:
        msg = f"{where} has the type None. Give it the type of its values."
        raise StepMetadataError(msg)

    choices = None
    allow_list = False
    if marker.path is not False:
        value_type = "path"
        allow_list = any(_origin(member) in _LIST_TYPES for member in members)
    else:
        value_type, choices = _value_type(members[0], where)
    return {
        "value_type": value_type,
        "choices": choices,
        "unit": marker.unit,
        "minimum": marker.minimum,
        "maximum": marker.maximum,
        "path_kind": marker.path if isinstance(marker.path, str) else None,
        "allow_list": allow_list,
        "advanced": marker.advanced,
    }


def _strip_annotated(hint: Any, markers: list[Setting]) -> Any:
    """The type inside ``Annotated[...]``. Its Setting markers are added to
    markers.
    """

    if typing.get_origin(hint) is Annotated:
        base, *extras = typing.get_args(hint)
        markers.extend(extra for extra in extras if isinstance(extra, Setting))
        return base
    return hint


def _union_members(hint: Any) -> tuple[Any, ...]:
    if typing.get_origin(hint) in (typing.Union, types.UnionType):
        return typing.get_args(hint)
    return (hint,)


def _origin(hint: Any) -> Any:
    return typing.get_origin(hint) or hint


def _value_type(hint: Any, where: str) -> tuple[str, tuple[Any, ...] | None]:
    """The value type and choices of a type without ``None`` and markers."""

    if typing.get_origin(hint) is Literal:
        choices = typing.get_args(hint)
        if all(isinstance(c, int) and not isinstance(c, bool) for c in choices):
            return "integer", choices
        return "choice", choices
    if hint is bool:
        return "boolean", None
    if hint is int:
        return "integer", None
    if hint is float:
        return "number", None
    if hint is str:
        return "string", None
    origin = _origin(hint)
    if origin in _MAPPING_TYPES:
        return "mapping", None
    if origin in _LIST_TYPES:
        return "list", None
    msg = (
        f"{where} has the type {hint!r}. A setting type is bool, int, float, "
        "str, a Literal of values, a mapping or a list, each with or without "
        "None."
    )
    raise StepMetadataError(msg)
