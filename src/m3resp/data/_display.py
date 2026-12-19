"""Short text forms of m3resp objects, for ``repr`` and ``summary``.

Each ``repr`` is one line of at most ``MAX_REPR_LENGTH`` characters in angle
brackets: the class name and the few fields that tell the objects apart, such
as the name, the modality, the number of samples and the time span. The angle
brackets follow the Python convention for a ``repr`` that cannot be used to
make the object again. ``summary`` of a collection gives one such line per
item.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import numpy as np

#: The longest ``repr``, in characters.
MAX_REPR_LENGTH = 79

#: The longest name in a ``repr``, in characters; a longer name is cut.
MAX_NAME_LENGTH = 32


def short_repr(kind: str, *parts: str | None) -> str:
    """Return ``<kind(part, part, ...)>``, cut to ``MAX_REPR_LENGTH`` characters.

    Args:
        kind (str): The class name.
        *parts (str | None): The parts in the brackets; None and empty
            parts are left out.

    Returns:
        str: One line of at most ``MAX_REPR_LENGTH`` characters. A longer
            line ends in ``...)>``.
    """

    text = f"<{kind}({', '.join(part for part in parts if part)})>"
    if len(text) <= MAX_REPR_LENGTH:
        return text
    return text[: MAX_REPR_LENGTH - 5] + "...)>"


def number(value: Any) -> str:
    """Return a number with at most 6 significant digits, for example ``4.05``.

    Args:
        value (Any): A number; anything else is returned as text.

    Returns:
        str: The number as text.
    """

    try:
        return f"{float(value):.6g}"
    except (TypeError, ValueError):
        return str(value)


def time_span(start: Any, end: Any) -> str:
    """Return ``"<start> to <end> s"``.

    Args:
        start (Any): The first time, in seconds.
        end (Any): The last time, in seconds.

    Returns:
        str: The time span as text.
    """

    return f"{number(start)} to {number(end)} s"


def samples_text(values: Any) -> str:
    """Return ``"<n> samples"`` for 1D values, else the shape, for example ``1200x32x32``.

    Args:
        values (Any): The values.

    Returns:
        str: The size as text.
    """

    array = np.asarray(values)
    if array.ndim <= 1:
        return f"{array.size} samples"
    return "x".join(str(size) for size in array.shape)


def grid_text(values: Any) -> str:
    """Return the shape of a grid as ``"<rows>x<columns>"``.

    Args:
        values (Any): The grid.

    Returns:
        str: The shape as text.
    """

    return "x".join(str(size) for size in np.shape(values))


def quoted(name: Any) -> str | None:
    """Return the name in quotes, cut to ``MAX_NAME_LENGTH`` characters.

    Args:
        name (Any): The name.

    Returns:
        str | None: ``repr(name)``, or None when there is no name. A longer
            name ends in ``...``.
    """

    if name is None:
        return None
    text = str(name)
    if len(text) > MAX_NAME_LENGTH:
        text = text[: MAX_NAME_LENGTH - 3] + "..."
    return repr(text)


def count_text(count: int, noun: str) -> str:
    """Return ``"1 <noun>"`` or ``"<count> <noun>s"``.

    Args:
        count (int): The number.
        noun (str): The word in the singular, for example ``"mask"``.

    Returns:
        str: The number and the word.
    """

    return f"{count} {noun}" if count == 1 else f"{count} {noun}s"


def unique_names(items: Iterable[Any]) -> list[str]:
    """Return the names of the items, each once, in the order they first appear.

    Args:
        items (Iterable[Any]): Objects with a ``name``; an item without a
            name counts as ``"<no name>"``.

    Returns:
        list[str]: The names.
    """

    names: dict[str, None] = {}
    for item in items:
        name = getattr(item, "name", None)
        names[str(name) if name is not None else "<no name>"] = None
    return list(names)


def collection_repr(kind: str, items: list[Any], noun: str = "item") -> str:
    """Return ``<kind(<n> <noun>s: name, name, ...)>``, or ``<kind(empty)>``.

    Args:
        kind (str): The class name of the collection.
        items (list[Any]): The items of the collection.
        noun (str): The word for one item.

    Returns:
        str: One line of at most ``MAX_REPR_LENGTH`` characters.
    """

    if not items:
        return short_repr(kind, "empty")
    return short_repr(
        kind, f"{count_text(len(items), noun)}: " + ", ".join(unique_names(items))
    )


def collection_summary(header: str, items: list[Any]) -> str:
    """Return a header line, then the ``repr`` of each item on its own line.

    Args:
        header (str): The first line, for example the ``repr`` of the
            collection.
        items (list[Any]): The items of the collection.

    Returns:
        str: The lines, joined with line breaks; each item line starts
            with two spaces.
    """

    return "\n".join([header, *(f"  {item!r}" for item in items)])
