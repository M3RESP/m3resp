"""Categories: the physical quantity of a signal, parameter, pixel map or flag.

``Signal.modality`` is the device that recorded the data (``"eit"``,
``"emg"``, ``"ventilator"``). ``Signal.category`` is the physical quantity of
the values (an impedance, an airway pressure, a flow, a volume). The two are
separate fields: a ventilator records pressure, flow and volume, and airway
pressure can come from a ventilator or from an EIT device.

The categories form a tree, stored in ``category_tree.yaml`` next to this
module. A category is part of every group above it: ``airway_pressure`` is
part of ``pressure``, and ``pressure`` is part of ``physical_measurement``.
`is_category` uses the tree, so a step that needs pressure data accepts an
airway, esophageal, gastric or transpulmonary pressure.

`normalize_category` gives the name of a category in the tree for a known
name or a known other name (an alias, for example ``"paw"`` for
``"airway_pressure"``). It gives None for an unknown name; the data classes
then keep the unknown name as it is. Add aliases with
`register_category_alias`, or read them from a file with
`load_category_aliases`.
"""

from __future__ import annotations

import json
from functools import cache
from pathlib import Path
from typing import Any, Literal, get_args

import yaml

#: The file with the category tree.
CATEGORY_TREE_FILE = Path(__file__).resolve().parent / "category_tree.yaml"

#: Categories that m3resp gives to its own data, for code completion in an
#: editor. ``Signal.category`` accepts any name.
_KNOWN_CATEGORIES_LITERAL = Literal[
    "impedance",
    "electrical_potential",
    "pressure",
    "airway_pressure",
    "esophageal_pressure",
    "gastric_pressure",
    "transpulmonary_pressure",
    "flow",
    "airflow",
    "volume",
    "tidal_volume",
]
Category = _KNOWN_CATEGORIES_LITERAL | str

#: Built-in ``alias -> category`` pairs. A name of the tree also matches by
#: itself. Aliases are matched without regard to upper or lower case, spaces at
#: the ends, or spaces and hyphens in place of underscores.
_DEFAULT_CATEGORY_ALIASES: dict[str, str] = {
    # impedance (EIT)
    "global_impedance": "impedance",
    "pixel_impedance": "impedance",
    # electrical potential (EMG). An envelope of an EMG signal is still an
    # electrical potential; "envelope" is a processing state.
    "emg": "electrical_potential",
    "emg_raw": "electrical_potential",
    "emg_envelope": "electrical_potential",
    # pressures
    "paw": "airway_pressure",
    "pes": "esophageal_pressure",
    "pga": "gastric_pressure",
    "pl": "transpulmonary_pressure",
    # volume
    "vt": "tidal_volume",
}

#: The aliases in use. `register_category_alias` and `load_category_aliases`
#: add to it, and `reset_category_aliases` restores the built-in pairs.
_CATEGORY_ALIASES: dict[str, str] = dict(_DEFAULT_CATEGORY_ALIASES)


def _key(name: str) -> str:
    """Return the form of a name used for matching: lower case, underscores."""

    return "_".join(name.strip().lower().replace("-", " ").split())


@cache
def _parents() -> dict[str, str | None]:
    """Read the tree file and return the group above each category.

    Returns:
        dict[str, str | None]: For each category in the tree, the group
            directly above it, or None for a category at the top.

    Raises:
        ValueError: If a name occurs twice in the tree file.
    """

    parents: dict[str, str | None] = {}

    def add(node: Any, parent: str | None) -> None:
        if isinstance(node, list):
            for item in node:
                add(item, parent)
            return
        if isinstance(node, dict):
            for name, children in node.items():
                add(str(name), parent)
                add(children or [], _key(str(name)))
            return
        name = _key(str(node))
        if name in parents:
            raise ValueError(
                f"The category {name!r} occurs twice in {CATEGORY_TREE_FILE}."
            )
        parents[name] = parent

    add(yaml.safe_load(CATEGORY_TREE_FILE.read_text(encoding="utf-8")), None)
    return parents


#: All categories of the tree.
KNOWN_CATEGORIES = frozenset(_parents())

_MISSING_IN_TREE = set(get_args(_KNOWN_CATEGORIES_LITERAL)) - KNOWN_CATEGORIES
if _MISSING_IN_TREE:  # pragma: no cover - a check of the tree file
    raise ValueError(f"Categories missing in the tree file: {sorted(_MISSING_IN_TREE)}")


def normalize_category(name: str | None) -> str | None:
    """Return the category in the tree for a name or an alias.

    Args:
        name (str | None): A category name or alias, in any case. Spaces and
            hyphens count as underscores, so ``"Airway pressure"`` gives
            ``"airway_pressure"``.

    Returns:
        str | None: The category name, or None if the name is None or
            unknown.
    """

    if name is None:
        return None
    key = _key(name)
    if key in _CATEGORY_ALIASES:
        return _CATEGORY_ALIASES[key]
    return key if key in KNOWN_CATEGORIES else None


def category_path(name: str | None) -> tuple[str, ...]:
    """Return the groups above a category and the category itself, top first.

    Args:
        name (str | None): A category name or alias.

    Returns:
        tuple[str, ...]: For example ``("physical_measurement", "pressure",
            "pressure_relative_to_atmospheric_pressure", "airway_pressure")``
            for ``"paw"``. Empty for a name outside the tree.
    """

    category = normalize_category(name)
    if category not in KNOWN_CATEGORIES:
        return ()
    parents = _parents()
    path: list[str] = []
    current: str | None = category
    while current is not None:
        path.append(current)
        current = parents[current]
    return tuple(reversed(path))


def is_category(category: str | None, group: str | None) -> bool:
    """Return whether a category is the same as a group or part of it.

    Args:
        category (str | None): The category of the data, for example
            ``"airway_pressure"``.
        group (str | None): The category or group to test, for example
            ``"pressure"``.

    Returns:
        bool: True if both names give the same category, or if ``group`` is
            above ``category`` in the tree. ``is_category("paw", "pressure")``
            is True, and ``is_category("pressure", "airway_pressure")`` is
            False. Two unknown names give True only when they are the same
            name. None gives False.
    """

    if category is None or group is None:
        return False
    category_name = normalize_category(category) or _key(category)
    group_name = normalize_category(group) or _key(group)
    if category_name == group_name:
        return True
    return group_name in category_path(category_name)


def register_category_alias(alias: str, canonical: str) -> None:
    """Add an alias for a category, for the rest of the Python session.

    Args:
        alias (str): The other name, for example ``"pdi"``.
        canonical (str): The category it stands for, for example
            ``"transdiaphragmatic_pressure"``. A name of the tree is stored in
            the form of the tree; another name is stored as given.

    Use `save_category_aliases` to keep the alias in a file.
    """

    _CATEGORY_ALIASES[_key(alias)] = (
        _key(canonical) if _key(canonical) in KNOWN_CATEGORIES else canonical
    )


def category_aliases() -> dict[str, str]:
    """Return a copy of the aliases in use (``alias -> category``)."""

    return dict(_CATEGORY_ALIASES)


def reset_category_aliases() -> None:
    """Restore the built-in aliases and remove all added ones."""

    _CATEGORY_ALIASES.clear()
    _CATEGORY_ALIASES.update(_DEFAULT_CATEGORY_ALIASES)


def save_category_aliases(path: str | Path, *, only_custom: bool = True) -> Path:
    """Write the aliases in use to a YAML or JSON file.

    Args:
        path (str | Path): The file to write. A ``.json`` file gets JSON; any
            other file gets YAML.
        only_custom (bool): If True, write only the aliases that are added or
            changed compared with the built-in ones. If False, write all
            aliases in use.

    Returns:
        Path: The full path of the written file.
    """

    resolved = Path(path).expanduser().resolve()
    if only_custom:
        payload = {
            alias: canonical
            for alias, canonical in _CATEGORY_ALIASES.items()
            if _DEFAULT_CATEGORY_ALIASES.get(alias) != canonical
        }
    else:
        payload = dict(_CATEGORY_ALIASES)

    if resolved.suffix.lower() == ".json":
        text = json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True)
    else:
        text = yaml.safe_dump(payload, allow_unicode=True, sort_keys=True)
    resolved.write_text(text, encoding="utf-8")
    return resolved


def load_category_aliases(path: str | Path, *, replace: bool = False) -> dict[str, str]:
    """Read aliases from a YAML or JSON file and add them.

    Args:
        path (str | Path): A file with ``alias: category`` pairs. A ``.json``
            file is read as JSON; any other file as YAML.
        replace (bool): If True, first restore the built-in aliases, so the
            result is the built-in aliases plus the file. If False, add the
            file to the aliases in use.

    Returns:
        dict[str, str]: A copy of the aliases in use after the file is read.

    Raises:
        TypeError: If the file does not hold ``alias: category`` pairs.
    """

    resolved = Path(path).expanduser().resolve()
    text = resolved.read_text(encoding="utf-8")
    raw: Any = (
        json.loads(text) if resolved.suffix.lower() == ".json" else yaml.safe_load(text)
    )

    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        msg = (
            f"Category alias file {resolved} must hold 'alias: category' "
            f"pairs, got {type(raw).__name__}."
        )
        raise TypeError(msg)

    if replace:
        reset_category_aliases()
    for alias, canonical in raw.items():
        register_category_alias(str(alias), str(canonical))
    return category_aliases()
