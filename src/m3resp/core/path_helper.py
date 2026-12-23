"""Path helpers shared across the package."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from m3resp.core.exceptions import InvalidPathError


def expand_path(value: str | os.PathLike[str]) -> Path:
    """Turn a path that a user wrote into a ``Path``.

    A ``~`` at the start becomes the home folder.

    Args:
        value (str | os.PathLike[str]): The path, for example
            ``"~/study/results"``.

    Returns:
        Path: The path. A relative path stays relative.

    Raises:
        InvalidPathError: If the path starts with ``~`` and a name that is not
            a user of this computer, or holds a null character.
    """

    if "\0" in os.fspath(value):
        raise InvalidPathError("A path cannot hold a null character.")
    try:
        return Path(value).expanduser()
    except RuntimeError as error:
        raise InvalidPathError(
            f"The path '{value}' starts with '~' and the name of an unknown user. "
            "Write './' in front of it for a folder with this name."
        ) from error


def resolve_optional_path(base: str | Path, value: Any) -> Path | None:
    """Resolve an optional config path relative to ``base``."""

    if value is None:
        return None
    path = expand_path(value)
    if path.is_absolute():
        return path
    return (Path(base) / path).resolve()
