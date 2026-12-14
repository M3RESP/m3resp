"""Write the description of all calls of the service (OpenAPI schema) to a file.

The interface makes its TypeScript types and its call functions from this
file. Run it after a change of a call or of a class in ``models.py``::

    python -m m3resp.gui.openapi frontend/openapi.json
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

from m3resp.gui.app import create_app


def openapi_schema() -> dict[str, Any]:
    """Return the OpenAPI schema of the service.

    Returns:
        dict[str, Any]: The schema as a JSON-ready dictionary.
    """

    return create_app("schema-only-token", data_dir=Path.cwd()).openapi()


def schema_text() -> str:
    """Return the OpenAPI schema as the text of ``frontend/openapi.json``.

    Returns:
        str: JSON with sorted keys, two spaces of indent and a final newline.
    """

    return json.dumps(openapi_schema(), indent=2, sort_keys=True) + "\n"


def write_schema(path: str | os.PathLike[str]) -> Path:
    """Write the OpenAPI schema of the service to ``path``.

    Args:
        path (str | os.PathLike[str]): The file to write.

    Returns:
        Path: The written file.
    """

    target = Path(path)
    target.write_text(schema_text(), encoding="utf-8")
    return target


def main(argv: list[str] | None = None) -> None:
    """Write the schema to the file named on the command line."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", help="File to write, for example frontend/openapi.json")
    args = parser.parse_args(argv)
    print(f"Wrote {write_schema(args.path)}")


if __name__ == "__main__":
    main()
