"""Write the description of all calls of the service (OpenAPI schema) to a file.

The interface makes its TypeScript types and its call functions from this
file. The file also describes the messages of the live connection
(``/api/ws``) as the classes ``LiveMessage`` and ``LivePing``. Run it after a
change of a call or of a class in ``models.py``::

    python -m m3resp.gui.openapi frontend/openapi.json
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

from pydantic import TypeAdapter

from m3resp.gui.app import create_app
from m3resp.gui.models import LiveMessage, LivePing

_SCHEMA_REF = "#/components/schemas/{model}"


def openapi_schema() -> dict[str, Any]:
    """Return the OpenAPI schema of the service.

    Returns:
        dict[str, Any]: The schema as a JSON-ready dictionary.
    """

    schema = create_app("schema-only-token", data_dir=Path.cwd()).openapi()
    _add_live_messages(schema["components"]["schemas"])
    return schema


def _add_live_messages(classes: dict[str, Any]) -> None:
    """Add the messages of the live connection to the classes of the schema.

    OpenAPI has no way to describe a WebSocket call, so the messages go in as
    the classes ``LiveMessage`` (service to tab) and ``LivePing`` (tab to
    service), with the classes that they use.
    """

    for name, message_type in (("LiveMessage", LiveMessage), ("LivePing", LivePing)):
        message_schema = TypeAdapter(message_type).json_schema(
            mode="serialization", ref_template=_SCHEMA_REF
        )
        for used_name, used_schema in message_schema.pop("$defs", {}).items():
            present = classes.setdefault(used_name, used_schema)
            if _fields(present) != _fields(used_schema):
                raise ValueError(
                    f"Two different classes have the name {used_name} in the schema."
                )
        classes[name] = message_schema


def _fields(class_schema: dict[str, Any]) -> tuple[set[str], set[str]]:
    """Return the field names and the required field names of a class schema."""

    return set(class_schema.get("properties", {})), set(
        class_schema.get("required", [])
    )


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
