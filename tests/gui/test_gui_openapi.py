"""``frontend/openapi.json`` must describe the calls of the service as they are.

The interface makes its TypeScript types and call functions from this file.
After a change of a call or of a class in ``m3resp.gui.models``, write the
file again with ``python -m m3resp.gui.openapi frontend/openapi.json`` and
then run ``npm run generate:api`` in ``frontend/``.
"""

from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("fastapi")

from m3resp.gui.openapi import schema_text, write_schema

SCHEMA_FILE = Path(__file__).resolve().parents[2] / "frontend" / "openapi.json"


@pytest.mark.skipif(not SCHEMA_FILE.is_file(), reason="no frontend folder")
def test_openapi_file_matches_the_service():
    assert SCHEMA_FILE.read_text(encoding="utf-8") == schema_text(), (
        "frontend/openapi.json is out of date. Run: "
        "python -m m3resp.gui.openapi frontend/openapi.json"
    )


def test_each_call_is_named_after_its_function():
    from m3resp.gui.openapi import openapi_schema

    names = {
        operation["operationId"]
        for path in openapi_schema()["paths"].values()
        for operation in path.values()
    }
    assert {"health", "read_session", "save_session", "load_session"} <= names


def test_access_key_header_is_not_a_parameter_of_the_calls():
    assert "x-m3resp-token" not in schema_text().lower()


def test_write_schema_writes_the_same_text(tmp_path):
    path = write_schema(tmp_path / "openapi.json")

    assert path.read_text(encoding="utf-8") == schema_text()


def test_messages_of_the_live_connection_are_in_the_schema():
    from m3resp.gui.openapi import openapi_schema

    classes = openapi_schema()["components"]["schemas"]

    assert {"LiveMessage", "LivePing", "LiveReady", "JobEvent", "LiveError"} <= set(
        classes
    )
    assert classes["LiveMessage"]["discriminator"]["propertyName"] == "type"
