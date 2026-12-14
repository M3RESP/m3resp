"""Session calls of the web interface service: new, details, save, load."""

from __future__ import annotations

import json

import pytest

pytest.importorskip("fastapi")

from m3resp.gui.errors import ErrorResponse
from m3resp.gui.models import SessionView
from m3resp.gui.session_store import new_session_id, read_session_file

DETAILS = {
    "subject_id": "subject_01",
    "subject_type": "neonate",
    "recording_id": "rec_7",
    "mode": "PS",
    "timepoint": "t1",
    "body_position": "prone",
    "session_state": "baseline",
    "notes": "First test.",
}


def _view(response) -> SessionView:
    assert response.status_code == 200, response.text
    return SessionView.model_validate(response.json())


def _error(response, status_code: int, code: str) -> ErrorResponse:
    assert response.status_code == status_code, response.text
    error = ErrorResponse.model_validate(response.json())
    assert error.code == code
    return error


def test_new_session_id_has_date_and_time():
    from datetime import UTC, datetime

    now = datetime(2026, 12, 14, 15, 30, 9, tzinfo=UTC)
    assert new_session_id(now) == "2026-12-14_153009"


def test_service_starts_with_an_empty_unsaved_session(client):
    view = _view(client.get("/api/session"))

    assert view.folder is None
    assert view.unsaved_changes is False
    assert view.session.details.subject_type == "adult"
    assert view.session.stages.check_open is False


def test_session_calls_need_the_access_key(client):
    response = client.get("/api/session", headers={"X-M3Resp-Token": "wrong"})

    _error(response, 401, "no_access_key")


def test_details_change_marks_unsaved_changes(client):
    view = _view(client.put("/api/session/details", json=DETAILS))

    assert view.session.details.model_dump() == DETAILS
    assert view.unsaved_changes is True


def test_details_with_unknown_choice_are_refused(client):
    response = client.put(
        "/api/session/details", json={**DETAILS, "body_position": "upside"}
    )

    error = _error(response, 422, "invalid_request")
    assert "body_position" in error.message


def test_save_writes_session_json_to_the_default_folder(client, data_dir):
    client.put("/api/session/details", json=DETAILS)
    view = _view(client.post("/api/session/save", json={}))

    expected = data_dir / "sessions" / view.session.id
    assert view.folder == str(expected)
    assert view.unsaved_changes is False
    assert view.session.saved is not None
    saved = json.loads((expected / "session.json").read_text(encoding="utf-8"))
    assert saved["format"] == "m3resp-session"
    assert saved["format_version"] == 1
    assert saved["details"] == DETAILS


def test_save_then_load_gives_the_same_session(client, tmp_path):
    client.put("/api/session/details", json=DETAILS)
    folder = tmp_path / "my_session"
    saved = _view(client.post("/api/session/save", json={"folder": str(folder)}))

    _view(client.post("/api/session/new"))
    loaded = _view(client.post("/api/session/load", json={"folder": str(folder)}))

    assert loaded.session == saved.session
    assert loaded.folder == str(folder)
    assert loaded.unsaved_changes is False


def test_second_save_goes_to_the_same_folder(client, tmp_path):
    folder = tmp_path / "my_session"
    client.post("/api/session/save", json={"folder": str(folder)})
    client.put("/api/session/details", json=DETAILS)

    view = _view(client.post("/api/session/save", json={}))

    assert view.folder == str(folder)
    assert read_session_file(folder / "session.json").details.subject_id == "subject_01"


def test_save_refuses_a_folder_of_another_session(client, tmp_path):
    folder = tmp_path / "shared"
    client.post("/api/session/save", json={"folder": str(folder)})
    first = (folder / "session.json").read_text(encoding="utf-8")

    other = json.loads(first)
    other["id"] = "1999-01-01_000000"
    (folder / "session.json").write_text(json.dumps(other), encoding="utf-8")

    _error(
        client.post("/api/session/save", json={"folder": str(folder)}),
        409,
        "folder_in_use",
    )


def test_save_refuses_a_relative_folder(client):
    response = client.post("/api/session/save", json={"folder": "relative/folder"})

    _error(response, 400, "folder_not_absolute")


def test_load_of_a_folder_without_session(client, tmp_path):
    response = client.post("/api/session/load", json={"folder": str(tmp_path)})

    error = _error(response, 404, "session_not_found")
    assert error.hint is not None


def test_load_of_a_session_from_a_newer_version(client, tmp_path):
    (tmp_path / "session.json").write_text(
        json.dumps({"format": "m3resp-session", "format_version": 99, "id": "x"}),
        encoding="utf-8",
    )

    _error(
        client.post("/api/session/load", json={"folder": str(tmp_path)}),
        400,
        "session_too_new",
    )


@pytest.mark.parametrize(
    "content",
    [
        "not json",
        json.dumps({"format": "other"}),
        json.dumps({"format": "m3resp-session", "id": 3}),
    ],
)
def test_load_of_a_damaged_session_file(client, tmp_path, content):
    (tmp_path / "session.json").write_text(content, encoding="utf-8")

    _error(
        client.post("/api/session/load", json={"folder": str(tmp_path)}),
        400,
        "session_not_valid",
    )


def test_saved_sessions_lists_the_newest_first(client, data_dir):
    first = _view(client.post("/api/session/save", json={}))
    (data_dir / "sessions" / "broken").mkdir()
    (data_dir / "sessions" / "broken" / "session.json").write_text(
        "{", encoding="utf-8"
    )
    client.post("/api/session/new")
    client.put("/api/session/details", json=DETAILS)
    second_id = "2999-01-01_000000"
    second = _view(
        client.post(
            "/api/session/save", json={"folder": str(data_dir / "sessions" / second_id)}
        )
    )

    response = client.get("/api/session/saved")

    assert response.status_code == 200
    listed = response.json()
    assert [entry["folder"] for entry in listed] == [second.folder, first.folder]
    assert listed[0]["subject_id"] == "subject_01"
