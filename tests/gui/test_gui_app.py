"""The FastAPI application of the web interface service."""

from __future__ import annotations

import pytest

pytest.importorskip("fastapi")

from fastapi import Depends
from fastapi.testclient import TestClient

from m3resp import __version__
from m3resp.gui.access import TOKEN_HEADER, new_token, require_token
from m3resp.gui.app import create_app
from m3resp.gui.models import HealthResponse

TOKEN = "test-token"
TEST_HOSTS = ("127.0.0.1", "localhost", "testserver")


@pytest.fixture
def built_interface(tmp_path):
    (tmp_path / "index.html").write_text("<!DOCTYPE html><title>M3Resp app</title>")
    return tmp_path


def _client(static_dir, **kwargs):
    app = create_app(
        TOKEN, static_dir=static_dir, allowed_hosts=TEST_HOSTS, data_dir=static_dir
    )
    return TestClient(app, **kwargs)


def test_health_gives_status_and_version(tmp_path):
    response = _client(tmp_path).get("/api/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok", "version": __version__}
    HealthResponse.model_validate(response.json())


def test_built_interface_is_served_at_root(built_interface):
    response = _client(built_interface).get("/")

    assert response.status_code == 200
    assert "M3Resp app" in response.text


def test_root_tells_how_to_build_when_interface_is_missing(tmp_path):
    response = _client(tmp_path).get("/")

    assert response.status_code == 200
    assert "npm run build" in response.text


def test_unknown_host_name_is_refused(tmp_path):
    client = _client(tmp_path, base_url="http://evil.example")

    assert client.get("/api/health").status_code == 400


@pytest.fixture
def protected_client(tmp_path):
    app = create_app(
        TOKEN, static_dir=tmp_path, allowed_hosts=TEST_HOSTS, data_dir=tmp_path
    )

    @app.get("/api/protected", dependencies=[Depends(require_token)])
    def protected() -> dict[str, str]:
        return {"result": "data"}

    return TestClient(app)


def test_call_with_access_key_is_answered(protected_client):
    response = protected_client.get("/api/protected", headers={TOKEN_HEADER: TOKEN})

    assert response.status_code == 200
    assert response.json() == {"result": "data"}


@pytest.mark.parametrize("headers", [{}, {TOKEN_HEADER: "wrong"}, {TOKEN_HEADER: ""}])
def test_call_without_valid_access_key_is_refused(protected_client, headers):
    response = protected_client.get("/api/protected", headers=headers)

    assert response.status_code == 401
    assert response.json()["code"] == "no_access_key"
    assert "access key" in response.json()["message"]


def test_new_tokens_differ_and_are_long():
    tokens = {new_token() for _ in range(20)}

    assert len(tokens) == 20
    assert all(len(token) == 43 for token in tokens)
