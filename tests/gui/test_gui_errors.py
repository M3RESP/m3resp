"""The one error format of the web interface service."""

from __future__ import annotations

import pytest

pytest.importorskip("fastapi")

from fastapi.testclient import TestClient

from m3resp.core.exceptions import UnknownStepError, WorkflowSpecError
from m3resp.gui.access import TOKEN_HEADER
from m3resp.gui.app import create_app
from m3resp.gui.errors import ErrorResponse, ServiceError
from m3resp.workflows.lifecycle import WorkflowExecutionError

TOKEN = "test-token"
TEST_HOSTS = ("127.0.0.1", "localhost", "testserver")


def _engine_failure():
    return WorkflowExecutionError(
        step_id="filter_1",
        position=2,
        operation_id="emg.filter",
        message="the band is too wide",
        cause=ValueError("band"),
    )


@pytest.fixture
def raising_client(tmp_path):
    app = create_app(
        TOKEN, static_dir=tmp_path, allowed_hosts=TEST_HOSTS, data_dir=tmp_path
    )

    errors = {
        "service": ServiceError(
            "my_code", "Plain message.", hint="Do this.", status_code=418
        ),
        "spec": WorkflowSpecError("the spec is wrong"),
        "unknown_step": UnknownStepError("no step 'x'"),
        "step": _engine_failure(),
        "bug": ZeroDivisionError("division by zero"),
    }

    @app.get("/api/raise/{kind}")
    def raise_error(kind: str) -> None:
        raise errors[kind]

    return TestClient(app, headers={TOKEN_HEADER: TOKEN}, raise_server_exceptions=False)


@pytest.mark.parametrize(
    ("kind", "status_code", "code"),
    [
        ("service", 418, "my_code"),
        ("spec", 400, "invalid_workflow"),
        ("unknown_step", 400, "unknown_step"),
        ("step", 400, "step_failed"),
        ("bug", 500, "internal_error"),
    ],
)
def test_each_error_answers_in_one_format(raising_client, kind, status_code, code):
    response = raising_client.get(f"/api/raise/{kind}")

    assert response.status_code == status_code
    error = ErrorResponse.model_validate(response.json())
    assert error.code == code
    assert error.message


def test_service_error_keeps_message_and_hint(raising_client):
    error = ErrorResponse.model_validate(
        raising_client.get("/api/raise/service").json()
    )

    assert error.message == "Plain message."
    assert error.hint == "Do this."
    assert error.recoverable is True


def test_step_failure_names_the_step(raising_client):
    error = ErrorResponse.model_validate(raising_client.get("/api/raise/step").json())

    assert error.step_id == "filter_1"


def test_unexpected_error_hides_the_trace_and_gives_a_log_id(raising_client):
    error = ErrorResponse.model_validate(raising_client.get("/api/raise/bug").json())

    assert error.recoverable is False
    assert error.log_id is not None and len(error.log_id) == 12
    assert "division" not in error.message
    assert "log file" in (error.hint or "")


def test_unknown_address_answers_in_the_error_format(raising_client):
    response = raising_client.get("/api/no-such-call")

    assert response.status_code == 404
    assert ErrorResponse.model_validate(response.json()).code == "not_found"
