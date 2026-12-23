"""One answer format for every error of the service.

Each error answer holds a code, a message and a hint in plain language, the
severity, and whether the user can fix the cause. An error that the service
did not expect also gets a log id: the full trace goes to the log file under
that id, and the user sees only the id.
"""

from __future__ import annotations

import uuid
from collections.abc import Callable
from typing import Any, Literal

from fastapi import FastAPI, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from loguru import logger
from pydantic import BaseModel, ConfigDict
from pydantic_core import PydanticSerializationError
from starlette.exceptions import HTTPException

from m3resp.core.exceptions import (
    InvalidPathError,
    MissingModalityDataError,
    OptionalDependencyError,
    UnknownStepError,
    WorkflowSpecError,
)
from m3resp.workflows.lifecycle import WorkflowExecutionError


class ErrorResponse(BaseModel):
    """The answer of the service when a call fails.

    Attributes:
        code (str): Short fixed name of the error, for example
            ``"session_not_found"``. The interface can act on it.
        message (str): What went wrong, in plain language.
        severity (Literal["error", "fatal"]): ``"fatal"`` when the service
            must start again; ``"error"`` otherwise.
        recoverable (bool): True when the user can fix the cause, for
            example with another file or another setting.
        step_id (str | None): The workflow step of the error, when there is one.
        hint (str | None): What the user can do next.
        log_id (str | None): Id of the full trace in the log file.
    """

    model_config = ConfigDict(json_schema_serialization_defaults_required=True)

    code: str
    message: str
    severity: Literal["error", "fatal"] = "error"
    recoverable: bool = True
    step_id: str | None = None
    hint: str | None = None
    log_id: str | None = None


class ServiceError(Exception):
    """An error that the service reports to the interface.

    Raise it in a route with a fixed ``code`` and a plain ``message``. The
    handler of :func:`add_error_handlers` turns it into an
    :class:`ErrorResponse`.

    Args:
        code (str): Short fixed name of the error.
        message (str): What went wrong, in plain language.
        status_code (int): HTTP status of the answer.
        hint (str | None): What the user can do next.
        step_id (str | None): The workflow step of the error.
        recoverable (bool): True when the user can fix the cause.
    """

    def __init__(
        self,
        code: str,
        message: str,
        *,
        status_code: int = status.HTTP_400_BAD_REQUEST,
        hint: str | None = None,
        step_id: str | None = None,
        recoverable: bool = True,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.response = ErrorResponse(
            code=code,
            message=message,
            hint=hint,
            step_id=step_id,
            recoverable=recoverable,
        )


# Errors of the engine that the user can fix, with their code and hint.
_ENGINE_ERRORS: tuple[tuple[type[Exception], str, str | None], ...] = (
    (
        WorkflowSpecError,
        "invalid_workflow",
        "Check the steps and settings of the workflow.",
    ),
    (InvalidPathError, "invalid_path", "Check the name of the file or folder."),
    (UnknownStepError, "unknown_step", "Check the name of the step in the workflow."),
    (
        OptionalDependencyError,
        "missing_package",
        "Install the package that the message names, then start M3Resp again.",
    ),
    (
        MissingModalityDataError,
        "missing_data",
        "Load the recording that the message names.",
    ),
    (WorkflowExecutionError, "step_failed", None),
)

ERROR_RESPONSES: dict[int | str, dict[str, Any]] = {
    code: {"model": ErrorResponse, "description": description}
    for code, description in (
        (400, "The request cannot be done"),
        (401, "The access key is missing or wrong"),
        (404, "The thing asked for does not exist"),
        (409, "The request conflicts with data on disk or in the workflow"),
        (422, "Some values of the request are not valid"),
        (500, "Unexpected error"),
    )
}
"""The error answers of every call, for the description of the calls (OpenAPI)."""

_HTTP_CODES = {
    status.HTTP_401_UNAUTHORIZED: "no_access_key",
    status.HTTP_404_NOT_FOUND: "not_found",
    status.HTTP_405_METHOD_NOT_ALLOWED: "not_allowed",
}


def _answer(status_code: int, response: ErrorResponse) -> JSONResponse:
    return JSONResponse(status_code=status_code, content=response.model_dump())


def add_error_handlers(app: FastAPI) -> None:
    """Make every error of ``app`` answer with an :class:`ErrorResponse`.

    Args:
        app (FastAPI): The application of the service.
    """

    @app.exception_handler(ServiceError)
    async def service_error(request: Request, exc: ServiceError) -> JSONResponse:
        return _answer(exc.status_code, exc.response)

    @app.exception_handler(HTTPException)
    async def http_error(request: Request, exc: HTTPException) -> JSONResponse:
        code = _HTTP_CODES.get(exc.status_code, "request_refused")
        message = str(exc.detail)
        if exc.status_code == status.HTTP_404_NOT_FOUND and message == "Not Found":
            message = f"The service has no call at {request.url.path}."
        return _answer(exc.status_code, ErrorResponse(code=code, message=message))

    @app.exception_handler(RequestValidationError)
    async def invalid_request(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        problems = "; ".join(
            f"{'.'.join(str(part) for part in error['loc'] if part != 'body')}: {error['msg']}"
            for error in exc.errors()
        )
        return _answer(
            status.HTTP_422_UNPROCESSABLE_CONTENT,
            ErrorResponse(
                code="invalid_request", message=f"Some values are not valid: {problems}"
            ),
        )

    @app.exception_handler(PydanticSerializationError)
    async def unwritable_answer(
        request: Request, exc: PydanticSerializationError
    ) -> JSONResponse:
        return _answer(
            status.HTTP_422_UNPROCESSABLE_CONTENT,
            ErrorResponse(
                code="invalid_request",
                message="Some text of the request holds characters that cannot be saved.",
                hint="Type the text again.",
            ),
        )

    for error_type, code, hint in _ENGINE_ERRORS:
        app.add_exception_handler(error_type, _engine_error_handler(code, hint))

    @app.exception_handler(Exception)
    async def unexpected_error(request: Request, exc: Exception) -> JSONResponse:
        log_id = uuid.uuid4().hex[:12]
        logger.opt(exception=exc).error(
            "Unexpected error {} in {} {}", log_id, request.method, request.url.path
        )
        return _answer(
            status.HTTP_500_INTERNAL_SERVER_ERROR,
            ErrorResponse(
                code="internal_error",
                message="M3Resp met an unexpected error.",
                recoverable=False,
                hint="Please send the log file to the M3Resp team.",
                log_id=log_id,
            ),
        )


def _engine_error_handler(code: str, hint: str | None) -> Callable[..., Any]:
    """Make the handler that answers an engine error with ``code`` and ``hint``."""

    async def handler(request: Request, exc: Exception) -> JSONResponse:
        return _answer(
            status.HTTP_400_BAD_REQUEST,
            ErrorResponse(
                code=code,
                message=str(exc),
                hint=hint,
                step_id=getattr(exc, "step_id", None),
            ),
        )

    return handler
