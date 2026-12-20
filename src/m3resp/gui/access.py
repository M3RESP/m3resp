"""Access key check for the calls of the service.

``m3resp gui`` makes a new random access key at each start and puts it in the
address that it opens in the browser. The interface sends the key with every
call in the ``X-M3Resp-Token`` header. Other programs and web pages on the
same computer do not know the key, so the service refuses their calls.

A browser cannot put a header on a live connection (WebSocket), so the live
connection carries the key in the address (``/api/ws?token=...``). The
service also checks that the page that opens it comes from the service itself
(the ``Origin`` header), because browsers let any web page open a WebSocket.
"""

from __future__ import annotations

import secrets
from typing import Annotated

from fastapi import (
    Header,
    HTTPException,
    Query,
    Request,
    WebSocket,
    WebSocketException,
    status,
)
from loguru import logger

TOKEN_HEADER = "X-M3Resp-Token"


def new_token() -> str:
    """Make a new random access key.

    Returns:
        str: A key of 43 characters, safe to use in an address.
    """

    return secrets.token_urlsafe(32)


def require_token(
    request: Request,
    x_m3resp_token: Annotated[str | None, Header(include_in_schema=False)] = None,
) -> None:
    """Refuse a call that does not carry the access key of this service.

    Use it as a FastAPI dependency on every router that reads or changes
    session data.

    Args:
        request (Request): The incoming call. ``request.app.state.token``
            holds the key of this service.
        x_m3resp_token (str | None): Value of the ``X-M3Resp-Token`` header.

    Raises:
        HTTPException: Status 401 when the header is missing or holds a
            different key.
    """

    if not _is_token(x_m3resp_token, request.app.state.token):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=(
                "This call has no valid access key. Open M3Resp with the "
                "address that 'm3resp gui' shows."
            ),
        )


def require_live_access(
    websocket: WebSocket,
    token: Annotated[str | None, Query()] = None,
) -> None:
    """Refuse a live connection without the access key or from another web page.

    Use it as a FastAPI dependency on the live connection route.

    Args:
        websocket (WebSocket): The connection that a tab opens.
            ``websocket.app.state.token`` holds the key of this service.
        token (str | None): Value of ``token`` in the address.

    Raises:
        WebSocketException: Code 1008 when the key is missing or wrong, or
            when the ``Origin`` header is missing or names another address
            than the service. The browser then sees a closed connection.
    """

    origin = websocket.headers.get("origin")
    expected_origin = f"http://{websocket.headers.get('host')}"
    if not _is_token(token, websocket.app.state.token):
        reason = "no valid access key"
    elif origin != expected_origin:
        reason = f"the page at {origin} is not the M3Resp interface"
    else:
        return
    logger.warning("Live connection refused: {}.", reason)
    raise WebSocketException(code=status.WS_1008_POLICY_VIOLATION, reason=reason)


def _is_token(given: str | None, expected: str) -> bool:
    """Return True when ``given`` is the access key ``expected``."""

    return given is not None and secrets.compare_digest(
        given.encode(), expected.encode()
    )
