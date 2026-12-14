"""Access key check for the calls of the service.

``m3resp gui`` makes a new random access key at each start and puts it in the
address that it opens in the browser. The interface sends the key with every
call in the ``X-M3Resp-Token`` header. Other programs and web pages on the
same computer do not know the key, so the service refuses their calls.
"""

from __future__ import annotations

import secrets
from typing import Annotated

from fastapi import Header, HTTPException, Request, status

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

    expected: str = request.app.state.token
    if x_m3resp_token is None or not secrets.compare_digest(
        x_m3resp_token.encode(), expected.encode()
    ):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=(
                "This call has no valid access key. Open M3Resp with the "
                "address that 'm3resp gui' shows."
            ),
        )
