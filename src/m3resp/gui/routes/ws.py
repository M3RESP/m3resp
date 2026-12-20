"""The live connection (WebSocket ``/api/ws``) between the service and one tab.

The service sends the messages of :data:`m3resp.gui.models.LiveMessage`: first
a ``ready`` message, then the events of :class:`m3resp.gui.live.LiveHub`. The
tab can send ``{"type": "ping"}``; the service answers ``{"type": "pong"}``.
All other actions of the tab are normal calls of the service.
"""

from __future__ import annotations

import asyncio

from fastapi import APIRouter, Depends, WebSocket, WebSocketDisconnect
from loguru import logger
from pydantic import ValidationError
from starlette.websockets import WebSocketDisconnected

from m3resp.gui.access import require_live_access
from m3resp.gui.errors import ErrorResponse
from m3resp.gui.live import LiveHub, LiveQueue
from m3resp.gui.models import LiveError, LivePing, LivePong

router = APIRouter(tags=["live"], dependencies=[Depends(require_live_access)])

_CLOSED = (WebSocketDisconnect, WebSocketDisconnected)
"""Errors that mean the tab closed the connection."""


@router.websocket("/ws")
async def live_events(websocket: WebSocket) -> None:
    """Send the live messages of the service to one tab until the tab closes.

    A second task sends the messages, while this function reads the messages
    of the tab.
    """

    await websocket.accept()
    hub: LiveHub = websocket.app.state.live
    with hub.connection() as queue:
        sender = asyncio.create_task(_send_messages(websocket, queue))
        try:
            await _answer_requests(websocket, queue)
        finally:
            sender.cancel()
            (outcome,) = await asyncio.gather(sender, return_exceptions=True)
    if isinstance(outcome, Exception):
        logger.opt(exception=outcome).error("The live connection could not send.")


async def _send_messages(websocket: WebSocket, queue: LiveQueue) -> None:
    """Send the messages of ``queue`` to the tab, in order, until it closes."""

    try:
        while True:
            message = await queue.get()
            await websocket.send_text(message.model_dump_json())
    except _CLOSED:
        return


async def _answer_requests(websocket: WebSocket, queue: LiveQueue) -> None:
    """Read the messages of the tab until it closes the connection.

    The answers go through ``queue``, so that only :func:`_send_messages`
    writes to the connection. When the queue is full, the tab reads nothing,
    and the answer is dropped.
    """

    while True:
        received = await websocket.receive()
        if received["type"] == "websocket.disconnect":
            return
        answer = _answer(received.get("text"))
        try:
            queue.put_nowait(answer)
        except asyncio.QueueFull:
            logger.warning("A tab reads no live messages; an answer was dropped.")


def _answer(text: str | None) -> LivePong | LiveError:
    """Return the answer to one message of the tab; ``None`` is a binary message."""

    try:
        LivePing.model_validate_json(text or "")
    except ValidationError:
        return LiveError(
            error=ErrorResponse(
                code="invalid_message",
                message='The service cannot read this message; it reads only {"type": "ping"}.',
            )
        )
    return LivePong()
