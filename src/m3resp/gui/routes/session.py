"""Calls for the open session: new, save, load and the session details."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, Request

from m3resp.gui.access import require_token
from m3resp.gui.models import (
    LoadSessionRequest,
    SavedSession,
    SaveSessionRequest,
    SessionDetails,
    SessionView,
)
from m3resp.gui.routes.signals import Signals
from m3resp.gui.session_store import SessionStore

router = APIRouter(
    prefix="/session", tags=["session"], dependencies=[Depends(require_token)]
)


def get_store(request: Request) -> SessionStore:
    """Return the session store of the application."""

    store: SessionStore = request.app.state.sessions
    return store


Store = Annotated[SessionStore, Depends(get_store)]


@router.get("")
def read_session(store: Store) -> SessionView:
    """Return the open session."""

    return store.view()


@router.post("/new", tags=["signals"])
def new_session(store: Store, signals: Signals) -> SessionView:
    """Close the open session and start an empty one."""

    view = store.new()
    signals.clear()
    return view


@router.put("/details")
def update_details(details: SessionDetails, store: Store) -> SessionView:
    """Replace the details of the open session."""

    return store.update_details(details)


@router.post("/save")
def save_session(body: SaveSessionRequest, store: Store) -> SessionView:
    """Write the open session to its session folder."""

    return store.save(body.folder)


@router.post("/load", tags=["signals"])
def load_session(
    body: LoadSessionRequest, store: Store, signals: Signals
) -> SessionView:
    """Open the session saved in a session folder."""

    view = store.load(body.folder)
    signals.clear()
    return view


@router.get("/saved")
def list_saved_sessions(store: Store) -> list[SavedSession]:
    """List the sessions in the sessions folder of M3Resp, the newest first."""

    return store.saved_sessions()
