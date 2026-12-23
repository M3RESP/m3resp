"""The FastAPI application of the M3Resp service.

All calls start with ``/api``. The built interface (the files in ``static/``)
is served at ``/``.
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from fastapi.routing import APIRoute
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware

from m3resp import __version__
from m3resp.gui.demo import DEMO_RECORDING
from m3resp.gui.demo import demo_signals as make_demo_signals
from m3resp.gui.errors import ERROR_RESPONSES, add_error_handlers
from m3resp.gui.live import LiveHub
from m3resp.gui.routes import session, signals, system, workflows, ws
from m3resp.gui.session_store import SessionStore, default_data_dir
from m3resp.gui.signal_store import SignalStore

STATIC_DIR = Path(__file__).parent / "static"
"""Folder with the built interface: ``npm run build`` in ``frontend/`` writes it."""

LOCAL_HOSTS: tuple[str, ...] = ("127.0.0.1", "localhost")
"""Host names that the service answers to."""

_NOT_BUILT_PAGE = """<!DOCTYPE html>
<html lang="en">
<head><meta charset="utf-8"><title>M3Resp</title></head>
<body style="font-family: system-ui, sans-serif; margin: 3rem;">
<h1>M3Resp</h1>
<p>The service runs, but this installation has no built interface.</p>
<p>To build it, run <code>npm ci</code> and then <code>npm run build</code>
in the <code>frontend</code> folder of the M3Resp source code.</p>
</body>
</html>
"""


def create_app(
    token: str,
    *,
    static_dir: str | os.PathLike[str] = STATIC_DIR,
    allowed_hosts: Sequence[str] = LOCAL_HOSTS,
    data_dir: str | os.PathLike[str] | None = None,
    demo_signals: bool = False,
) -> FastAPI:
    """Make the FastAPI application of the M3Resp service.

    Args:
        token (str): Access key that the calls must carry (see
            :mod:`m3resp.gui.access`).
        static_dir (str | os.PathLike[str]): Folder with the built interface.
            When it holds no ``index.html``, ``/`` shows a page that tells how
            to build the interface.
        allowed_hosts (Sequence[str]): Host names that the service answers
            to. A call to any other host name gets status 400, which protects
            the service from web pages that use a false host name.
        data_dir (str | os.PathLike[str] | None): Folder for the saved
            sessions and the results of the ready-made workflows. None gives
            :func:`~m3resp.gui.session_store.default_data_dir`.
        demo_signals (bool): Put the synthetic signals of
            :mod:`m3resp.gui.demo` in the first session, to check the
            signal plots.

    Returns:
        FastAPI: The application, ready for ``uvicorn``.
    """

    app = FastAPI(
        title="M3Resp",
        version=__version__,
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
        generate_unique_id_function=_call_name,
    )
    app.state.token = token
    app.state.data_dir = Path(
        default_data_dir() if data_dir is None else data_dir
    ).expanduser()
    app.state.sessions = SessionStore(app.state.data_dir)
    app.state.signals = SignalStore()
    app.state.live = LiveHub()
    if demo_signals:
        for signal in make_demo_signals():
            app.state.signals.add(DEMO_RECORDING, signal)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=list(allowed_hosts))
    add_error_handlers(app)
    app.include_router(system.router, prefix="/api", responses=ERROR_RESPONSES)
    app.include_router(session.router, prefix="/api", responses=ERROR_RESPONSES)
    app.include_router(signals.router, prefix="/api", responses=ERROR_RESPONSES)
    app.include_router(
        workflows.capabilities_router, prefix="/api", responses=ERROR_RESPONSES
    )
    app.include_router(workflows.graph_router, prefix="/api", responses=ERROR_RESPONSES)
    app.include_router(
        workflows.templates_router, prefix="/api", responses=ERROR_RESPONSES
    )
    app.include_router(ws.router, prefix="/api")
    _add_interface(app, Path(static_dir))
    return app


def _call_name(route: APIRoute) -> str:
    """Name each call after its Python function, for example ``read_session``.

    The interface names its call functions after these names.
    """

    return route.name


def _add_interface(app: FastAPI, static_dir: Path) -> None:
    """Serve the built interface at ``/``, or a short help page without it."""

    if (static_dir / "index.html").is_file():
        app.mount("/", StaticFiles(directory=static_dir, html=True), name="interface")
        return

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    def interface_not_built() -> str:
        return _NOT_BUILT_PAGE
