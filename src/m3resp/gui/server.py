"""Start the M3Resp service and open the interface in the web browser.

``m3resp gui`` calls :func:`run`.
"""

from __future__ import annotations

import os
import socket
import threading
import time
import webbrowser
from pathlib import Path

import uvicorn
from loguru import logger

from m3resp.gui.access import new_token
from m3resp.gui.app import create_app
from m3resp.gui.demo import DEMO_ENV_VAR
from m3resp.gui.session_store import default_data_dir

HOST = "127.0.0.1"
"""The service listens on this computer only."""

DEFAULT_PORT = 43121
"""Port of the service. :func:`find_port` takes a free port when it is in use."""


def find_port(preferred: int = DEFAULT_PORT, host: str = HOST) -> int:
    """Return ``preferred`` when it is free, else a free port that the system gives.

    Args:
        preferred (int): The port to try first.
        host (str): The address to try the port on.

    Returns:
        int: A port number that was free at the time of the check.
    """

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        try:
            probe.bind((host, preferred))
        except OSError:
            probe.bind((host, 0))
        return int(probe.getsockname()[1])


def start_address(port: int, token: str, host: str = HOST) -> str:
    """Return the address that opens the interface with its access key.

    Args:
        port (int): Port of the service.
        token (str): Access key of this start of the service.
        host (str): Address of the service.

    Returns:
        str: For example ``http://127.0.0.1:43121/?token=...``.
    """

    return f"http://{host}:{port}/?token={token}"


def run(
    port: int = DEFAULT_PORT,
    open_browser: bool = True,
    data_dir: str | os.PathLike[str] | None = None,
) -> None:
    """Start the service and keep it running until Ctrl+C.

    Args:
        port (int): Port to try first; a free port is taken when it is in use.
        open_browser (bool): Open the interface in the default web browser
            when the service is ready.
        data_dir (str | os.PathLike[str] | None): Folder for the saved
            sessions and the log file. None gives ``~/M3Resp``.

    With the environment variable ``M3RESP_GUI_DEMO=1``, the first session
    holds the synthetic signals of :mod:`m3resp.gui.demo`.
    """

    data_folder = (
        default_data_dir() if data_dir is None else Path(data_dir).expanduser()
    )
    log_file = data_folder / "logs" / "m3resp_gui.log"
    logger.add(log_file, level="INFO", rotation="10 MB", retention=5, encoding="utf-8")

    token = new_token()
    port = find_port(port)
    address = start_address(port, token)
    server = uvicorn.Server(
        uvicorn.Config(
            create_app(
                token,
                data_dir=data_folder,
                demo_signals=os.environ.get(DEMO_ENV_VAR) == "1",
            ),
            host=HOST,
            port=port,
            log_level="warning",
        )
    )

    print(f"M3Resp runs at {address}", flush=True)
    print(f"Log file: {log_file}", flush=True)
    print("Press Ctrl+C to stop.", flush=True)
    if open_browser:
        threading.Thread(
            target=_open_when_ready, args=(server, address), daemon=True
        ).start()
    server.run()


def _open_when_ready(
    server: uvicorn.Server, address: str, timeout: float = 15.0
) -> None:
    """Open ``address`` in the web browser as soon as ``server`` accepts calls."""

    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if server.started:
            webbrowser.open(address)
            return
        time.sleep(0.1)
