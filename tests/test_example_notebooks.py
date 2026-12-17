"""The example notebooks in ``notebooks/examples`` run without an error.

Each notebook runs in a new Jupyter kernel, from its own folder (as Jupyter
runs it), with the m3resp that the tests import. The test only checks that
every code cell runs; it does not compare the outputs with the saved ones.

``%matplotlib widget`` needs a browser, so the test runs ``%matplotlib inline``
in its place. The notebook of the synthetic data generators is left out: it
needs ``resurfemg``.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from queue import Empty

import pytest

import m3resp

pytest.importorskip("ipykernel")
from jupyter_client.manager import KernelManager

pytestmark = [
    pytest.mark.emg,
    pytest.mark.eit,
    pytest.mark.ventilator,
]

REPO_ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS_DIR = REPO_ROOT / "notebooks" / "examples"

NOTEBOOKS = [
    "emg_full_preprocessing.ipynb",
    "m3resp_emg_notebook.ipynb",
    "multimodal.ipynb",
    "multimodal_full.ipynb",
]

#: Seconds one cell may take.
CELL_TIMEOUT = 600

_ANSI_ESCAPE = re.compile(r"\x1b\[[0-9;]*m")
_WIDGET_BACKEND = re.compile(r"^(\s*)%matplotlib\s+widget\s*$", re.MULTILINE)


def _code_cells(path: Path) -> list[str]:
    notebook = json.loads(path.read_text(encoding="utf-8"))
    return [
        _WIDGET_BACKEND.sub(r"\1%matplotlib inline", "".join(cell["source"]))
        for cell in notebook["cells"]
        if cell["cell_type"] == "code"
    ]


def _kernel_env() -> dict[str, str]:
    """The environment of the kernel: the m3resp of the tests, no display."""
    env = dict(os.environ)
    src = str(Path(m3resp.__file__).resolve().parents[1])
    env["PYTHONPATH"] = os.pathsep.join(
        part for part in (src, env.get("PYTHONPATH")) if part
    )
    env["MPLBACKEND"] = "Agg"
    return env


def _run_cell(client, code: str) -> dict | None:
    """Run one cell; return the error message content, or None."""
    msg_id = client.execute(code)
    error = None
    while True:
        try:
            msg = client.get_iopub_msg(timeout=CELL_TIMEOUT)
        except Empty:
            return {
                "ename": "Timeout",
                "evalue": f"the cell ran longer than {CELL_TIMEOUT} s",
                "traceback": [],
            }
        if msg["parent_header"].get("msg_id") != msg_id:
            continue
        if msg["msg_type"] == "error":
            error = msg["content"]
        elif (
            msg["msg_type"] == "status" and msg["content"]["execution_state"] == "idle"
        ):
            return error


@pytest.mark.parametrize("name", NOTEBOOKS)
def test_example_notebook_runs(name: str) -> None:
    path = NOTEBOOKS_DIR / name
    cells = _code_cells(path)
    assert cells, f"{name} has no code cells"

    manager = KernelManager(kernel_name="python3")
    manager.start_kernel(cwd=str(path.parent), env=_kernel_env())
    client = manager.client()
    client.start_channels()
    try:
        client.wait_for_ready(timeout=120)
        for number, code in enumerate(cells, start=1):
            if not code.strip():
                continue
            error = _run_cell(client, code)
            if error is not None:
                traceback = _ANSI_ESCAPE.sub("", "\n".join(error["traceback"]))
                pytest.fail(
                    f"{name}, code cell {number} of {len(cells)}: "
                    f"{error['ename']}: {error['evalue']}\n\n"
                    f"--- cell ---\n{code}\n\n--- traceback ---\n{traceback}",
                    pytrace=False,
                )
    finally:
        client.stop_channels()
        manager.shutdown_kernel(now=True)
