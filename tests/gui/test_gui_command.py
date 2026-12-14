"""The ``m3resp gui`` command."""

from __future__ import annotations

import sys

import pytest

from m3resp.__main__ import EXIT_SUCCESS, EXIT_USAGE_ERROR, main


def _run_cli(argv: list[str]) -> int:
    with pytest.raises(SystemExit) as excinfo:
        main(argv)
    code = excinfo.value.code
    assert isinstance(code, int)
    return code


def test_gui_command_starts_the_service_with_the_given_options(monkeypatch):
    pytest.importorskip("fastapi")
    from m3resp.gui import server

    calls: list[dict[str, object]] = []
    monkeypatch.setattr(server, "run", lambda **kwargs: calls.append(kwargs))

    exit_code = _run_cli(
        ["gui", "--port", "50123", "--no-browser", "--data-dir", "/tmp/m3"]
    )

    assert exit_code == EXIT_SUCCESS
    assert calls == [{"port": 50123, "open_browser": False, "data_dir": "/tmp/m3"}]


def test_gui_command_without_gui_extra_tells_how_to_install(monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "fastapi", None)
    monkeypatch.delitem(sys.modules, "m3resp.gui.server", raising=False)
    monkeypatch.delitem(sys.modules, "m3resp.gui.app", raising=False)
    monkeypatch.delitem(sys.modules, "m3resp.gui.access", raising=False)

    exit_code = _run_cli(["gui", "--no-browser"])

    assert exit_code == EXIT_USAGE_ERROR
    assert 'pip install "m3resp[gui]"' in capsys.readouterr().err
