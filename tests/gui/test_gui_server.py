"""Start-up helpers of ``m3resp gui``."""

from __future__ import annotations

import socket

import pytest

pytest.importorskip("fastapi")

from m3resp.gui.server import HOST, find_port, start_address


def test_find_port_returns_the_preferred_port_when_free():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind((HOST, 0))
        free_port = probe.getsockname()[1]

    assert find_port(free_port) == free_port


def test_find_port_returns_another_port_when_preferred_is_in_use():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as busy:
        busy.bind((HOST, 0))
        busy.listen()
        busy_port = busy.getsockname()[1]

        port = find_port(busy_port)

    assert port != busy_port
    assert 0 < port < 65536


def test_start_address_holds_host_port_and_token():
    assert start_address(43121, "abc") == "http://127.0.0.1:43121/?token=abc"
