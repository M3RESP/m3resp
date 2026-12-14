"""Shared fixtures of the web interface service tests."""

from __future__ import annotations

import pytest

TOKEN = "test-token"
TEST_HOSTS = ("127.0.0.1", "localhost", "testserver")


@pytest.fixture
def data_dir(tmp_path):
    """An empty data folder for the sessions of one test."""

    folder = tmp_path / "data"
    folder.mkdir()
    return folder


def _make_client(tmp_path, data_dir, **options):
    """Return a test client of a new service with the access key in every call."""

    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from m3resp.gui.access import TOKEN_HEADER
    from m3resp.gui.app import create_app

    app = create_app(
        TOKEN,
        static_dir=tmp_path,
        allowed_hosts=TEST_HOSTS,
        data_dir=data_dir,
        **options,
    )
    return TestClient(app, headers={TOKEN_HEADER: TOKEN})


@pytest.fixture
def client(tmp_path, data_dir):
    """A test client of the service with the access key in every call."""

    return _make_client(tmp_path, data_dir)


@pytest.fixture
def demo_client(tmp_path, data_dir):
    """A test client of a service that holds the demo signals."""

    return _make_client(tmp_path, data_dir, demo_signals=True)
