"""Calls about the service itself."""

from __future__ import annotations

from fastapi import APIRouter

from m3resp import __version__
from m3resp.gui.models import HealthResponse

router = APIRouter(tags=["system"])


@router.get("/health")
def health() -> HealthResponse:
    """Tell that the service runs, and its version.

    This call needs no access key: the launcher calls it to know when the
    service is ready. It returns no session data.

    Returns:
        HealthResponse: Status ``"ok"`` and the ``m3resp`` version.
    """

    return HealthResponse(status="ok", version=__version__)
