"""Core M3Resp session.

``M3Session`` loads on first use, so the small modules of this package (such
as ``m3resp.core.exceptions``) can be imported by every other module.
"""

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from m3resp.core.session import M3Session

__all__ = [
    "M3Session",
]


def __getattr__(name: str) -> Any:
    """Return ``M3Session`` from ``m3resp.core.session`` on first use."""

    if name == "M3Session":
        from m3resp.core.session import M3Session

        return M3Session
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
