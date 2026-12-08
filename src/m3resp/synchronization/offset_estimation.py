"""The time offset between two recordings made on different clocks."""

from __future__ import annotations

from dataclasses import dataclass

__all__ = [
    "SyncOffsetResult",
    "estimate_sync_offset",
]

#: Methods accepted by :func:`estimate_sync_offset`.
_METHODS = frozenset({"manual"})


@dataclass(frozen=True)
class SyncOffsetResult:
    """Result returned by :func:`estimate_sync_offset`."""

    offset_seconds: float
    method: str
    source: str


def estimate_sync_offset(
    *,
    method: str = "manual",
    manual_offset_seconds: float = 0.0,
) -> SyncOffsetResult:
    """Return the time offset between two recordings.

    Two devices that record the same subject, for example an EIT device and
    an EMG amplifier, have their own clocks. ``"manual"`` is the only method:
    you give the offset, and the function returns it with its method.
    ``M3Session.synchronize_raw_modalities`` then sets the start times.
    Check the offset with ``plot_synchronization_comparison``, which plots
    both recordings before and after the synchronization.

    The offset is the time on the reference clock at which ``t = 0`` of the
    other recording occurs. A sample at time ``t`` of the other recording is
    at time ``offset + t`` on the reference clock.

    Args:
        method (str): The method. Only ``"manual"``.
        manual_offset_seconds (float): The offset in seconds.

    Returns:
        SyncOffsetResult: The offset in seconds, the method and the source of
            the value.

    Raises:
        ValueError: If ``method`` is unknown.
    """

    if method not in _METHODS:
        msg = f"Unknown method {method!r}; expected one of {sorted(_METHODS)}"
        raise ValueError(msg)

    return SyncOffsetResult(
        offset_seconds=float(manual_offset_seconds),
        method=method,
        source="manual offset",
    )
