"""Quality flags from the data of the EIT file."""

from __future__ import annotations

from typing import TYPE_CHECKING

from m3resp.data import QualityFlag
from m3resp.eit.io.file_data import TIMING_ERROR_CATEGORY

if TYPE_CHECKING:
    from collections.abc import Mapping

    from m3resp.data import EventData

#: The name of the quality flag for the frames with a timing error.
TIMING_ERRORS_FLAG = "no_timing_errors"


def timing_error_flag(events: Mapping[str, EventData]) -> QualityFlag | None:
    """Return a quality flag that fails when frames of the EIT file have a timing error.

    The EIT device marks a frame with a timing error when it did not record the
    frame at the expected time. The reader keeps these frames as an
    ``EventData`` with category ``"timing_error"`` (Draeger files only).

    Args:
        events (Mapping[str, EventData]): The marks of the recording, for
            example ``session.eit.events``.

    Returns:
        QualityFlag | None: ``"no_timing_errors"``, a warning that passes when
            no frame has a timing error. ``value`` is the number of frames
            with a timing error, ``threshold`` is 0, and
            ``metadata["times"]`` holds their times in seconds. None when the
            file stores no timing errors (Sentec and Timpel files).
    """

    lists = [
        marks for marks in events.values() if marks.category == TIMING_ERROR_CATEGORY
    ]
    if not lists:
        return None
    times = [float(event.time) for marks in lists for event in marks.events]
    count = len(times)
    if count == 0:
        message = "No frame has a timing error."
    else:
        message = (
            f"{count} frame{'s' if count > 1 else ''} "
            f"{'have' if count > 1 else 'has'} a timing error, the first at "
            f"{min(times):.6g} s."
        )
    return QualityFlag(
        name=TIMING_ERRORS_FLAG,
        passed=count == 0,
        severity="warning",
        modality="eit",
        message=message,
        value=float(count),
        threshold=0.0,
        metadata={"times": times},
    )
