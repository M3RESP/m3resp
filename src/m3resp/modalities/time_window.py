"""The part of a recording to keep when cutting it to a time window."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class TimeWindow:
    """Which samples of a recording to keep.

    The kept samples run from `start_index` up to, but not including,
    `end_index` (sample numbers in the recording as it was before cutting).
    """

    #: Start and end of the window, in seconds on the clock of the recording.
    #: None means no bound: from the first sample, or up to the last one.
    start_time: float | None
    end_time: float | None
    start_index: int
    end_index: int
    #: Number of samples in the recording before cutting.
    n_samples: int
    #: Time (s) from the recording's first sample to the first kept sample:
    #: how much later the recording starts after cutting.
    shift_seconds: float
    #: Samples per second, when the recording has one fixed rate.
    sample_frequency: float | None = None


def window_on_time_axis(
    time: np.ndarray,
    start_time: float | None,
    end_time: float | None,
    *,
    end_inclusive: bool = False,
    what: str,
    sample_frequency: float | None = None,
) -> TimeWindow:
    """Return the samples of a recording inside a time window.

    The window keeps the samples with ``start_time <= t < end_time``, or
    ``start_time <= t <= end_time`` with ``end_inclusive`` (see
    `m3resp.processing.slicing.time_slice_indices`). The times are on the
    clock of the recording.

    Args:
        time (numpy.ndarray): The time of each sample, in seconds, in
            increasing order.
        start_time (float | None): Start of the window, in seconds. None
            starts at the first sample.
        end_time (float | None): End of the window, in seconds. None ends at
            the last sample.
        end_inclusive (bool): Keep a sample at ``end_time``.
        what (str): The recording in words, for example ``"the EIT
            recording"``, used in error messages.
        sample_frequency (float | None): Samples per second, stored in the
            window.

    Returns:
        TimeWindow: The kept samples.

    Raises:
        ValueError: If the start is not before the end, or if no sample lies
            in the window.
    """

    from m3resp.processing.slicing import time_slice_indices

    time = np.asarray(time, dtype=float)
    if start_time is not None and end_time is not None and not start_time < end_time:
        msg = (
            f"Cutting {what}: the start ({start_time!r} s) must be before the "
            f"end ({end_time!r} s)."
        )
        raise ValueError(msg)
    start_index, end_index = time_slice_indices(
        time, start_time=start_time, end_time=end_time, end_inclusive=end_inclusive
    )
    if end_index <= start_index:
        span = (
            f"; its samples run from {time[0]:.3f} s to {time[-1]:.3f} s on its "
            "own clock"
            if time.size
            else ""
        )
        msg = (
            f"Cutting {what}: no sample lies between {start_time!r} s and "
            f"{end_time!r} s{span}."
        )
        raise ValueError(msg)
    return TimeWindow(
        start_time=start_time,
        end_time=end_time,
        start_index=start_index,
        end_index=end_index,
        n_samples=time.size,
        shift_seconds=float(time[start_index] - time[0]),
        sample_frequency=sample_frequency,
    )
