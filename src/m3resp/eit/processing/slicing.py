"""Cut pixel impedance, waveforms, device marks and intervals together.

The intervals are cut by `m3resp.processing.slicing.slice_intervals`.

Provenance
----------
Portions of this module are derived from eitprocessing.
Version 1.8.7, revision
6d6da6a825a08201ad01c0a7b68f4de07d4501f3 (m3resp-integration):
``datahandling/sequence.py::Sequence._sliced_copy`` and
``datahandling/intervaldata.py::IntervalData.select_by_time``.
Source: https://github.com/EIT-ALIVE/eitprocessing
Copyright (c) Netherlands eScience Center and Erasmus MC.
License: Apache License, Version 2.0. See top-level NOTICE.md.

Modified for m3resp: use Signal, EventData, IntervalData and EITFileData;
keep their descriptive fields and event identifiers; reject an empty frame
window with a ValueError.
"""

from __future__ import annotations

import copy
from dataclasses import replace

import numpy as np

from m3resp.data.event_data import EventData
from m3resp.eit.io.file_data import EITFileData
from m3resp.processing.slicing import (
    PartialInterval,
    slice_by_index,
    slice_intervals,
    time_slice_indices,
)


def slice_events(
    data: EventData, start_time: float | None, end_time: float | None
) -> EventData:
    """Keep the device marks with ``start_time <= t < end_time``.

    Args:
        data (EventData): Device marks, with times in seconds in
            increasing order.
        start_time (float | None): First time to keep, in seconds. A mark at
            this time is kept. None keeps every mark before ``end_time``.
        end_time (float | None): End of the window, in seconds. A mark at this
            time is left out. None keeps every mark from ``start_time`` on.

    Returns:
        EventData: A copy with the kept marks and their values. The
            metadata entry ``"slice"`` gives the index of the first kept
            mark and the index after the last kept mark.

    Raises:
        ValueError: If the mark times are not in increasing order or are
            not finite.
    """

    first, last = time_slice_indices(
        np.array([event.time for event in data.events]),
        start_time=start_time,
        end_time=end_time,
    )
    return replace(
        data,
        events=copy.deepcopy(data.events[first:last]),
        values=copy.deepcopy(data.values[first:last])
        if data.values is not None
        else None,
        metadata={**data.metadata, "slice": {"start_index": first, "end_index": last}},
    )


def slice_file_data(
    data: EITFileData,
    start_index: int,
    end_index: int,
    *,
    partial: PartialInterval | None = None,
) -> EITFileData:
    """Keep frames ``start_index`` up to the frame before ``end_index``.

    The waveforms are cut at the same frames as the pixel impedance. A device
    mark is kept when it lies at or after the first kept frame and before the
    first frame after the cut, so every mark belongs to the frame at or
    before it. Without a frame before the cut, the marks before the first
    frame are kept; without a frame after it, the marks after the last frame
    are kept. An interval is complete when it lies between the first and
    the last kept frame, both included; ``partial`` says what happens to an
    interval partly inside (see `m3resp.processing.slicing.interval_indices`).
    Values and times are copied; times keep their original values.

    Args:
        data (EITFileData): The recording: pixel impedance, waveforms, marks and
            intervals.
        start_index (int): Index of the first frame to keep.
        end_index (int): Index after the last frame to keep.
        partial (str | None): ``"drop"``, ``"keep"`` or ``"cut"`` for the
            intervals partly inside. None uses the choice stored with each
            ``IntervalData`` in ``metadata["partial"]``, and ``"drop"`` when
            there is none.

    Returns:
        EITFileData: The cut recording, with the same vendor, paths, frames
            per second and keys.

    Raises:
        ValueError: If no frame is kept, if a waveform has a different
            number of samples from the pixel impedance, or if the mark times are
            not in increasing order.
    """

    pixels = slice_by_index(
        data.pixel_impedance, start_index=start_index, end_index=end_index
    )
    for key, signal in data.signals.items():
        if len(signal) != len(data.pixel_impedance):
            raise ValueError(
                f"EIT waveform {key!r} has {len(signal)} samples; the pixel impedance "
                f"have {len(data.pixel_impedance)} frames."
            )
    time = data.pixel_impedance.time
    mark_start = float(time[start_index]) if start_index > 0 else None
    mark_end = float(time[end_index]) if end_index < len(time) else None
    first, last = float(pixels.time[0]), float(pixels.time[-1])
    return replace(
        data,
        pixel_impedance=pixels,
        signals={
            key: slice_by_index(value, start_index=start_index, end_index=end_index)
            for key, value in data.signals.items()
        },
        events={
            key: slice_events(value, mark_start, mark_end)
            for key, value in data.events.items()
        },
        intervals={
            key: slice_intervals(value, first, last, partial=partial)
            for key, value in data.intervals.items()
        },
    )
