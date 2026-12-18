"""Cutting one signal, or a list of intervals, to a window of samples or time.

These cut a single m3resp `Signal` or `TimeSeries`, or the intervals of an
`IntervalData` or a list of breaths, and return a shorter copy; the data
passed in is not changed.

To cut a whole loaded recording in a session instead, use
`M3Session.slice_emg`, `slice_eit` or `slice_ventilator`.

Provenance
----------
Portions of this module are derived from eitprocessing.
Source: https://github.com/EIT-ALIVE/eitprocessing
Revision: m3resp-integration (6d6da6a825a08201ad01c0a7b68f4de07d4501f3),
version 1.8.7. Original: datahandling/mixins/slicing.py::SelectByTime.select_by_time.
Copyright (c) Netherlands eScience Center and Erasmus MC.
License: Apache License, Version 2.0. See top-level NOTICE.md.
Modified for m3resp: return sample bounds separately, validate finite times,
slice native TimeSeries and Signal objects, and use one window rule
(``start <= t < end``) for every sample rate and one choice for intervals
partly inside a window.
"""

from __future__ import annotations

import copy
import dataclasses
from collections.abc import Sequence
from typing import Any, Literal, get_args

import numpy as np

from m3resp.data.event_data import IntervalData
from m3resp.data.events import Interval
from m3resp.data.timeseries import TimeSeries

#: What a cut does with an interval that lies partly inside the window:
#: ``"drop"`` leaves it out, ``"keep"`` keeps the whole interval, and
#: ``"cut"`` keeps the part inside the window.
PartialInterval = Literal["drop", "keep", "cut"]
PARTIAL_INTERVAL_CHOICES: tuple[str, ...] = get_args(PartialInterval)

#: The clock of the times of a cut: ``"own"`` is the clock of the recording
#: (the time values of its samples, for example the time of day in a Draeger
#: file), ``"shared"`` is the shared clock of the session after the
#: synchronization (see `m3resp.synchronization.clock`).
SliceClock = Literal["own", "shared"]
SLICE_CLOCKS: tuple[str, ...] = get_args(SliceClock)


def time_slice_indices(
    time: np.ndarray,
    *,
    start_time: float | None = None,
    end_time: float | None = None,
    end_inclusive: bool = False,
) -> tuple[int, int]:
    """Return the first sample and the sample after the last one in a window.

    A window keeps the samples with ``start_time <= t < end_time``. With
    ``end_inclusive=True`` it keeps the samples with
    ``start_time <= t <= end_time``. The same rule holds for every sample
    rate, so two windows that meet (the end of one is the start of the next)
    share no sample and miss no sample.

    A sample time that differs from a bound by less than one millionth of the
    median sample interval counts as equal to the bound, so a time computed
    as ``index / fs`` is not lost to a rounding error.

    Args:
        time (numpy.ndarray): Sample times in seconds, in increasing order.
        start_time (float | None): Start of the window, in seconds. None
            starts at the first sample.
        end_time (float | None): End of the window, in seconds. None ends at
            the last sample.
        end_inclusive (bool): Keep a sample at ``end_time``.

    Returns:
        tuple[int, int]: The index of the first kept sample and the index
            after the last kept sample. A window without samples gives two
            equal indices.

    Raises:
        ValueError: If ``time`` is not a one-dimensional array of finite
            values in increasing order, or if a bound is not finite.
    """

    time = np.asarray(time)
    if time.ndim != 1 or not np.all(np.isfinite(time)) or np.any(time[1:] < time[:-1]):
        raise ValueError(
            "Slicing by time needs a sorted, finite, one-dimensional time axis."
        )
    if any(
        value is not None and not np.isfinite(value) for value in (start_time, end_time)
    ):
        raise ValueError("Slicing bounds must be finite times in seconds or None.")
    if not len(time):
        return 0, 0
    tolerance = 1e-6 * float(np.median(np.diff(time))) if len(time) > 1 else 0.0
    first = (
        0
        if start_time is None
        else int(np.searchsorted(time, start_time - tolerance, side="left"))
    )
    if end_time is None:
        last = len(time)
    elif end_inclusive:
        last = int(np.searchsorted(time, end_time + tolerance, side="right"))
    else:
        last = int(np.searchsorted(time, end_time - tolerance, side="left"))
    return first, max(first, last)


def slice_by_index(
    data: Any, *, start_index: int, end_index: int, allow_empty: bool = False
) -> Any:
    """Keep samples `start_index` up to (not including) `end_index` of a signal.

    Args:
        data (Any): A ``Signal`` or ``TimeSeries``.
        start_index (int): Index of the first kept sample.
        end_index (int): Index after the last kept sample.
        allow_empty (bool): If True, a window without samples gives an empty
            signal.

    Returns:
        Any: A copy of ``data`` with the kept values and times (copied).

    Raises:
        TypeError: If ``data`` is not a ``TimeSeries``.
        ValueError: If the window keeps no samples and ``allow_empty`` is
            False.
    """

    return _slice_time_series(
        _as_time_series(data), slice(start_index, end_index), allow_empty=allow_empty
    )


def slice_by_time(
    data: Any,
    *,
    start_time: float | None,
    end_time: float | None,
    end_inclusive: bool = False,
    allow_empty: bool = False,
) -> Any:
    """Keep the samples of a signal inside a time window.

    The window keeps the samples with ``start_time <= t < end_time``, or
    ``start_time <= t <= end_time`` with ``end_inclusive=True`` (see
    ``time_slice_indices``). Times are the time values of the signal, in
    seconds.

    Args:
        data (Any): A ``Signal`` or ``TimeSeries``.
        start_time (float | None): Start of the window, in seconds. None
            starts at the first sample.
        end_time (float | None): End of the window, in seconds. None ends at
            the last sample.
        end_inclusive (bool): Keep a sample at ``end_time``.
        allow_empty (bool): If True, a window without samples gives an empty
            signal.

    Returns:
        Any: A copy of ``data`` with the kept values and times (copied).

    Raises:
        TypeError: If ``data`` is not a ``Signal`` or ``TimeSeries``.
        ValueError: If the window keeps no samples and ``allow_empty`` is
            False.
    """

    series = _as_time_series(data)
    start_index, end_index = time_slice_indices(
        series.time,
        start_time=start_time,
        end_time=end_time,
        end_inclusive=end_inclusive,
    )
    return _slice_time_series(
        series, slice(start_index, end_index), allow_empty=allow_empty
    )


def slice_signal_by_mode(
    data: Any,
    *,
    start: float,
    end: float,
    slicing_mode: Literal["index", "time"],
) -> Any:
    """Slice a signal by sample index or time selector."""

    if slicing_mode == "index":
        return slice_by_index(data, start_index=int(start), end_index=int(end))
    if slicing_mode == "time":
        return slice_by_time(data, start_time=float(start), end_time=float(end))
    msg = "slicing_mode must be 'index' or 'time'."
    raise ValueError(msg)


def _as_time_series(data: Any) -> TimeSeries:
    """Return ``data``, or raise TypeError when it is not a ``TimeSeries``."""

    if not isinstance(data, TimeSeries):
        raise TypeError(
            f"Slicing needs an m3resp Signal or TimeSeries, got {type(data).__name__}."
        )
    return data


def _slice_time_series(
    data: TimeSeries, kept: slice, *, allow_empty: bool = False
) -> TimeSeries:
    """A copy of `data` holding only the samples in `kept`, values and time
    axis cut together. Every other field (unit, modality, channel, ...) is
    kept, and the kept sample range is noted in the metadata.
    """

    start_index, end_index, _ = kept.indices(len(data.time))
    if end_index <= start_index and not allow_empty:
        msg = (
            f"Slicing {data.name or type(data).__name__!r} keeps no samples "
            f"(samples {start_index} to {end_index} of {len(data.time)})."
        )
        raise ValueError(msg)
    metadata = dict(data.metadata)
    offset = data.metadata.get("sample_offset", 0)
    metadata["sample_offset"] = offset + start_index
    metadata["slice"] = {"start_index": start_index, "end_index": end_index}
    return dataclasses.replace(
        data,
        values=np.copy(data.values[start_index:end_index]),
        time=np.copy(data.time[start_index:end_index]),
        metadata=metadata,
    )


def interval_indices(
    intervals: Sequence[Interval],
    start_time: float | None,
    end_time: float | None,
    *,
    partial: PartialInterval = "drop",
) -> list[int]:
    """Return the indices of the intervals that a time window keeps.

    A complete interval lies inside the window: ``start_time <= start`` and
    ``end <= end_time``. An interval may end exactly at ``end_time``, so the
    last breath of a window keeps its end. An interval lies partly inside
    when it overlaps the window without being complete; ``partial`` says
    whether it is kept.

    Args:
        intervals (Sequence[Interval]): The intervals, for example breaths,
            with times in seconds.
        start_time (float | None): Start of the window, in seconds. None
            means no start.
        end_time (float | None): End of the window, in seconds. None means
            no end.
        partial (str): ``"drop"`` keeps only complete intervals; ``"keep"``
            and ``"cut"`` also keep the intervals partly inside.

    Returns:
        list[int]: The indices of the kept intervals, in increasing order.

    Raises:
        ValueError: If ``partial`` is not one of ``"drop"``, ``"keep"`` and
            ``"cut"``.
    """

    _check_partial(partial)
    low = -np.inf if start_time is None else float(start_time)
    high = np.inf if end_time is None else float(end_time)
    if partial == "drop":
        return [
            i
            for i, item in enumerate(intervals)
            if item.start_time >= low and item.end_time <= high
        ]
    # An interval of zero length counts as overlapping when it lies inside.
    return [
        i
        for i, item in enumerate(intervals)
        if (item.start_time < high and item.end_time > low)
        or low <= item.start_time == item.end_time <= high
    ]


def slice_interval_list[IntervalType: Interval](
    intervals: Sequence[IntervalType],
    start_time: float | None,
    end_time: float | None,
    *,
    partial: PartialInterval = "drop",
) -> list[IntervalType]:
    """Keep the intervals of a list, for example breaths, inside a time window.

    The intervals are chosen by ``interval_indices``. With ``partial="cut"``,
    an interval partly inside the window gets the window edge as its start or
    end; its other times (for example the peak of a breath) and its
    identifier stay the same.

    Args:
        intervals (Sequence[Interval]): The intervals, with times in seconds.
        start_time (float | None): Start of the window, in seconds. None
            means no start.
        end_time (float | None): End of the window, in seconds. None means
            no end.
        partial (str): ``"drop"``, ``"keep"`` or ``"cut"``, see
            ``interval_indices``.

    Returns:
        list[Interval]: Copies of the kept intervals, in their order.
    """

    return [
        _cut_interval(intervals[i], start_time, end_time, partial)
        for i in interval_indices(intervals, start_time, end_time, partial=partial)
    ]


def slice_intervals(
    data: IntervalData,
    start_time: float | None,
    end_time: float | None,
    *,
    partial: PartialInterval | None = None,
) -> IntervalData:
    """Keep the intervals of an ``IntervalData`` inside a time window.

    The intervals and their values are chosen by ``interval_indices``.
    ``partial=None`` uses the choice stored with the data in
    ``metadata["partial"]``, and ``"drop"`` when there is none: a list of
    ventilator settings can keep the part of a setting inside the window,
    while breaths keep only complete breaths.

    Args:
        data (IntervalData): The intervals and their values.
        start_time (float | None): Start of the window, in seconds. None
            means no start.
        end_time (float | None): End of the window, in seconds. None means
            no end.
        partial (str | None): ``"drop"``, ``"keep"`` or ``"cut"``, see
            ``interval_indices``. None uses ``metadata["partial"]``.

    Returns:
        IntervalData: A copy with the kept intervals and their values.
    """

    rule: PartialInterval = (
        data.metadata.get("partial", "drop") if partial is None else partial
    )
    indices = interval_indices(data.intervals, start_time, end_time, partial=rule)
    items = [
        _cut_interval(data.intervals[i], start_time, end_time, rule) for i in indices
    ]
    values: np.ndarray | list[Any] | tuple[Any, ...] | None = None
    if isinstance(data.values, np.ndarray):
        values = np.copy(data.values[indices])
    elif data.values is not None:
        selected = [copy.deepcopy(data.values[i]) for i in indices]
        values = tuple(selected) if isinstance(data.values, tuple) else selected
    return dataclasses.replace(data, intervals=items, values=values)


def _check_partial(partial: str) -> None:
    """Raise ValueError when ``partial`` is not a known choice."""

    if partial not in PARTIAL_INTERVAL_CHOICES:
        choices = ", ".join(repr(choice) for choice in PARTIAL_INTERVAL_CHOICES)
        raise ValueError(f"partial must be one of {choices}; got {partial!r}.")


def _cut_interval[IntervalType: Interval](
    item: IntervalType,
    start_time: float | None,
    end_time: float | None,
    partial: str,
) -> IntervalType:
    """A copy of ``item``; with ``partial="cut"`` its times stay inside the window."""

    kept = copy.deepcopy(item)
    if partial != "cut":
        return kept
    start = kept.start_time if start_time is None else max(kept.start_time, start_time)
    end = kept.end_time if end_time is None else min(kept.end_time, end_time)
    return dataclasses.replace(kept, start_time=start, end_time=end)
