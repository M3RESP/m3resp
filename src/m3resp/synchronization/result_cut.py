"""Cut the results of a whole session to the window of a sequence.

``M3Session.cut_sequence(sequence, keep_results=True)`` uses this to give a
part the results of the whole recording inside its window: the filtered
signals, the values per breath and the breaths. The filters and the breath
detection then ran once, over the whole recording.

The window keeps the samples with ``start <= t < end``. Values per breath
(``IntervalData``) follow the choice for a breath that lies partly inside the
window that is stored with them (``metadata["partial"]``, ``"drop"`` when
there is none). The breaths and other intervals in ``session.events`` keep
only those completely inside the window, and point events those with
``start <= t < end``. The sample positions of the kept items (``start_index``,
``end_index``, ``extremum_index`` and ``sample_index``) are moved so that
they count from the first sample of the cut signal they name.
"""

from __future__ import annotations

import copy
import dataclasses
import warnings
from collections.abc import Iterable, Sequence
from typing import TYPE_CHECKING, Any

from m3resp.data import IntervalData, Signal
from m3resp.data.events import Event, Interval, reuse_matching_breaths
from m3resp.processing.slicing import (
    slice_by_time,
    slice_interval_list,
    slice_intervals,
    time_slice_indices,
)

if TYPE_CHECKING:
    from m3resp.core.session import M3Session

#: The fields of an interval or an event that count samples of a signal.
_INDEX_FIELDS = ("start_index", "end_index", "extremum_index", "sample_index")


def cut_results(
    source: M3Session,
    target: M3Session,
    window: tuple[float, float],
    *,
    clock: str,
    modalities: Sequence[str],
) -> dict[str, list[str]]:
    """Add the results of `source` inside a time window to `target`.

    The window is placed on the clock of `target`: the part has the start
    times of the sequence, and its recordings are already cut with them, so
    the results and the recordings of the part cover the same samples.
    Parameter results, quality flags and linked breaths are not cut, and
    results without a modality are left out.

    Args:
        source (M3Session): The whole session, with its results.
        target (M3Session): The part that gets the cut results, with its
            recordings already cut to the window.
        window (tuple[float, float]): Start and end of the window, in
            seconds.
        clock (str): ``"shared"`` when the window is on the shared clock of
            the session, ``"own"`` when it is on the clock of the one
            recording of a sequence with one modality.
        modalities (Sequence[str]): The modalities of the sequence. Results
            of other modalities are left out.

    Returns:
        dict[str, list[str]]: The names of the kept results, under
            ``"signals"``, ``"interval_data"``, ``"events"`` and
            ``"pixel_masks"``.

    Warns:
        UserWarning: When a kept breath or event counts its samples in a
            signal that is not in the part; its sample positions stay as
            they are.
    """

    start, end = window

    def own_window(item: Any) -> tuple[float, float]:
        shift = 0.0 if clock == "own" else target.clock.signal_clock_shift(item)
        return start - shift, end - shift

    def chosen(item: Any) -> bool:
        return getattr(item, "modality", None) in modalities

    kept: dict[str, list[str]] = {
        "signals": [],
        "interval_data": [],
        "events": [],
        "pixel_masks": [],
    }
    removed_samples: dict[str, int] = {}
    for signal in filter(chosen, source.signals):
        own_start, own_end = own_window(signal)
        first, last = time_slice_indices(
            signal.time, start_time=own_start, end_time=own_end
        )
        if first == last:
            continue
        target.signals.add(
            slice_by_time(signal, start_time=own_start, end_time=own_end)
        )
        if signal.name is not None:
            removed_samples[signal.name] = first
        kept["signals"].append(str(signal.name))

    unknown: set[str] = set()
    for data in filter(chosen, source.interval_data):
        cut = slice_intervals(data, *own_window(data))
        target.interval_data.add(
            dataclasses.replace(
                cut, intervals=_move_indices(cut.intervals, removed_samples, unknown)
            )
        )
        kept["interval_data"].append(data.name)

    stored = [item for data in target.interval_data for item in data.intervals]
    for name, items in source.events.items():
        chosen_items = [item for item in items if chosen(item)]
        if not chosen_items:
            continue
        cut_items = [
            kept_item
            for item in chosen_items
            for kept_item in _cut_events([item], own_window(item))
        ]
        moved = _move_indices(cut_items, removed_samples, unknown)
        target.events[name] = reuse_matching_breaths(moved, stored)
        kept["events"].append(name)

    if "eit" in modalities:
        for mask in source.pixel_masks:
            target.pixel_masks.add(copy.deepcopy(mask))
            kept["pixel_masks"].append(mask.name)

    if unknown:
        warnings.warn(
            "cut_sequence(keep_results=True): the sample positions of some "
            "breaths or events count samples of signals that are not in the "
            f"part ({', '.join(sorted(unknown))}), so they still count from "
            "the start of the whole recording. Their times are correct.",
            UserWarning,
            stacklevel=3,
        )
    return kept


def _cut_events(items: Sequence[Any], window: tuple[float, float]) -> list[Any]:
    """Keep the events or intervals of one list inside a window.

    Args:
        items (Sequence[Any]): Intervals (for example breaths) or point
            events of one modality, with times in seconds.
        window (tuple[float, float]): Start and end on their clock, in
            seconds.

    Returns:
        list[Any]: Copies of the kept items: intervals completely inside the
            window, and events with ``start <= t < end``.
    """

    start, end = window
    if all(isinstance(item, Interval) for item in items):
        return slice_interval_list(items, start, end, partial="drop")
    return [
        copy.deepcopy(item)
        for item in items
        if isinstance(item, Event) and start <= item.time < end
    ]


def _move_indices(
    items: Iterable[Any], removed_samples: dict[str, int], unknown: set[str]
) -> list[Any]:
    """Count the sample positions of items from the first sample of the cut signal.

    Args:
        items (Iterable[Any]): Intervals or events.
        removed_samples (dict[str, int]): For each cut signal, the number of
            samples removed before the window.
        unknown (set[str]): Gets the names of the signals that items count
            samples in but that are not in ``removed_samples``.

    Returns:
        list[Any]: The items, with moved sample positions.
    """

    moved = []
    for item in items:
        fields = {
            name: getattr(item, name)
            for name in _INDEX_FIELDS
            if getattr(item, name, None) is not None
        }
        name = getattr(item, "signal_name", None)
        if not fields:
            moved.append(item)
        elif name in removed_samples:
            shift = removed_samples[name]
            moved.append(
                dataclasses.replace(
                    item, **{key: value - shift for key, value in fields.items()}
                )
            )
        else:
            unknown.add(str(name))
            moved.append(item)
    return moved


def cut_interval_result(
    data: IntervalData, signal: Signal, start: float, end: float
) -> IntervalData:
    """Select intervals on the signal clock in seconds and move sample indices."""
    if data.modality and data.modality != signal.modality:
        raise ValueError("Intervals and reference signal must use the same modality.")
    first, last = time_slice_indices(signal.time, start_time=start, end_time=end)
    if first == last:
        raise ValueError("The selected window contains no reference samples.")
    cut = slice_intervals(data, start, end)
    unknown: set[str] = set()
    moved = _move_indices(
        cut.intervals, {signal.name: first} if signal.name else {}, unknown
    )
    if unknown:
        raise ValueError(
            f"Select the original reference signal for indices of {sorted(unknown)}."
        )
    if data.metadata.get("partial") == "cut":
        # A clipped interval ends at the exclusive edge of the selected samples.
        for i, item in enumerate(moved):
            if item.start_index is not None and item.start_time == start:
                item = dataclasses.replace(item, start_index=0)
            if item.end_index is not None and item.end_time == end:
                item = dataclasses.replace(item, end_index=last - first)
            moved[i] = item
    return dataclasses.replace(cut, intervals=moved)
