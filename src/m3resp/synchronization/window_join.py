"""Join the results of the windows of one sequence.

A sequence can hold several time windows, for example two periods with the
same PEEP, or one period with a cough left out. `M3Session.cut_windows`
gives one session for each window, and each window is processed on its own,
so no filter, baseline or breath detection runs across the time between two
windows. The functions here join the results of these window sessions:

- breaths and other events, values per breath (``IntervalData``) and values
  per event (``EventData``) are put one after the other, in window order;
- a ``ParameterResult`` with one value per breath (a 1-D array) gets the
  values of all windows; other parameter results, quality flags, linked
  breaths and pixel masks are kept once for each window;
- signals are put one after the other with a gap in the time axis. Use them
  for plots only: a filter or a rate estimate on a joined signal treats the
  gap as one step in the data;
- the processing history and the provenance of each window are added in
  window order, with the window number in the ``parameters`` of each entry.

Every joined item has the number of its window (1 for the first window) in
``metadata["window"]``. A joined signal or array has the window numbers in
``metadata["windows"]`` and the number of samples or values of each window in
``metadata["window_lengths"]``. A mean or median of joined values uses all
breaths of all windows.

All times stay on the clock they had in the window sessions. The window
sessions come from one session, so each recording has the same clock in all
of them.
"""

from __future__ import annotations

import copy
import dataclasses
import itertools
from collections.abc import Iterable, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from m3resp.data.event_data import EventData, IntervalData
from m3resp.data.events import Event, Interval
from m3resp.data.parameters import ParameterResult
from m3resp.data.timeseries import TimeSeries

if TYPE_CHECKING:
    from m3resp.core.session import M3Session

#: The metadata key that holds the window number of a joined item.
WINDOW_KEY = "window"


def window_numbers(sessions: Sequence[M3Session]) -> list[int]:
    """Return the window number of each window session.

    Args:
        sessions (Sequence[M3Session]): Sessions from `M3Session.cut_windows`.

    Returns:
        list[int]: ``parameters["sequence_window"]["window"]`` of each
            session; the position in the list (from 1) for a session without
            it.
    """

    return [
        int((session.parameters.get("sequence_window") or {}).get("window", position))
        for position, session in enumerate(sessions, start=1)
    ]


def join_window_sessions(
    sessions: Sequence[M3Session], *, into: M3Session | None = None
) -> M3Session:
    """Join the results of the window sessions of one sequence.

    Args:
        sessions (Sequence[M3Session]): The processed window sessions, in
            window order, for example from `M3Session.cut_windows`.
        into (M3Session | None): The session that gets the joined results.
            None makes a new session with the loaders and the changed default
            settings of the first window session. The joined results are
            added to the results it already holds; joined events replace
            the events of the same name in ``into.events``.

    Returns:
        M3Session: The session with the joined results. It holds no
            recordings. ``parameters["windows"]`` holds, for each window,
            ``parameters["sequence_window"]`` of the window session and its
            ``parameters``.

    Raises:
        ValueError: If ``sessions`` is empty.
    """

    from m3resp.core.session import M3Session

    if not sessions:
        msg = "join_window_sessions needs one or more window sessions."
        raise ValueError(msg)
    numbers = window_numbers(sessions)
    first = sessions[0]
    target = into or M3Session(
        emg_adapter=first.emg_adapter,
        metadata=copy.deepcopy(first.metadata),
        allow_overwrite=first.allow_overwrite,
        ventilator_adapter=first.ventilator_adapter,
        eit_loader=first.eit_loader,
        defaults=first.defaults,
    )
    copies = [
        _labelled_copy(session, number)
        for session, number in zip(sessions, numbers, strict=True)
    ]

    for name in _ordered_union(item["events"] for item in copies):
        present = [item for item in copies if name in item["events"]]
        target.events[name] = _join_copies(
            [item["events"][name] for item in present],
            [item["number"] for item in present],
        )
    for joined in _join_grouped(copies, "interval_data", _timed_key):
        target.interval_data.add(joined)
    for joined in _join_grouped(copies, "parameter_results", _parameter_key):
        target.parameter_results.add(joined)
    for joined in _join_signals(sessions, numbers):
        target.signals.add(joined)
    for item in copies:
        for flag in item["quality"]:
            target.quality.add(flag)
        target.linked_breaths.extend(item["linked_breaths"])
        target.pixel_masks.items.extend(item["pixel_masks"])
    for session, number in zip(sessions, numbers, strict=True):
        _add_history(target, session, number)

    if not target.clock.start_times:
        target.clock.start_times.update(first.clock.start_times)
        target.clock.sync_methods.update(first.clock.sync_methods)
    target.parameters["windows"] = [
        {
            **(session.parameters.get("sequence_window") or {WINDOW_KEY: number}),
            "parameters": session.parameters,
        }
        for session, number in zip(sessions, numbers, strict=True)
    ]
    target._record("join_windows", parameters={"windows": numbers})
    return target


def join_window_values(values: Sequence[Any], numbers: Sequence[int]) -> Any:
    """Join one result of several windows.

    Args:
        values (Sequence[Any]): The result of each window, in window order.
        numbers (Sequence[int]): The window number of each value.

    Returns:
        Any: A list of events (``Event``, ``Interval``, ``BreathEvent``) put
            one after the other; one ``IntervalData``, ``EventData``,
            ``Signal`` or per-breath ``ParameterResult`` (a 1-D array) with
            the values of all windows; for lists of signals of the same
            length, a list of joined signals; a ``pandas.DataFrame`` with the rows of
            all windows and a ``window`` column. Any other result gives a
            list with the result of each window. Joined items are copies with
            the window number in ``metadata["window"]``.

    Raises:
        ValueError: If ``values`` and ``numbers`` differ in length.
    """

    if len(values) != len(numbers):
        msg = (
            f"join_window_values got {len(values)} values and "
            f"{len(numbers)} window numbers."
        )
        raise ValueError(msg)
    copies = []
    for value, number in zip(values, numbers, strict=True):
        if isinstance(value, pd.DataFrame | TimeSeries) or _is_signal_lists([value]):
            copies.append(value)
            continue
        value_copy = copy.deepcopy(value)
        _label_tree(value_copy, number)
        copies.append(value_copy)
    return _join_copies(copies, list(numbers))


# ------------------------------------------------------------------ helpers


def _join_copies(values: list[Any], numbers: list[int]) -> Any:
    """Join labelled copies of one result of several windows (see `join_window_values`)."""

    if not values:
        return []
    if all(_is_event_list(value) for value in values):
        return [item for value in values for item in value]
    if _is_signal_lists(values):
        joined_lists = [
            _join_series(list(signals), numbers)
            for signals in zip(*values, strict=True)
        ]
        if all(item is not None for item in joined_lists):
            return joined_lists
    if all(isinstance(value, IntervalData | EventData) for value in values):
        if len({_timed_key(value) for value in values}) == 1:
            return _join_timed(values, numbers)
    elif all(isinstance(value, TimeSeries) for value in values):
        joined = _join_series(values, numbers)
        if joined is not None:
            return joined
    elif all(isinstance(value, ParameterResult) for value in values):
        if len({_parameter_key(value) for value in values}) == 1 and _per_breath(
            values
        ):
            return _join_parameters(values, numbers)
    elif all(isinstance(value, pd.DataFrame) for value in values):
        frames = [
            value.assign(**{WINDOW_KEY: number})
            for value, number in zip(values, numbers, strict=True)
        ]
        return pd.concat(frames, ignore_index=True)
    return [
        _labelled(value, number) for value, number in zip(values, numbers, strict=True)
    ]


def _add_history(target: M3Session, session: M3Session, number: int) -> None:
    """Add the processing history and provenance of one window session to ``target``.

    Each copied entry has the window number in its ``parameters``. The
    provenance entries also go to the data-model recorder of ``target``.
    """

    for step in session.processing_history:
        entry = copy.deepcopy(step)
        entry.parameters = {**entry.parameters, WINDOW_KEY: number}
        target.processing_history.steps.append(entry)
    for provenance in session.provenance:
        record = copy.deepcopy(provenance)
        record.parameters = {**record.parameters, WINDOW_KEY: number}
        target.provenance.append(record)
        if target.datamodel is not None:
            target.datamodel.record_provenance(record)


def _labelled_copy(session: M3Session, number: int) -> dict[str, Any]:
    """Copy the results of one window session and label them with the window.

    One deepcopy for all results, so an object that two results share (a
    breath in the events and in an ``IntervalData``) stays one object.
    """

    events, interval_data, parameters, quality, linked, masks = copy.deepcopy(
        (
            session.events,
            list(session.interval_data),
            list(session.parameter_results),
            list(session.quality),
            list(session.linked_breaths),
            list(session.pixel_masks),
        )
    )
    for value in events.values():
        _label_tree(value, number)
    for item in itertools.chain(interval_data, parameters, quality, linked, masks):
        _label_tree(item, number)
    return {
        "number": number,
        "events": events,
        "interval_data": interval_data,
        "parameter_results": parameters,
        "quality": quality,
        "linked_breaths": linked,
        "pixel_masks": masks,
    }


def _label_tree(value: Any, number: int) -> None:
    """Write the window number into a copied result and the breaths it holds."""

    if isinstance(value, list | tuple):
        for item in value:
            _label_tree(item, number)
        return
    _set_window(value, number)
    if isinstance(value, IntervalData | EventData):
        for item in value._items():
            _set_window(item, number)
    breaths = getattr(value, "breaths", None)
    if isinstance(breaths, dict):
        for item in breaths.values():
            _set_window(item, number)


def _set_window(item: Any, number: int) -> None:
    """Write the window number into ``item.metadata`` when it has metadata."""

    metadata = getattr(item, "metadata", None)
    if isinstance(metadata, dict):
        item.metadata = {**metadata, WINDOW_KEY: number}


def _labelled(item: Any, number: int) -> Any:
    """Return a copy of ``item`` with the window number in its metadata."""

    if isinstance(getattr(item, "metadata", None), dict):
        result = copy.copy(item)
        _set_window(result, number)
        return result
    return item


def _is_event_list(value: Any) -> bool:
    """Return whether ``value`` is a list or tuple of events or intervals."""

    return isinstance(value, list | tuple) and all(
        isinstance(item, Event | Interval) for item in value
    )


def _is_signal_lists(values: list[Any]) -> bool:
    """Return whether every value is a list of signals, all lists of one length."""

    return (
        all(isinstance(value, list | tuple) and value for value in values)
        and len({len(value) for value in values}) == 1
        and all(isinstance(item, TimeSeries) for value in values for item in value)
    )


def _ordered_union(mappings: Iterable[dict[str, Any]]) -> list[str]:
    """Return the keys of several mappings, each once, in first-seen order."""

    names: list[str] = []
    for mapping in mappings:
        names.extend(name for name in mapping if name not in names)
    return names


def _timed_key(item: IntervalData | EventData) -> tuple[Any, ...]:
    """The fields that must match to join two ``IntervalData`` or ``EventData``."""

    return (
        type(item),
        item.name,
        item.modality,
        item.method,
        item.unit,
        item.category,
    )


def _parameter_key(item: ParameterResult) -> tuple[Any, ...]:
    """The fields that must match to join two ``ParameterResult`` objects."""

    return (
        item.name,
        item.modality,
        item.channel,
        item.region,
        item.method,
        item.unit,
        item.category,
        item.metric_type,
    )


def _per_breath(items: Sequence[ParameterResult]) -> bool:
    """Return whether every item holds one value per breath (a 1-D array)."""

    return all(
        np.ndim(item.value) == 1
        and item.breath_id is None
        and item.breath_ids is None
        and item.event_id is None
        for item in items
    )


def _join_grouped(copies: list[dict[str, Any]], field: str, key: Any) -> list[Any]:
    """Join the items of one collection that belong together, in first-seen order.

    Items with the same key in several windows are joined; an item that
    cannot be joined is kept once for each window.
    """

    groups: dict[Any, list[tuple[int, Any]]] = {}
    for item in copies:
        for result in item[field]:
            groups.setdefault(key(result), []).append((item["number"], result))
    joined: list[Any] = []
    for members in groups.values():
        numbers = [number for number, _ in members]
        items = [result for _, result in members]
        if len(set(numbers)) != len(numbers):
            joined.extend(items)
        elif isinstance(items[0], IntervalData | EventData):
            joined.append(_join_timed(items, numbers))
        elif isinstance(items[0], ParameterResult) and _per_breath(items):
            joined.append(_join_parameters(items, numbers))
        else:
            joined.extend(items)
    return joined


def _joined_metadata(first: Any, numbers: list[int], lengths: list[int]) -> dict:
    """Metadata of a joined result: the first window's, with the window lists."""

    metadata = {
        key: value for key, value in first.metadata.items() if key != WINDOW_KEY
    }
    metadata["windows"] = list(numbers)
    metadata["window_lengths"] = lengths
    return metadata


def _join_timed(items: list[Any], numbers: list[int]) -> Any:
    """Put the intervals or events and the values of several windows one after the other."""

    first = items[0]
    members = [entry for item in items for entry in item._items()]
    return dataclasses.replace(
        first,
        **{first._items_field: members},
        values=_join_timed_values(items),
        metadata=_joined_metadata(first, numbers, [len(item) for item in items]),
    )


def _join_timed_values(items: list[Any]) -> Any:
    """Put the values of several ``IntervalData`` or ``EventData`` one after the other.

    A window without values (``values=None``) gets one missing value for
    each of its intervals or events: NaN when the other windows hold
    floating-point arrays of one row shape, None otherwise. So the joined
    result keeps one value for each interval or event.

    Returns:
        Any: None when no window has values; one array when every window
            has an array (or NaN rows fill the missing ones); a list
            otherwise.
    """

    values = [item.values for item in items]
    given = [value for value in values if value is not None]
    if not given:
        return None
    if all(isinstance(value, np.ndarray) for value in given):
        if len(given) == len(values):
            return np.concatenate(values, axis=0)
        shapes = {value.shape[1:] for value in given}
        if len(shapes) == 1 and all(
            np.issubdtype(value.dtype, np.floating) for value in given
        ):
            row_shape = shapes.pop()
            return np.concatenate(
                [
                    np.full((len(item), *row_shape), np.nan) if value is None else value
                    for item, value in zip(items, values, strict=True)
                ],
                axis=0,
            )
    return [
        entry
        for item, value in zip(items, values, strict=True)
        for entry in ([None] * len(item) if value is None else list(value))
    ]


def _join_parameters(
    items: list[ParameterResult], numbers: list[int]
) -> ParameterResult:
    """Put the per-breath values of several windows into one ``ParameterResult``."""

    first = items[0]
    return dataclasses.replace(
        first,
        value=np.concatenate([np.asarray(item.value) for item in items]),
        start_time=None,
        end_time=None,
        metadata=_joined_metadata(
            first, numbers, [int(np.size(item.value)) for item in items]
        ),
    )


def _join_signals(sessions: Sequence[M3Session], numbers: list[int]) -> list[Any]:
    """Join the signals of the window sessions that have the same name and modality."""

    groups: dict[Any, list[tuple[int, Any]]] = {}
    for session, number in zip(sessions, numbers, strict=True):
        for signal in session.signals:
            key = (signal.name, signal.modality, signal.channel)
            groups.setdefault(key, []).append((number, signal))
    joined: list[Any] = []
    for members in groups.values():
        group_numbers = [number for number, _ in members]
        signals = [signal for _, signal in members]
        result = (
            _join_series(signals, group_numbers)
            if len(set(group_numbers)) == len(group_numbers)
            else None
        )
        if result is None:
            joined.extend(_labelled(signal, number) for number, signal in members)
        else:
            joined.append(result)
    return joined


def _join_series(series: Sequence[TimeSeries], numbers: list[int]) -> Any:
    """Put the samples of several windows one after the other, with a gap in the time axis.

    Returns None when the signals differ in sample frequency or in the shape
    of one sample, or when their times are out of order.
    """

    first = series[0]
    shapes = {np.asarray(item.values).shape[1:] for item in series}
    frequencies = {item.sample_frequency for item in series}
    if len(shapes) != 1 or len(frequencies) != 1:
        return None
    for before, after in itertools.pairwise(series):
        if (
            np.size(before.time)
            and np.size(after.time)
            and after.time[0] <= before.time[-1]
        ):
            return None
    metadata = _joined_metadata(
        first, numbers, [int(np.asarray(item.time).size) for item in series]
    )
    metadata["for_plots_only"] = True
    return dataclasses.replace(
        first,
        values=np.concatenate([np.asarray(item.values) for item in series], axis=0),
        time=np.concatenate([np.asarray(item.time) for item in series]),
        metadata=metadata,
    )
