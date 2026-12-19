"""Breaths of any modality in the forms that the calculations take and give.

- ``as_breath_events`` returns breaths as a list of ``BreathEvent`` objects,
  from a list, a tuple or an ``IntervalData``.
- ``check_breaths`` checks that each item is a ``BreathEvent``.
- ``check_breath_modality`` checks that all breaths come from one modality.
- ``breaths_to_interval_data`` holds breaths in an ``IntervalData``.
- ``sample_intervals_to_breath_events`` makes breaths from the sample numbers
  of their start, end and extremum.

The modality and the method are arguments, so the same functions serve EIT,
EMG and ventilator breaths.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from m3resp.data.event_data import IntervalData
from m3resp.data.events import BreathEvent, coerce_breath_events
from m3resp.modalities.names import normalize_modality

__all__ = [
    "as_breath_events",
    "breaths_to_interval_data",
    "check_breath_modality",
    "check_breaths",
    "sample_intervals_to_breath_events",
]


def check_breaths(breaths: Sequence[Any], *, function: str) -> list[BreathEvent]:
    """Return the breaths as a list, after a check of their type.

    Args:
        breaths (Sequence[Any]): The breaths.
        function (str): Name of the calling function, for the message.

    Returns:
        list[BreathEvent]: The same breaths, in the same order.

    Raises:
        TypeError: If an item is not a ``BreathEvent``.
    """

    checked = list(breaths)
    for breath in checked:
        if not isinstance(breath, BreathEvent):
            raise TypeError(
                f"{function} needs BreathEvent objects, got {type(breath).__name__}."
            )
    return checked


def as_breath_events(
    breaths: Any, *, function: str, modality: str | None = None
) -> list[BreathEvent]:
    """Return breaths as a list of ``BreathEvent`` objects.

    Without ``modality``, each item must be a ``BreathEvent`` already
    (``check_breaths``). With ``modality``, each item is converted by
    ``coerce_breath_events``, and a breath without a modality gets
    ``modality``.

    Args:
        breaths (Any): A list or a tuple of breaths, or an ``IntervalData``
            of them. Times are in seconds.
        function (str): Name of the calling function or step, for the
            messages.
        modality (str | None): The modality of breaths that have none, for
            example ``"eit"``. None keeps the breaths as they are.

    Returns:
        list[BreathEvent]: The breaths in input order.

    Raises:
        TypeError: If ``breaths`` is not a list, a tuple or an
            ``IntervalData``, or (without ``modality``) an item is not a
            ``BreathEvent``.
    """

    if isinstance(breaths, IntervalData):
        items: Sequence[Any] = breaths.intervals
    elif isinstance(breaths, (list, tuple)):
        items = breaths
    else:
        raise TypeError(
            f"{function} needs a list of BreathEvent objects or an m3resp "
            f"IntervalData of them, got {_type_name(breaths)}."
        )
    if modality is None:
        return check_breaths(items, function=function)
    return coerce_breath_events(items, modality=modality)


def check_breath_modality(
    breaths: Sequence[BreathEvent],
    *,
    modality: str,
    function: str,
    reason: str = "",
) -> None:
    """Raise an error when a breath has another modality than ``modality``.

    Args:
        breaths (Sequence[BreathEvent]): The breaths to check.
        modality (str): The modality that all breaths must have, for example
            ``"eit"``.
        function (str): Name of the calling function or step, for the message.
        reason (str): Why the calculation needs breaths of this modality, for
            the message.

    Raises:
        ValueError: If a breath has another modality.
    """

    expected = normalize_modality(modality)
    others = sorted(
        {normalize_modality(breath.modality) for breath in breaths} - {expected}
    )
    if others:
        message = (
            f"{function} needs {_modality_label(expected)} breaths only; got "
            f"breaths of {', '.join(others)}."
        )
        raise ValueError(f"{message} {reason}".strip())


def breaths_to_interval_data(
    breaths: Sequence[BreathEvent],
    *,
    modality: str,
    method: str | None,
    name: str | None = None,
) -> IntervalData:
    """Return breaths as an ``IntervalData`` without values.

    Args:
        breaths (Sequence[BreathEvent]): The breaths, in time order.
        modality (str): The modality of the breaths, for example ``"eit"``.
        method (str | None): The method that found the breaths, for example
            ``"m3resp.eit.processing.find_breaths"``.
        name (str | None): The name of the result. None gives
            ``"<modality>_breaths"``.

    Returns:
        IntervalData: The breaths in ``intervals``, with category ``"breath"``.
    """

    return IntervalData(
        name=name if name is not None else f"{modality}_breaths",
        modality=modality,
        intervals=list(breaths),
        category="breath",
        method=method,
    )


def sample_intervals_to_breath_events(
    *,
    start_indices: Sequence[int],
    end_indices: Sequence[int],
    extremum_indices: Sequence[int] | None = None,
    sample_frequency: float | None = None,
    time: Sequence[float] | None = None,
    modality: str,
    source: str | None = None,
) -> list[BreathEvent]:
    """Return breaths made from the sample numbers of their start and end.

    The time of a sample is ``time[index]`` when ``time`` is given, else
    ``index / sample_frequency`` (seconds from the first sample).

    Args:
        start_indices (Sequence[int]): The start sample of each breath.
        end_indices (Sequence[int]): The end sample of each breath, in the
            same order as the starts.
        extremum_indices (Sequence[int] | None): The sample of the turning
            point of each breath, or None. These give ``extremum_index`` and
            ``extremum_time``.
        sample_frequency (float | None): The sample frequency in Hz, needed
            when ``time`` is None.
        time (Sequence[float] | None): The time of each sample, in seconds.
        modality (str): The modality of the breaths.
        source (str | None): The name of the detection method.

    Returns:
        list[BreathEvent]: The breaths in input order, with times in seconds
            and the start, end and extremum sample numbers. The extremum
            fields are None when ``extremum_indices`` is None.

    Raises:
        ValueError: If the starts and the ends differ in number, a breath ends
            before it starts, or neither ``time`` nor ``sample_frequency`` is
            given for breaths.
        IndexError: If a sample number is outside ``time``, or
            ``extremum_indices`` has fewer items than there are breaths.
    """

    starts = np.asarray(start_indices, dtype=int)
    ends = np.asarray(end_indices, dtype=int)
    extrema = (
        None if extremum_indices is None else np.asarray(extremum_indices, dtype=int)
    )
    return [
        BreathEvent(
            modality=modality,
            start_time=_sample_to_time(
                start, sample_frequency=sample_frequency, time=time
            ),
            end_time=_sample_to_time(end, sample_frequency=sample_frequency, time=time),
            extremum_time=(
                None
                if extrema is None
                else _sample_to_time(
                    extrema[index], sample_frequency=sample_frequency, time=time
                )
            ),
            start_index=int(start),
            extremum_index=None if extrema is None else int(extrema[index]),
            end_index=int(end),
            source=source,
        )
        for index, (start, end) in enumerate(zip(starts, ends, strict=True))
    ]


def _sample_to_time(
    sample_index: int,
    *,
    sample_frequency: float | None,
    time: Sequence[float] | None,
) -> float:
    """Return the time of one sample, in seconds.

    Args:
        sample_index (int): The sample number.
        sample_frequency (float | None): The sample frequency in Hz.
        time (Sequence[float] | None): The time of each sample, in seconds.

    Returns:
        float: ``time[sample_index]``, or else ``sample_index / sample_frequency``.

    Raises:
        ValueError: If both ``time`` and ``sample_frequency`` are None.
    """

    if time is not None:
        return float(time[sample_index])
    if sample_frequency is None:
        raise ValueError("sample_frequency or time is required")
    return float(sample_index) / float(sample_frequency)


def _modality_label(modality: str) -> str:
    """Return the modality as it is written in messages: EIT, EMG, ventilator."""

    return modality.upper() if modality in {"eit", "emg"} else modality


def _type_name(value: Any) -> str:
    """Return the module and the name of the type of ``value``, for messages."""

    kind = type(value)
    return f"{kind.__module__}.{kind.__qualname__}"
