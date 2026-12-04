"""Breaths from the breath minima and maxima that an EIT device marks.

A Draeger or Timpel device marks the minimum and the maximum of each breath
in the file. The readers keep these marks as ``EventData``, for example
``"minvalues_(draeger)"`` and ``"maxvalues_(draeger)"``.
``breaths_from_device_marks`` makes breaths from them: a breath runs from one
minimum to the next, with the maximum between them as its extremum.

---------------------------------------------------------------------------
Provenance
----------
Portions of this module are derived from eitprocessing.

    Source:     https://github.com/EIT-ALIVE/eitprocessing
    Revision:   m3resp-integration (6d6da6a825a08201ad01c0a7b68f4de07d4501f3),
                version 1.8.7
    Original:   eitprocessing/datahandling/loading/timpel.py::_make_breaths
    Copyright:  Copyright (c) Netherlands eScience Center and Erasmus MC
    License:    Apache License, Version 2.0

Modified for M3RESP:
    - `_make_breaths` is `breaths_from_device_marks`. It takes the minima and
      maxima as `EventData` of any device and the waveform as a `Signal`, and
      finds the sample of each mark from its time.
    - The removal of extra minima and maxima is `remove_duplicate_extrema` in
      `m3resp.processing.peaks`.
    - Bug fix: the values of the maxima are taken after the maxima before
      the first and after the last minimum are left out, so the values and
      the samples of the maxima stay in step.
    - Bug fix: when the cleaning leaves fewer than 2 minima, there are no
      breaths.
    - Docstrings and comments are reworded.

The original copyright and license notices are retained per Apache-2.0 §4.
Full attribution notice: see top-level NOTICE.md.
---------------------------------------------------------------------------
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from m3resp.data.events import BreathEvent
from m3resp.processing.peaks import remove_duplicate_extrema

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from m3resp.data.event_data import EventData
    from m3resp.data.signals import Signal


def breaths_from_device_marks(
    minima: EventData, maxima: EventData, signal: Signal
) -> list[BreathEvent]:
    """Make breaths from the breath minima and maxima marked by the EIT device.

    A breath runs from one minimum to the next, with a maximum in between as
    its extremum. Each mark is put on the sample of ``signal`` nearest to its
    time; marks more than half a sample step outside the time span of
    ``signal`` are left out. Maxima before the first or after the last
    minimum are left out. When two minima have no maximum between them, the
    higher minimum (in ``signal``) is removed. When two minima have more than
    one maximum between them, the lower of the first two maxima is removed.

    Args:
        minima (EventData): The breath minima of the device, for example
            ``session.eit.events["minvalues_(draeger)"]``.
        maxima (EventData): The breath maxima of the device, for example
            ``session.eit.events["maxvalues_(draeger)"]``.
        signal (Signal): A waveform with one value per frame, used to compare
            the minima and the maxima, for example
            ``session.eit.raw_global_impedance``.

    Returns:
        list[BreathEvent]: One EIT breath per pair of minima that are next to
            each other, with the times of the samples of ``signal``. Empty
            when fewer than 2 minima are left or there is no maximum.

    Raises:
        ValueError: If ``signal`` has more than one value per sample, or if
            the cleaned minima and maxima do not give one maximum per breath,
            for example when a frame is marked as both a minimum and a
            maximum.
    """

    values = np.asarray(signal.values, dtype=float)
    if values.ndim != 1:
        raise ValueError(
            "breaths_from_device_marks needs a waveform with one value per "
            f"sample; {signal.name!r} has values of shape {values.shape}."
        )
    time = np.asarray(signal.time, dtype=float)
    valleys = _sample_indices(minima, time)
    peaks = _sample_indices(maxima, time)
    if len(valleys) < 2 or len(peaks) < 1:
        return []

    peaks = peaks[(peaks > valleys[0]) & (peaks < valleys[-1])]
    peaks, valleys = remove_duplicate_extrema(values, peaks, valleys)
    if len(valleys) < 2:
        return []
    if len(peaks) != len(valleys) - 1:
        raise ValueError(
            f"The device marks give {len(valleys) - 1} breaths but "
            f"{len(peaks)} maxima between the minima. A frame may be marked "
            "as both a minimum and a maximum."
        )
    return [
        BreathEvent(
            "eit",
            float(time[start]),
            float(time[end]),
            extremum_time=float(time[middle]),
        )
        for start, end, middle in zip(valleys[:-1], valleys[1:], peaks, strict=True)
    ]


def _sample_indices(marks: EventData, time: NDArray) -> NDArray:
    """Return the index of the sample nearest to each mark, in time order.

    Args:
        marks (EventData): The marks.
        time (NDArray): The sample times in seconds, increasing.

    Returns:
        NDArray: One index per mark that lies no more than half a sample
            step outside the time span of ``time``.
    """

    mark_times = np.sort(np.array([float(event.time) for event in marks.events]))
    if time.size < 2 or mark_times.size == 0:
        return np.array([], dtype=int)
    half_step = float(np.median(np.diff(time))) / 2
    inside = (mark_times >= time[0] - half_step) & (mark_times <= time[-1] + half_step)
    mark_times = mark_times[inside]
    after = np.clip(np.searchsorted(time, mark_times), 1, time.size - 1)
    before = after - 1
    closer_to_before = mark_times - time[before] <= time[after] - mark_times
    return np.where(closer_to_before, before, after).astype(int)
