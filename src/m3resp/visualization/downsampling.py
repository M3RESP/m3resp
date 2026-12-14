"""Make a long signal small enough to draw, with its peaks kept.

A plot that is 1500 pixels wide cannot show the 3.7 million samples of a
30-minute EMG recording at 2048 Hz. :func:`downsample_min_max` splits the
samples of a time range into one group per pixel column and keeps the
smallest and the largest value of each group. A line through these points
looks the same as a line through all samples: spikes, artefacts and the
full height of each EMG burst stay visible.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray


@dataclass(frozen=True)
class DownsampledSignal:
    """The points of a signal to draw for one time range.

    Attributes:
        time (numpy.ndarray): Times of the points, in the unit of the input
            time (seconds in M3Resp), in increasing order.
        values (numpy.ndarray): Values at these times, in the unit of the
            input values. NaN marks a pixel column with no valid sample.
        downsampled (bool): True when the points are the smallest and the
            largest value of each pixel column. False when they are all the
            samples of the time range.
    """

    time: NDArray[np.float64]
    values: NDArray[np.float64]
    downsampled: bool


def downsample_min_max(
    time: ArrayLike,
    values: ArrayLike,
    width: int,
    start: float | None = None,
    end: float | None = None,
) -> DownsampledSignal:
    """Keep the smallest and the largest value per pixel column.

    The function takes the samples with ``start <= time <= end``. When there
    are at most ``2 * width`` of them, it returns them all. Else it splits
    them into at most ``width`` groups of the same number of samples (the
    last group can be shorter). For each group it keeps the sample with the
    smallest value and the sample with the largest value, in the order of
    time. With a constant sample frequency, each group covers the same time
    span, so the groups match the pixel columns of the plot.

    NaN values are left out of the search. A group with only NaN values
    gives two points with NaN values at the time of its first sample, so
    the plot shows a gap there.

    Args:
        time (ArrayLike): Sample times, one dimension, strictly increasing.
            In seconds for M3Resp signals.
        values (ArrayLike): Sample values, one dimension, the same length as
            ``time``.
        width (int): Number of pixel columns of the plot. At least 1.
        start (float | None): Start of the time range. None means the first
            sample.
        end (float | None): End of the time range. None means the last
            sample.

    Returns:
        DownsampledSignal: At most ``2 * width`` points of the time range.
        The arrays are empty when no sample is in the range.

    Raises:
        ValueError: If ``time`` and ``values`` are not one-dimensional
            arrays of the same length, if ``time`` is not strictly
            increasing, if ``width`` is less than 1, or if ``end`` is before
            ``start``.

    Examples:
        >>> import numpy as np
        >>> time = np.arange(10_000) / 1000.0
        >>> values = np.sin(2 * np.pi * time)
        >>> points = downsample_min_max(time, values, width=100)
        >>> len(points.time), points.downsampled
        (200, True)
    """

    time_array = np.asarray(time, dtype=np.float64)
    value_array = np.asarray(values, dtype=np.float64)
    if time_array.ndim != 1 or value_array.ndim != 1:
        msg = "time and values must be one-dimensional arrays."
        raise ValueError(msg)
    if time_array.shape != value_array.shape:
        msg = (
            f"time has {time_array.size} samples but values has "
            f"{value_array.size}; they must have the same length."
        )
        raise ValueError(msg)
    if width < 1:
        msg = f"width must be at least 1 pixel column, got {width}."
        raise ValueError(msg)
    if start is not None and end is not None and end < start:
        msg = f"The time range ends ({end}) before it starts ({start})."
        raise ValueError(msg)
    if time_array.size > 1 and not np.all(np.diff(time_array) > 0):
        msg = "time must be strictly increasing."
        raise ValueError(msg)

    first = 0 if start is None else int(np.searchsorted(time_array, start, "left"))
    stop = (
        time_array.size
        if end is None
        else int(np.searchsorted(time_array, end, "right"))
    )
    range_time = time_array[first:stop]
    range_values = value_array[first:stop]
    count = range_time.size
    if count <= 2 * width:
        return DownsampledSignal(
            time=range_time.copy(), values=range_values.copy(), downsampled=False
        )

    # Rounded up, so that there are at most `width` groups.
    group_size = -(-count // width)
    low_index = _group_extreme_index(range_values, group_size, np.argmin, np.inf)
    high_index = _group_extreme_index(range_values, group_size, np.argmax, -np.inf)

    # Two points per group, in the order of time. In a group with only NaN
    # values, both searches stop at the first sample, which is NaN.
    index = np.sort(np.stack([low_index, high_index], axis=1), axis=1).ravel()
    return DownsampledSignal(
        time=range_time[index], values=range_values[index], downsampled=True
    )


def _group_extreme_index(
    values: NDArray[np.float64],
    group_size: int,
    find: Callable[..., Any],
    nan_fill: float,
) -> NDArray[np.intp]:
    """Return the sample index of the smallest or largest value per group.

    Args:
        values (numpy.ndarray): Sample values of the time range.
        group_size (int): Number of samples per group. The last group can be
            shorter.
        find (Callable[..., Any]): ``numpy.argmin`` or ``numpy.argmax``.
        nan_fill (float): Value that takes the place of NaN, so that the
            search skips it: ``inf`` for the smallest value, ``-inf`` for
            the largest.

    Returns:
        numpy.ndarray: One index into ``values`` per group.
    """

    if np.isnan(values).any():
        values = np.where(np.isnan(values), nan_fill, values)

    full_groups = values.size // group_size
    full_part = values[: full_groups * group_size].reshape(full_groups, group_size)
    index = find(full_part, axis=1) + np.arange(full_groups) * group_size
    rest = values[full_groups * group_size :]
    if rest.size:
        index = np.append(index, find(rest) + full_groups * group_size)
    return np.asarray(index, dtype=np.intp)
