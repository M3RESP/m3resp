from typing import Any

import numpy as np

from m3resp.data.events import BreathEvent
from m3resp.data.signals import Signal


def _make_breaths(
    time: np.ndarray,
    min_indices: np.ndarray,
    max_indices: np.ndarray,
    gi: np.ndarray,
    signal: Signal | None = None,
) -> list[BreathEvent]:
    """Make breaths from the minima and maxima found by the device.

    A breath runs from one minimum to the next, with a maximum in between.
    Maxima before the first or after the last minimum are left out. When two
    minima have no maximum between them, the higher minimum is removed. When
    two minima have more than one maximum between them, the lower of the
    first two maxima is removed.

    Known issue: ``peak_values`` comes
    from all maxima, but ``peak_indices`` was first cut at the edges. When
    maxima are cut at the start, the two lists are out of step, so the
    wrong one of two close maxima can be removed.

    Args:
        time (np.ndarray): The frame times in seconds.
        min_indices (np.ndarray): Frame indices of the minima.
        max_indices (np.ndarray): Frame indices of the maxima.
        gi (np.ndarray): The global impedance, used to compare minima and
            maxima.

    Returns:
        list[BreathEvent]: One breath per pair of minima that are next to
            each other, with the maximum as ``extremum_time``. Empty when
            fewer than 2 minima are left or there is no maximum.

    Raises:
        ValueError: If the cleaned minima and maxima do not give one maximum
            per breath, for example when a frame is both a minimum and a
            maximum.
    """
    if len(min_indices) < 2 or len(max_indices) < 1:
        return []

    valley_indices = min_indices.copy()
    peak_indices = max_indices.copy()

    keep_peaks = peak_indices > valley_indices[0]
    peak_indices = peak_indices[keep_peaks]

    keep_peaks = peak_indices < valley_indices[-1]
    peak_indices = peak_indices[keep_peaks]

    valley_values = gi[min_indices]
    peak_values = gi[max_indices]

    current_valley_index = 0
    while current_valley_index < len(valley_indices) - 1:
        start_index = valley_indices[current_valley_index]
        end_index = valley_indices[current_valley_index + 1]
        peaks_between_valleys = np.argwhere(
            (peak_indices > start_index) & (peak_indices < end_index),
        )
        if not len(peaks_between_valleys):
            # No maximum between two minima: remove the higher minimum.
            delete_valley_index = (
                current_valley_index
                if valley_values[current_valley_index]
                > valley_values[current_valley_index + 1]
                else current_valley_index + 1
            )
            valley_indices = np.delete(valley_indices, delete_valley_index)
            valley_values = np.delete(valley_values, delete_valley_index)
            continue

        if len(peaks_between_valleys) > 1:
            # More than one maximum between two minima: remove the lower one.
            delete_peak_index = (
                peaks_between_valleys[0]
                if peak_values[peaks_between_valleys[0]]
                < peak_values[peaks_between_valleys[1]]
                else peaks_between_valleys[1]
            )
            peak_indices = np.delete(peak_indices, delete_peak_index)
            peak_values = np.delete(peak_values, delete_peak_index)
            continue

        current_valley_index += 1

    # Bug fix (see Provenance): fewer than 2 minima left give no breaths.
    return [
        BreathEvent(
            "eit",
            float(time[start]),
            float(time[end]),
            extremum_time=float(time[middle]),
            **_index_fields(signal, start, end, middle),
        )
        for start, end, middle in zip(
            valley_indices[:-1], valley_indices[1:], peak_indices, strict=True
        )
    ]


def _index_fields(
    signal: Signal | None, start: int, end: int, middle: int
) -> dict[str, Any]:
    if signal is None:
        return {}
    return {
        "signal_name": signal.name,
        "start_index": int(start),
        "end_index": int(end),
        "extremum_index": int(middle),
        "sample_frequency": signal.sample_frequency,
    }
