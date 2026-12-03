"""Turn ventilator breath detections into m3resp `BreathEvent`s.

A breath detector returns either sample indices (one per breath) or objects
that already have a start and end time. These helpers turn either kind into
`BreathEvent`s with modality ``"ventilator"``, and read the sampling rate and
length of a ventilator recording when they are needed to do so.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from typing import Any

import numpy as np

from m3resp.data.events import BreathEvent, Event, coerce_breath_event
from m3resp.modalities.names import VENTILATOR


def iter_ventilator_detections(detections: Any) -> list[Any]:
    if isinstance(detections, (BreathEvent, Event, Mapping)):
        return [detections]
    if hasattr(detections, "tolist"):
        detections = detections.tolist()
    return list(detections)


def normalize_ventilator_breath(
    detection: Any,
    *,
    fs: float | None,
    width_seconds: float,
    duration_seconds: float | None = None,
    time: Any | None = None,
) -> BreathEvent:
    """Convert one ventilator detection into a `BreathEvent`.

    A sample index becomes a window centred on its turning-point time. With
    the time axis of the recording, the turning-point time is the time of
    that sample, the start is clipped at the first sample, and the end at one
    median step after the last sample. Without it, the turning-point time is
    index / fs, the start is clipped at zero, and the end at the recording
    duration when supplied.

    Args:
        detection: A sample index, BreathEvent, or mapping or object with
            start/end times in seconds. Mappings and objects are read by
            `coerce_breath_event`, including its turning-point field precedence
            and warnings for older field names.
        fs: Sampling rate in Hz, required for a sample-index detection without
            ``time``.
        width_seconds: Total window width in seconds for a sample index.
        duration_seconds: Recording duration in seconds, or None. Used
            without ``time``.
        time: The time of each sample in seconds, or None.

    Returns:
        BreathEvent: A new breath with modality ``"ventilator"``. For an index,
            ``extremum_time`` is the time of the sample and metadata records
            the index, sampling rate and window width. For an existing breath,
            its other fields are retained, including its identifier and
            metadata.

    Raises:
        ValueError: If an index detection has no sampling rate and no time
            axis, or a mapping or object cannot be converted to a breath.
    """

    if isinstance(detection, BreathEvent):
        return replace(detection, modality=VENTILATOR)
    if isinstance(detection, Mapping):
        breath = coerce_breath_event(
            detection, modality=VENTILATOR, source="ventilator"
        )
        return replace(breath, modality=VENTILATOR)

    if hasattr(detection, "start_time") and hasattr(detection, "end_time"):
        breath = coerce_breath_event(
            detection, modality=VENTILATOR, source="ventilator"
        )
        return replace(breath, modality=VENTILATOR)

    sample_index = int(detection)
    if time is not None:
        times = np.asarray(time, dtype=float)
        peak_time = float(times[sample_index])
        first_time = float(times[0])
        last_time: float | None = float(times[-1]) + (
            float(np.median(np.diff(times))) if times.size > 1 else 0.0
        )
    elif fs is None:
        msg = (
            "Ventilator breath indices require a ventilator sampling rate. "
            "Pass ventilator_fs or include metadata['fs'] in the ventilator input."
        )
        raise ValueError(msg)
    else:
        peak_time = sample_index / float(fs)
        first_time = 0.0
        last_time = None if duration_seconds is None else float(duration_seconds)
    half_width = width_seconds / 2
    start_time = max(first_time, peak_time - half_width)
    end_time = peak_time + half_width
    if last_time is not None:
        end_time = max(start_time, min(end_time, last_time))
    return BreathEvent(
        modality=VENTILATOR,
        start_time=start_time,
        end_time=end_time,
        extremum_time=peak_time,
        source="resurfemg.detect_ventilator_breath",
        metadata={
            "sample_index": sample_index,
            "fs": None if fs is None else float(fs),
            "width_seconds": width_seconds,
        },
    )


def infer_ventilator_fs(
    ventilator: Any | None,
    ventilator_fs: float | None,
) -> float | None:
    if ventilator_fs is not None:
        return float(ventilator_fs)
    if isinstance(ventilator, Mapping):
        metadata = ventilator.get("metadata", {})
        if isinstance(metadata, Mapping) and metadata.get("fs") is not None:
            return float(metadata["fs"])
    return None


def infer_ventilator_time(ventilator: Any | None) -> np.ndarray | None:
    """The time axis that the reader gave in ``metadata["time"]``, or None."""

    if isinstance(ventilator, Mapping):
        metadata = ventilator.get("metadata", {})
        if isinstance(metadata, Mapping) and metadata.get("time") is not None:
            return np.asarray(metadata["time"], dtype=float)
    return None


def infer_ventilator_duration(
    ventilator: Any | None,
    fs: float | None,
) -> float | None:
    """Length of a ventilator recording in seconds, or `None` if unknown."""

    if fs is None or not fs:
        return None
    array = ventilator.get("array") if isinstance(ventilator, Mapping) else ventilator
    if array is None:
        return None
    shape = np.asarray(array).shape
    if not shape:
        return None
    # Channels first unless the array is stored one row per sample.
    axis = 1 if len(shape) > 1 and shape[1] >= shape[0] else 0
    n_samples = shape[axis]
    return n_samples / float(fs) if n_samples else None
