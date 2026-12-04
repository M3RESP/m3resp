"""Turn ventilator breath detections into m3resp `BreathEvent`s.

A breath detector returns either sample indices (one per breath) or objects
that already have a start and end time. These helpers turn either kind into
`BreathEvent`s with modality ``"ventilator"``, and read the sampling rate and
length of a ventilator recording when they are needed to do so.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from typing import Any, NamedTuple

import numpy as np

from m3resp.data.events import BreathEvent, Event, coerce_breath_event
from m3resp.modalities.names import VENTILATOR

from ._channels import reader_time

#: Metadata key that names the loaded ventilator recording, as given to
#: ``M3Session.load_ventilator(name=...)``. The reader metadata of a loaded
#: recording, the ventilator signals and the ventilator breaths carry it.
RECORDING_KEY = "recording"

#: Metadata key of a breath made from a sample index. True when its times
#: are index / fs and count from 0 s; False when they are the times of the
#: reader's time axis (``metadata["time"]``).
TIMES_FROM_ZERO_KEY = "times_from_zero"


class _TimeAxis(NamedTuple):
    """The sample times of a recording and the range a breath can cover (s)."""

    times: np.ndarray
    first: float
    end: float

    @classmethod
    def of(cls, time: Any | None) -> _TimeAxis | None:
        """The time axis of `time`, or None when `time` is None."""

        if time is None:
            return None
        times = np.asarray(time, dtype=float).ravel()
        if times.size == 0:
            msg = "The ventilator time axis has no samples."
            raise ValueError(msg)
        step = float(np.median(np.diff(times))) if times.size > 1 else 0.0
        return cls(times, float(times[0]), float(times[-1]) + step)


def iter_ventilator_detections(detections: Any) -> list[Any]:
    if isinstance(detections, (BreathEvent, Event, Mapping)):
        return [detections]
    if hasattr(detections, "tolist"):
        detections = detections.tolist()
    return list(detections)


def normalize_ventilator_breaths(
    detections: Any,
    *,
    fs: float | None,
    width_seconds: float,
    duration_seconds: float | None = None,
    time: Any | None = None,
    recording: str | None = None,
) -> list[BreathEvent]:
    """Convert ventilator detections into `BreathEvent`s.

    The time axis is read once for all detections. Each detection is
    converted as by `normalize_ventilator_breath`.

    Args:
        detections (Any): One detection or a sequence of detections (see
            `iter_ventilator_detections`).
        fs (float | None): Sampling rate in Hz, required for sample-index
            detections without ``time``.
        width_seconds (float): Total window width in seconds for a sample
            index.
        duration_seconds (float | None): Recording duration in seconds, or
            None. Used without ``time``.
        time (Any | None): The time of each sample in seconds, or None.
        recording (str | None): Name of the loaded ventilator recording the
            detections come from, stored in each breath's metadata under
            ``"recording"``. None stores no name.

    Returns:
        list[BreathEvent]: One breath per detection, in input order.

    Raises:
        ValueError: If a detection cannot be converted (see
            `normalize_ventilator_breath`).
    """

    axis = _TimeAxis.of(time)
    return [
        _normalize(
            detection,
            fs=fs,
            width_seconds=width_seconds,
            duration_seconds=duration_seconds,
            axis=axis,
            recording=recording,
        )
        for detection in iter_ventilator_detections(detections)
    ]


def normalize_ventilator_breath(
    detection: Any,
    *,
    fs: float | None,
    width_seconds: float,
    duration_seconds: float | None = None,
    time: Any | None = None,
    recording: str | None = None,
) -> BreathEvent:
    """Convert one ventilator detection into a `BreathEvent`.

    A sample index becomes a window centred on its turning-point time. With
    the time axis of the recording, the turning-point time is the time of
    that sample, the start is clipped at the first sample, and the end at one
    median step after the last sample. Without it, the turning-point time is
    index / fs, the start is clipped at zero, and the end at the recording
    duration when supplied. To convert many detections of one recording, use
    `normalize_ventilator_breaths`, which reads the time axis once.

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
        recording: Name of the loaded ventilator recording, stored in the
            breath's metadata under ``"recording"`` when the breath has no
            name there yet. None stores no name.

    Returns:
        BreathEvent: A new breath with modality ``"ventilator"``. For an index,
            ``extremum_time`` is the time of the sample and metadata records
            the index, sampling rate and window width, and under
            ``"times_from_zero"`` whether the times are index / fs. For an existing breath,
            its other fields are retained, including its identifier and
            metadata.

    Raises:
        ValueError: If an index detection has no sampling rate and no time
            axis, if the index is outside the time axis, or if a mapping or
            object cannot be converted to a breath.
    """

    return _normalize(
        detection,
        fs=fs,
        width_seconds=width_seconds,
        duration_seconds=duration_seconds,
        axis=_TimeAxis.of(time),
        recording=recording,
    )


def _normalize(
    detection: Any,
    *,
    fs: float | None,
    width_seconds: float,
    duration_seconds: float | None,
    axis: _TimeAxis | None,
    recording: str | None,
) -> BreathEvent:
    """`normalize_ventilator_breath` with the time axis already read."""

    if isinstance(detection, BreathEvent):
        return replace(
            detection,
            modality=VENTILATOR,
            metadata=_with_recording(detection.metadata, recording),
        )
    if isinstance(detection, Mapping) or (
        hasattr(detection, "start_time") and hasattr(detection, "end_time")
    ):
        breath = coerce_breath_event(
            detection, modality=VENTILATOR, source="ventilator"
        )
        return replace(
            breath,
            modality=VENTILATOR,
            metadata=_with_recording(breath.metadata, recording),
        )

    sample_index = int(detection)
    if axis is not None:
        if not 0 <= sample_index < axis.times.size:
            msg = (
                f"Ventilator breath index {sample_index} is outside the time "
                f"axis of {axis.times.size} samples."
            )
            raise ValueError(msg)
        peak_time = float(axis.times[sample_index])
        first_time = axis.first
        last_time: float | None = axis.end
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
    metadata: dict[str, Any] = {
        "sample_index": sample_index,
        "fs": None if fs is None else float(fs),
        "width_seconds": width_seconds,
        TIMES_FROM_ZERO_KEY: axis is None,
    }
    return BreathEvent(
        modality=VENTILATOR,
        start_time=start_time,
        end_time=end_time,
        extremum_time=peak_time,
        source="resurfemg.detect_ventilator_breath",
        metadata=_with_recording(metadata, recording),
    )


def _with_recording(metadata: dict[str, Any], recording: str | None) -> dict[str, Any]:
    """`metadata` with the recording name added when it has none yet."""

    if recording is None or RECORDING_KEY in metadata:
        return metadata
    return {**metadata, RECORDING_KEY: recording}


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
    """The time axis that the reader gave in ``metadata["time"]``, or None.

    Args:
        ventilator (Any | None): A ``{"array", "metadata"}`` recording or a
            channel bundle, or None.

    Returns:
        numpy.ndarray | None: The times in seconds, or None when there are
            none.

    Raises:
        ValueError: If the number of times differs from the number of
            samples in ``ventilator["array"]`` (channels by samples).
    """

    if not isinstance(ventilator, Mapping):
        return None
    metadata = ventilator.get("metadata", {})
    if not isinstance(metadata, Mapping) or metadata.get("time") is None:
        return None
    array = ventilator.get("array")
    if array is None:
        return np.asarray(metadata["time"], dtype=float).ravel()
    shape = np.asarray(array).shape
    return reader_time(dict(metadata), n_samples=shape[-1] if shape else 0)


def ventilator_recording_name(ventilator: Any | None) -> str | None:
    """The recording name in ``metadata["recording"]``, or None.

    ``M3Session.load_ventilator`` stores the name there (``RECORDING_KEY``).
    """

    if isinstance(ventilator, Mapping):
        metadata = ventilator.get("metadata", {})
        if isinstance(metadata, Mapping) and metadata.get(RECORDING_KEY) is not None:
            return str(metadata[RECORDING_KEY])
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
