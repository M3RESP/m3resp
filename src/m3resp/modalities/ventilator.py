"""Ventilator modality containers."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from m3resp.data import _display
from m3resp.modalities.names import VENTILATOR, normalize_modality
from m3resp.modalities.time_window import TimeWindow, window_on_time_axis

if TYPE_CHECKING:
    from m3resp.core.session import M3Session

#: Name a ventilator recording is filed under in `M3Session.ventilators` when
#: the caller gives none.
DEFAULT_VENTILATOR_NAME = "default"


@dataclass
class VentilatorRecording:
    """Loaded ventilator samples, source metadata, and selected channel arrays.

    Attributes:
        data (Any): Loader payload containing array and metadata.
        path (Path): Source file path.
        raw (Any): Numeric samples, arranged as channels by samples.
        dataframe (Any): Vendor table when supplied by the reader, including
            original column names and any event or time columns.
        metadata (dict[str, Any] | None): Recording labels, units and file details.
        fs (float | None): Sampling rate in Hz.
        airway_pressure (Any): Main airway-pressure array selected during
            `M3Session.preprocess_ventilator`, or None when unavailable.
        flow (Any): Main flow array after preprocessing, or None when unavailable.
        volume (Any): Main volume array after preprocessing, or None when
            unavailable. Channel units come from the preprocessing bundle.
        source_modality (str): Clock shared by these samples: "eit" or "emg" for
            channels carried in those files, or "ventilator" for a standalone
            recording. Defaults to "ventilator".

    Additional pressures and repeated measurements are stored with distinct keys
    in the preprocessing bundle. The airway_pressure field holds the channel
    selected by that bundle's primary mapping.
    """

    data: Any
    path: Path
    raw: Any = None
    dataframe: Any = None
    metadata: dict[str, Any] | None = None
    fs: float | None = None
    airway_pressure: Any = None
    flow: Any = None
    volume: Any = None
    #: Which modality's file these waveforms arrived in, and therefore whose
    #: clock they share: ``"eit"`` or ``"emg"`` when they were carried inside
    #: that recording, ``"ventilator"`` for a standalone export. Aligning the
    #: host modality aligns these channels with it, so synchronization must not
    #: also shift them by a ventilator offset - see `ventilator_clock` below.
    source_modality: str = "ventilator"

    def __repr__(self) -> str:
        """One line: the clock, the size of the samples, the sample frequency, the file."""

        return _display.short_repr(
            "VentilatorRecording",
            f"clock {self.source_modality}",
            None if self.raw is None else _display.grid_text(self.raw),
            None if self.fs is None else f"{_display.number(self.fs)} Hz",
            Path(self.path).name,
        )


def load(
    path: str | Path,
    *,
    adapter: Any = None,
    **kwargs: Any,
) -> VentilatorRecording:
    """Load a ventilator recording through the ventilator adapter.

    ``adapter`` defaults to
    :class:`~m3resp.adapters.ventilator_adapter.VentilatorAdapter`, which reads
    both sources ventilator data arrives from and picks between them by file
    suffix: the multi-channel file shared with the sEMG (e.g. a Biopac export,
    delegated to `ReSurfEMG`), and the EIT ``*.bin``, which stores
    ventilator waveforms beside its impedance frames.
    """

    from m3resp.adapters.ventilator_adapter import (
        VentilatorAdapter,
        resolve_ventilator_source,
    )

    ventilator_adapter = adapter or VentilatorAdapter()
    source_modality = resolve_ventilator_source(path, kwargs.get("source"))
    recording = ventilator_adapter.load(str(path), **kwargs)
    is_dict = isinstance(recording, dict)
    metadata = recording.get("metadata") if is_dict else None
    if isinstance(metadata, dict):
        _fill_sample_frequency_from_time(metadata, recording.get("time"))
    sample_frequency = metadata.get("fs") if isinstance(metadata, dict) else None
    return VentilatorRecording(
        data=recording,
        path=Path(path),
        raw=recording.get("array") if is_dict else None,
        dataframe=recording.get("dataframe") if is_dict else None,
        metadata=metadata,
        fs=float(sample_frequency) if sample_frequency is not None else None,
        source_modality=source_modality,
    )


def _fill_sample_frequency_from_time(metadata: dict[str, Any], time: Any) -> None:
    """Set ``metadata["fs"]`` to 1 / the median step of the reader's times.

    Only when the reader gave times and no sample frequency. The times are
    checked when the recording is preprocessed.

    Args:
        metadata (dict[str, Any]): The metadata of the recording. ``"fs"`` is
            set here.
        time (Any): The time of each sample in seconds, or None.
    """

    if metadata.get("fs") is not None or time is None:
        return
    steps = np.diff(np.asarray(time, dtype=float))
    if steps.size and float(np.median(steps)) > 0:
        metadata["fs"] = 1.0 / float(np.median(steps))


def ventilator_raw(session: M3Session) -> Any:
    """The loaded ventilator recording, under either key.

    ``session.raw`` stores it under both ``"ventilator"`` (canonical) and
    ``"vent"`` (the key of m3resp 0.1), pointing at the same object. Reading
    through here means code stays correct whichever key a caller populated -
    including a user who assigned ``session.raw["vent"]`` directly.
    """

    recording = session.raw.get(VENTILATOR)
    if recording is None:
        recording = session.raw.get("vent")
    return recording


def ventilator_payload(recording: Any) -> dict[str, Any] | None:
    """The ``{"array", "metadata"}`` payload of a ventilator recording.

    Accepts either a :class:`~m3resp.modalities.ventilator.VentilatorRecording`
    (which keeps it under ``.data``, like every other modality) or a bare dict,
    which is what m3resp 0.1 stored directly in ``session.raw["vent"]``.
    """

    if isinstance(recording, dict) and "array" in recording:
        return recording
    data = getattr(recording, "data", None)
    if isinstance(data, dict) and "array" in data:
        return data
    return None


def ventilator_clock(recording: Any) -> str:
    """Which modality's clock a ventilator recording shares.

    Ventilator waveforms carried inside the EIT ``*.bin`` or the multi-channel
    sEMG export are samples of that recording's own time base, so aligning that
    modality aligns them too. They are read into a separate array rather than a
    view onto the host, so they must be cut alongside it - and must *not*
    also be shifted by a ventilator offset, which would move them twice.

    Only a standalone ventilator or monitor export has a clock of its own; that
    is what the ventilator offset in `M3Session.synchronize_raw_modalities` is
    for. Returns ``"eit"``, ``"emg"`` or :data:`VENTILATOR`.
    """

    source = getattr(recording, "source_modality", None)
    if source is None:
        payload = ventilator_payload(recording)
        metadata = (payload or {}).get("metadata") or {}
        source = metadata.get("source")
    if source is None:
        return VENTILATOR
    normalized = normalize_modality(source)
    return normalized if normalized in {"eit", "emg"} else VENTILATOR


def ventilator_recordings(session: M3Session) -> list[Any]:
    """Every loaded ventilator recording, however it was stored.

    Prefers `session.ventilators` (which can hold several instruments' data at
    once) and falls back to `session.raw`, so a caller that assigned
    ``session.raw["vent"]`` directly is still covered.
    """

    recordings = list(getattr(session, "ventilators", {}).values())
    if recordings:
        return recordings
    recording = ventilator_raw(session)
    return [recording] if recording is not None else []


def ventilator_recording(
    session: M3Session, name: str | None = None
) -> tuple[Any, str]:
    """A loaded ventilator recording and its name; the primary one when
    `name` is None. Returns ``(None, name)`` when there is none.
    """

    recordings = getattr(session, "ventilators", {}) or {}
    if not recordings:
        # A recording assigned directly to `session.raw["vent"]` has no name.
        return ventilator_raw(session), name or DEFAULT_VENTILATOR_NAME
    if name is None:
        name = session.primary_ventilator_name() or DEFAULT_VENTILATOR_NAME
    return recordings.get(name), name


def own_times(payload: dict[str, Any]) -> np.ndarray:
    """Return the time of each sample of a ventilator recording, on its own
    clock.

    The times come from the reader (``payload["time"]``) when it gave one
    time per sample, for example the EIT frame times of ventilator data from
    an EIT file. Otherwise the samples are counted from 0 s at the sample
    frequency.

    Args:
        payload (dict[str, Any]): The sample array and metadata of the
            recording.

    Returns:
        numpy.ndarray: One time per sample, in seconds.
    """

    fs = float(payload["metadata"]["fs"])
    n_samples = np.asarray(payload["array"]).shape[-1]
    reader_time = payload.get("time")
    if reader_time is not None and len(reader_time) == n_samples:
        return np.asarray(reader_time, dtype=float)
    return np.arange(n_samples, dtype=float) / fs


def sample_window(
    recording: Any,
    start_time: float | None,
    end_time: float | None,
    *,
    name: str,
    end_inclusive: bool = False,
) -> TimeWindow:
    """The samples of a ventilator recording between two times.

    Times are on the clock of the recording, in seconds (see `own_times`).
    The window keeps the samples with ``start <= t < end``, or
    ``start <= t <= end`` with ``end_inclusive`` (see
    `m3resp.processing.slicing.time_slice_indices`).

    Args:
        recording (Any): The ventilator recording.
        start_time (float | None): Start of the window, in seconds. None
            starts at the first sample.
        end_time (float | None): End of the window, in seconds. None ends at
            the last sample.
        name (str): The name of the recording, used in error messages.
        end_inclusive (bool): Keep a sample at ``end_time``.

    Returns:
        TimeWindow: The kept samples.

    Raises:
        ValueError: If the recording holds no samples, or if the window holds
            no sample.
    """

    payload = ventilator_payload(recording)
    if payload is None:
        msg = f"slice_ventilator: ventilator recording {name!r} holds no sample array."
        raise ValueError(msg)
    return window_on_time_axis(
        own_times(payload),
        start_time,
        end_time,
        end_inclusive=end_inclusive,
        what=f"ventilator recording {name!r}",
        sample_frequency=float(payload["metadata"]["fs"]),
    )


def keep_samples(recording: Any, start_index: int, end_index: int) -> None:
    """Keep samples `start_index` up to (not including) `end_index` of a
    ventilator recording, in place.

    The samples are the last axis of the array (channels by samples); a list
    stays a list. The payload dict is changed rather than replaced, so both
    `session.raw` keys (which point at the same object) see the cut. The kept
    samples keep their times: the times of the reader, ``payload["time"]``,
    are cut too, and a recording counted from 0 s gets the times of its kept
    samples in ``payload["time"]`` when its first samples are cut off.

    Args:
        recording (Any): The ventilator recording. It changes in place.
        start_index (int): Index of the first sample to keep.
        end_index (int): Index after the last sample to keep.
    """

    payload = ventilator_payload(recording)
    if payload is None:
        return
    array = payload["array"]
    metadata = payload.get("metadata") or {}
    if payload.get("time") is None and start_index > 0 and metadata.get("fs"):
        payload["time"] = own_times(payload)
    kept = np.asarray(array)[..., start_index:end_index]
    payload["array"] = kept.tolist() if isinstance(array, list) else kept
    if payload.get("time") is not None:
        payload["time"] = np.asarray(payload["time"])[start_index:end_index]
    data = getattr(recording, "data", None)
    if isinstance(data, dict):
        recording.raw = data.get("array")
        recording.metadata = data.get("metadata")


def window_indices(
    recording: Any,
    start_time: float | None,
    end_time: float | None,
    *,
    end_inclusive: bool = False,
) -> tuple[int, int] | None:
    """Return the samples of a ventilator recording inside a time window.

    Used for ventilator data that came inside the EIT or EMG file. It is on
    the clock of that file but may be sampled at another rate, so it keeps
    its own samples in the same window: ``start <= t < end``, or
    ``start <= t <= end`` with ``end_inclusive``.

    Args:
        recording (Any): The ventilator recording.
        start_time (float | None): Start of the window, in seconds on the
            clock of the recording. None starts at the first sample.
        end_time (float | None): End of the window, in seconds. None ends at
            the last sample.
        end_inclusive (bool): Keep a sample at ``end_time``.

    Returns:
        tuple[int, int] | None: The index of the first kept sample and the
            index after the last kept sample. None for a recording without
            samples or without a sampling rate; it stays as it is.

    Raises:
        ValueError: If no sample of the recording lies in the window.
    """

    from m3resp.processing.slicing import time_slice_indices

    payload = ventilator_payload(recording)
    if payload is None or (payload.get("metadata") or {}).get("fs") is None:
        return None
    start_index, end_index = time_slice_indices(
        own_times(payload),
        start_time=start_time,
        end_time=end_time,
        end_inclusive=end_inclusive,
    )
    if end_index <= start_index:
        msg = (
            "Cutting would remove every sample of a ventilator recording: no "
            f"sample lies between {start_time!r} s and {end_time!r} s."
        )
        raise ValueError(msg)
    return start_index, end_index
