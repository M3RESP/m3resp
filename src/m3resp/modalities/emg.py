"""EMG modality containers."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from m3resp.data import _display
from m3resp.modalities.time_window import TimeWindow, window_on_time_axis

#: The key in the metadata of an EMG recording that holds the time of its
#: first sample, in seconds on the clock of the recording. A loaded file
#: starts at 0 s; a cut moves it later.
FIRST_TIME_KEY = "first_time"


def first_sample_time(data: Mapping[str, Any] | None) -> float:
    """Return the time of the first sample of EMG data, in seconds.

    The time is on the clock of the recording: 0 s for a loaded file, and
    later after the recording is cut (`M3Session.slice_emg`). Sample ``i`` is
    at ``first_sample_time + i / fs``.

    Args:
        data (Mapping[str, Any] | None): The loaded EMG data or the processed
            EMG, each with a ``"metadata"`` entry.

    Returns:
        float: The time in ``metadata["first_time"]``, or 0.0 when there is
            none.
    """

    metadata = (data or {}).get("metadata") if isinstance(data, Mapping) else None
    if not isinstance(metadata, Mapping):
        return 0.0
    return float(metadata.get(FIRST_TIME_KEY, 0.0))


def sample_times(
    n_samples: int, sample_frequency: float, first_time: float = 0.0
) -> np.ndarray:
    """Return the time of each sample of evenly sampled data, in seconds.

    Args:
        n_samples (int): The number of samples.
        sample_frequency (float): The sample frequency, in Hz.
        first_time (float): The time of the first sample, in seconds.

    Returns:
        numpy.ndarray: ``first_time + i / sample_frequency`` for each sample
            ``i``.
    """

    return first_time + np.arange(n_samples, dtype=float) / float(sample_frequency)


@dataclass
class EMGRecording:
    """Loaded EMG recording with source metadata."""

    data: Any
    path: Path
    raw: Any = None
    dataframe: Any = None
    metadata: dict[str, Any] | None = None
    #: Band-passed signal, as produced by preprocessing.
    filtered: Any = None
    #: Band-passed signal with the ECG removed, when an ECG-removal step has
    #: run. Kept separate from `filtered` so both stages stay available.
    ecg_cleaned: Any = None
    envelope: Any = None
    channel: int | None = None
    fs: float | None = None

    def __repr__(self) -> str:
        """One line: the size of the samples, the sample frequency and the file."""

        return _display.short_repr(
            "EMGRecording",
            None if self.raw is None else _display.grid_text(self.raw),
            None if self.fs is None else f"{_display.number(self.fs)} Hz",
            Path(self.path).name,
        )


def load(
    path: str | Path,
    *,
    adapter: Any = None,
    **kwargs: Any,
) -> EMGRecording:
    """Load an EMG recording through the Stage 1 adapter."""
    from m3resp.emg import ReSurfEMG

    emg_adapter = adapter or ReSurfEMG()
    recording = emg_adapter.load(str(path), **kwargs)
    raw = recording.get("array") if isinstance(recording, dict) else None
    dataframe = recording.get("dataframe") if isinstance(recording, dict) else None
    metadata = recording.get("metadata") if isinstance(recording, dict) else None
    return EMGRecording(
        data=recording,
        path=Path(path),
        raw=raw,
        dataframe=dataframe,
        metadata=metadata,
    )


def own_times(recording: EMGRecording) -> np.ndarray:
    """Return the time of each sample of an EMG recording, on its own clock.

    Args:
        recording (EMGRecording): The loaded EMG recording.

    Returns:
        numpy.ndarray: ``first_time + i / fs`` for each sample ``i``, in
            seconds.
    """

    data = recording.data
    fs = float(data["metadata"]["fs"])
    n_samples = np.asarray(data["array"]).shape[-1]
    return sample_times(n_samples, fs, first_sample_time(data))


def sample_window(
    recording: EMGRecording,
    start_time: float | None,
    end_time: float | None,
    *,
    end_inclusive: bool = False,
) -> TimeWindow:
    """The samples of an EMG recording between two times.

    Times are on the clock of the recording, in seconds: 0 s is the first
    sample of the file. The window keeps the samples with
    ``start <= t < end``, or ``start <= t <= end`` with ``end_inclusive``
    (see `m3resp.processing.slicing.time_slice_indices`).

    Args:
        recording (EMGRecording): The loaded EMG recording.
        start_time (float | None): Start of the window, in seconds. None
            starts at the first sample.
        end_time (float | None): End of the window, in seconds. None ends at
            the last sample.
        end_inclusive (bool): Keep a sample at ``end_time``.

    Returns:
        TimeWindow: The kept samples.

    Raises:
        ValueError: If the window holds no sample.
    """

    return window_on_time_axis(
        own_times(recording),
        start_time,
        end_time,
        end_inclusive=end_inclusive,
        what="the EMG recording",
        sample_frequency=float(recording.data["metadata"]["fs"]),
    )


def keep_samples(recording: EMGRecording, start_index: int, end_index: int) -> None:
    """Keep samples `start_index` up to (not including) `end_index` of an EMG
    recording, in place.

    The samples are the last axis of the recording's array (channels by
    samples). A list stays a list. The time of the first sample
    (``metadata["first_time"]``) moves later by ``start_index / fs``, so the
    kept samples keep their times.

    Args:
        recording (EMGRecording): The recording to cut. It changes in place.
        start_index (int): Index of the first sample to keep.
        end_index (int): Index after the last sample to keep.
    """

    data = recording.data
    array = data["array"]
    kept = np.asarray(array)[..., start_index:end_index]
    data["array"] = kept.tolist() if isinstance(array, list) else kept
    metadata = dict(data.get("metadata") or {})
    if start_index and metadata.get("fs"):
        metadata[FIRST_TIME_KEY] = first_sample_time(data) + start_index / float(
            metadata["fs"]
        )
    data["metadata"] = metadata
    recording.raw = data["array"]
    recording.metadata = metadata
