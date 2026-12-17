"""EMG modality containers."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import pandas as pd

from m3resp.data.event_data import EventData, IntervalData
from m3resp.data.signals import Signal
from m3resp.emg.io import EMGFileData, read_emg_file
from m3resp.modalities.time_window import TimeWindow

EMGLoader = Callable[..., EMGFileData]


@dataclass
class EMGRecording:
    """A loaded EMG recording: one raw Signal per channel, and device marks.

    As `EITRecording`: ``signals`` holds the channels in file order, keyed by
    label (see `EMGFileData`), ``events`` the marks of the device and
    ``intervals`` the stretches of time it found. The built-in readers fill
    only ``signals``; a custom reader can fill the others. Processing results
    are not stored here: they are in ``session.processed["emg"]`` and
    ``session.signals``.
    """

    path: Path
    file_format: str
    sample_frequency: float | None
    signals: dict[str, Signal] = field(default_factory=dict)
    dataframe: pd.DataFrame | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    events: dict[str, EventData] = field(default_factory=dict)
    intervals: dict[str, IntervalData] = field(default_factory=dict)

    @classmethod
    def from_file_data(cls, file_data: EMGFileData) -> EMGRecording:
        recording = cls(
            path=file_data.path,
            file_format=file_data.file_format,
            sample_frequency=file_data.sample_frequency,
        )
        recording.set_file_data(file_data)
        return recording

    def set_file_data(self, file_data: EMGFileData) -> None:
        """Replace the channels, table, details, marks and intervals with those of ``file_data``."""
        self.signals = dict(file_data.signals)
        self.dataframe = file_data.dataframe
        self.metadata = dict(file_data.metadata)
        self.events = dict(file_data.events)
        self.intervals = dict(file_data.intervals)
        self.sample_frequency = file_data.sample_frequency

    def to_file_data(self) -> EMGFileData:
        return EMGFileData(
            path=self.path,
            file_format=self.file_format,
            sample_frequency=self.sample_frequency,
            signals=dict(self.signals),
            dataframe=self.dataframe,
            metadata=dict(self.metadata),
            events=dict(self.events),
            intervals=dict(self.intervals),
        )

    @property
    def n_samples(self) -> int:
        """Samples per channel; 0 for a recording without channels."""
        first = next(iter(self.signals.values()), None)
        return 0 if first is None else len(first.values)


def load(
    path: str | Path,
    *,
    loader: Callable[..., Any] | None = None,
    **kwargs: Any,
) -> EMGRecording:
    """Load an EMG recording: one raw Signal per channel.

    Args:
        path (str | Path): The EMG file.
        loader (Callable | None): Replaces the file reader for this call;
            called as ``loader(path, **kwargs)``. Returns an ``EMGFileData``
            or the ``{"array", "metadata"}`` dict of the built-in readers.
            None: the reader for the file extension.
        **kwargs (Any): Passed to the reader, for example
            ``sample_frequency`` for files that store none.

    Returns:
        EMGRecording: The recording.
    """
    return EMGRecording.from_file_data(read_emg_file(path, loader=loader, **kwargs))


def sample_window(
    recording: EMGRecording, start_seconds: float, end_seconds: float | None
) -> TimeWindow:
    """The samples of an EMG recording between two times.

    Times are in seconds from the recording's first sample; ``end_seconds``
    None means up to the end.

    Raises:
        ValueError: If the recording has no sampling rate or no samples, or
            the window does not lie inside the recording.
    """
    if recording.sample_frequency is None:
        msg = "slice_emg: the EMG recording has no sampling rate."
        raise ValueError(msg)
    fs = float(recording.sample_frequency)
    n_samples = recording.n_samples
    if n_samples == 0:
        msg = "slice_emg: the EMG recording holds no samples."
        raise ValueError(msg)
    duration = n_samples / fs
    end = duration if end_seconds is None else float(end_seconds)
    start = float(start_seconds)
    if not 0.0 <= start < end <= duration:
        msg = (
            f"slice_emg: need 0 <= start < end <= {duration:.3f} s (the "
            f"recording's length); got start={start_seconds!r}, "
            f"end={end_seconds!r}."
        )
        raise ValueError(msg)
    start_index = round(start * fs)
    return TimeWindow(
        start_seconds=start,
        end_seconds=end,
        start_index=start_index,
        end_index=round(end * fs),
        n_samples=n_samples,
        shift_seconds=start_index / fs,
        sample_frequency=fs,
    )


def keep_samples(recording: EMGRecording, start_index: int, end_index: int) -> None:
    """Keep samples `start_index` up to (not including) `end_index` of every
    channel of an EMG recording, in place.

    Original times are kept, as `keep_frames` does for EIT: the first kept
    sample has the time it had before. `M3Session.slice_emg` moves the EMG
    start time later by the part cut off, and the shared clock subtracts the
    first time (`own_first_time`), so the recording stays lined up with the
    others. The table, when there is one, is cut the same way. Device marks
    and intervals are kept from the time of the first kept sample up to the
    time of the last one, as `keep_frames` keeps those of EIT.
    """
    from m3resp.eit.processing.slicing import slice_events, slice_intervals

    file_data = recording.to_file_data()
    file_data.signals = {
        key: _cut(signal, start_index, end_index)
        for key, signal in file_data.signals.items()
    }
    first_signal = next(iter(file_data.signals.values()), None)
    if first_signal is not None and len(first_signal.time):
        first, last = float(first_signal.time[0]), float(first_signal.time[-1])
        file_data.events = {
            key: slice_events(value, first, last)
            for key, value in file_data.events.items()
        }
        file_data.intervals = {
            key: slice_intervals(value, first, last)
            for key, value in file_data.intervals.items()
        }
    if file_data.dataframe is not None:
        file_data.dataframe = file_data.dataframe.iloc[
            start_index:end_index
        ].reset_index(drop=True)
    recording.set_file_data(file_data)


def _cut(signal: Signal, start_index: int, end_index: int) -> Signal:
    """Samples `start_index` up to `end_index` of a Signal, with their original times."""
    return replace(
        signal,
        values=signal.values[start_index:end_index].copy(),
        time=signal.time[start_index:end_index].copy(),
        metadata=dict(signal.metadata),
    )
