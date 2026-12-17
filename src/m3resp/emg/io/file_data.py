"""``EMGFileData``: everything one EMG reader reads from one file."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from m3resp.data.event_data import EventData, IntervalData
from m3resp.data.signals import Signal


@dataclass
class EMGFileData:
    """The data of one EMG file, as read by a format reader.

    Every channel of the file is its own ``Signal`` in ``signals``, in file
    order, keyed by its label (``"EMGdi"``, ``"Paw"``, ...). A channel without
    a label is keyed ``"channel_<index>"``; a repeated label gets ``"_2"``,
    ``"_3"``, ... appended.

    Attributes:
        path (Path): The file that was read.
        file_format (str): The reader that read it: ``"poly5"``, ``"txt"``,
            ``"adi"``, ``"mat"``, ``"npy"``, ``"csv"``, or ``"custom"``.
        sample_frequency (float | None): Samples per second, in Hz. None when
            the file does not store it and none was given; the time axis of
            the Signals is then in samples, not seconds.
        signals (dict[str, Signal]): One Signal per channel.
        dataframe (pandas.DataFrame | None): The table as the reader read it,
            with the original column names.
        metadata (dict[str, Any]): File-level details from the reader
            (record id, recording name, ...).
        events (dict[str, EventData]): Marks of the device at single times,
            as in ``EITFileData.events``. The built-in readers read none; a
            custom reader can fill it.
        intervals (dict[str, IntervalData]): Stretches of time found by the
            device, as in ``EITFileData.intervals``. The built-in readers
            read none; a custom reader can fill it.
    """

    path: Path
    file_format: str
    sample_frequency: float | None
    signals: dict[str, Signal] = field(default_factory=dict)
    dataframe: pd.DataFrame | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    events: dict[str, EventData] = field(default_factory=dict)
    intervals: dict[str, IntervalData] = field(default_factory=dict)

    @property
    def labels(self) -> list[str]:
        """The channel keys, in file order."""
        return list(self.signals)

    def to_payload(self) -> dict[str, Any]:
        """The ``{"array", "dataframe", "metadata"}`` dict of the old readers.

        For code that still takes that form. ``array`` is channel-major,
        (n_channels, n_samples).
        """
        signals = list(self.signals.values())
        array = (
            np.vstack([signal.values for signal in signals])
            if signals
            else np.empty((0, 0))
        )
        metadata = {
            **self.metadata,
            "labels": [
                signal.metadata.get("label") or key
                for key, signal in self.signals.items()
            ],
            "units": [
                signal.metadata.get("recorded_unit", signal.unit) for signal in signals
            ],
        }
        if self.sample_frequency is not None:
            metadata["fs"] = self.sample_frequency
        return {"array": array, "dataframe": self.dataframe, "metadata": metadata}
