"""Read a Timpel ``.txt`` EIT file.

A Timpel file is text, with one frame per line and 1,030 numbers per line,
split by commas:

- columns 0 to 1023: the 32 by 32 image; -1000 means "no value" (NaN);
- column 1024: airway pressure (cmH2O);
- column 1025: flow (L/s);
- column 1026: volume (L);
- column 1027: 1 marks a breath minimum found by the device;
- column 1028: 1 marks a breath maximum found by the device;
- column 1029: 1 marks a QRS complex (a heart beat) found by the device.

The file holds no time. The time is the frame number divided by the sample
frequency (50 Hz). The reader also makes breaths from the minima and
maxima of the device.

---------------------------------------------------------------------------
Provenance
----------
Portions of this module are derived from eitprocessing.

    Source:     https://github.com/EIT-ALIVE/eitprocessing
    Revision:   m3resp-integration (6d6da6a825a08201ad01c0a7b68f4de07d4501f3),
                version 1.8.7
    Original:   eitprocessing/datahandling/loading/timpel.py::
                load_from_single_path, _make_breaths, TIMPEL_SAMPLE_FREQUENCY,
                _COLUMN_WIDTH, _NAN_VALUE
    Copyright:  Copyright (c) Netherlands eScience Center and Erasmus MC
    License:    Apache License, Version 2.0

Modified for M3RESP:
    - `load_from_single_path` is `read_timpel`. It returns an
      `EITFileData` of m3resp types: the pixel impedance and the waveforms are
      `Signal`s, the minima, maxima and QRS complexes are `EventData`, and
      the breaths are `BreathEvent`s in an `IntervalData`. The dictionary
      keys are the eitprocessing labels.
    - Bug fix: the text is read with `numpy.loadtxt(..., ndmin=2)`, and the
      "no frames" check comes before the column check. With 0 or 1 frames
      left after `first_frame`, `numpy.loadtxt` gives an array with fewer
      than 2 dimensions, and eitprocessing 1.8.7 stops with an IndexError.
      With the fix, 0 frames give the ValueError the original meant to give,
      and 1 frame is read.
    - Bug fix: when the cleaning of the minima leaves fewer than 2 minima,
      `_make_breaths` returns no breaths. eitprocessing 1.8.7 stops there
      with a ValueError (an empty list is unpacked); it returns no breaths
      when the file has fewer than 2 minima from the start.
    - The results for all other inputs are unchanged by the two fixes.
    - Docstrings and comments are reworded.

The original copyright and license notices are retained per Apache-2.0 §4.
Full attribution notice: see top-level NOTICE.md.
---------------------------------------------------------------------------
"""

from __future__ import annotations

import os
import warnings
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from m3resp.data.event_data import EventData, IntervalData
from m3resp.data.events import Event
from m3resp.data.signals import Signal
from m3resp.eit.io._shared import _make_breaths
from m3resp.eit.io.file_data import EITFileData

VENDOR = "timpel"

#: The number of values on each line.
_COLUMN_WIDTH = 1030

#: An image value that means "no value".
_NAN_VALUE = -1000

#: The sample frequency in Hz when none is given.
TIMPEL_SAMPLE_FREQUENCY = 50


def read_timpel(
    path: str | os.PathLike[str],
    *,
    sample_frequency: float | None = TIMPEL_SAMPLE_FREQUENCY,
    first_frame: int = 0,
    max_frames: int | None = None,
) -> EITFileData:
    """Read one Timpel ``.txt`` file.

    Args:
        path (str | os.PathLike[str]): The ``.txt`` file.
        sample_frequency (float | None): The sample frequency in Hz. ``None``
            or 0 uses 50 Hz.
        first_frame (int): The index of the first frame (line) to read,
            counted from 0. The time of that frame is
            ``first_frame / sample_frequency``.
        max_frames (int | None): The largest number of frames to read.
            ``None`` reads up to the end of the file.

    Returns:
        EITFileData: The pixel impedance, the global impedance, the airway pressure,
            flow and volume, the minima, maxima and QRS complexes found by
            the device, and the breaths made from the minima and maxima.
            Time is in seconds from the first line of the file.

    Raises:
        OSError: If the file is not text, or a line does not hold 1,030
            values.
        ValueError: If no frame is left after ``first_frame``, or the
            cleaned minima and maxima do not give one maximum per breath
            (see ``_make_breaths``).

    Warns:
        RuntimeWarning: If fewer than ``max_frames`` frames are left after
            ``first_frame``.
    """
    path = Path(path)
    sample_frequency = float(sample_frequency or TIMPEL_SAMPLE_FREQUENCY)

    try:
        # Bug fix (see Provenance): ndmin=2 keeps 0 or 1 lines as a table.
        data: NDArray = np.loadtxt(
            path,
            dtype=float,
            delimiter=",",
            skiprows=first_frame,
            max_rows=max_frames,
            ndmin=2,
        )
    except UnicodeDecodeError as e:
        msg = (
            f"File {path} could not be read as Timpel data.\n"
            "Make sure this is a valid and uncorrupted Timpel data file.\n"
            f"Original error message: {e}"
        )
        raise OSError(msg) from e

    if data.shape[0] == 0:
        msg = (
            f"Invalid input: `first_frame` {first_frame} is larger than the "
            "total number of frames in the file."
        )
        raise ValueError(msg)
    if data.shape[1] != _COLUMN_WIDTH:
        msg = (
            f"Input does not have a width of {_COLUMN_WIDTH} columns.\n"
            "Make sure this is a valid and uncorrupted Timpel data file."
        )
        raise OSError(msg)

    if max_frames and data.shape[0] == max_frames:
        nframes = max_frames
    else:
        if max_frames:
            warnings.warn(
                f"The number of frames requested ({max_frames}) is larger "
                f"than the available number ({data.shape[0]}) of frames after "
                f"the first frame selected ({first_frame}).\n"
                f"{data.shape[0]} frames have been loaded.",
                RuntimeWarning,
                stacklevel=2,
            )
        nframes = data.shape[0]

    # The time is made for all frames from the first line on, then cut.
    # Adding first_frame / sample_frequency to a shorter range gives other
    # rounding errors in the last digits.
    time = np.arange(nframes + first_frame) / sample_frequency
    time = time[first_frame:]

    pixel_impedance = data[:, :1024]
    pixel_impedance = np.reshape(pixel_impedance, (-1, 32, 32), order="C")

    pixel_impedance = np.where(pixel_impedance == _NAN_VALUE, np.nan, pixel_impedance)

    pixel_signal = Signal(
        values=pixel_impedance,
        time=time,
        sample_frequency=sample_frequency,
        name="raw",
        modality="eit",
        category="impedance",
        channel="pixel_impedance",
        source=VENDOR,
    )

    global_impedance = np.nansum(pixel_impedance, axis=(1, 2))
    signals = {
        "global_impedance_(raw)": Signal(
            values=global_impedance,
            time=time,
            sample_frequency=sample_frequency,
            unit="a.u.",
            name="Global impedance",
            metadata={"description": "Global impedance calculated from raw EIT data"},
            modality="eit",
            category="global_impedance",
            channel="global_impedance",
            source=VENDOR,
        ),
        "airway_pressure_(timpel)": _waveform(
            data[:, 1024],
            time,
            sample_frequency,
            unit="cmH2O",
            name="Airway pressure",
            category="pressure",
            description="Airway pressure measured by Timpel device",
        ),
        "flow_(timpel)": _waveform(
            data[:, 1025],
            time,
            sample_frequency,
            unit="L/s",
            name="Flow",
            category="flow",
            description="Flow measures by Timpel device",
        ),
        "volume_(timpel)": _waveform(
            data[:, 1026],
            time,
            sample_frequency,
            unit="L",
            name="Volume",
            category="volume",
            description="Volume measured by Timpel device",
        ),
    }

    min_indices = np.nonzero(data[:, 1027] == 1)[0]
    max_indices = np.nonzero(data[:, 1028] == 1)[0]
    qrs_indices = np.nonzero(data[:, 1029] == 1)[0]
    events = {
        "minvalues_(timpel)": _device_marks(
            time[min_indices],
            name="minvalues_(timpel)",
            category="minvalue",
            description="Minimum values detected by Timpel device.",
        ),
        "maxvalues_(timpel)": _device_marks(
            time[max_indices],
            name="maxvalues_(timpel)",
            category="maxvalue",
            description="Maximum values detected by Timpel device.",
        ),
        "qrscomplexes_(timpel)": _device_marks(
            time[qrs_indices],
            name="qrscomplexes_(timpel)",
            category="qrs_complex",
            description="QRS complexes detected by Timpel device",
        ),
    }

    breaths = _make_breaths(time, min_indices, max_indices, global_impedance)
    intervals = {
        "breaths_(timpel)": IntervalData(
            name="breaths_(timpel)",
            modality="eit",
            intervals=list(breaths),
            category="breaths",
            metadata={
                "description": "Breaths (Timpel)",
                "default_partial_inclusion": False,
            },
        )
    }

    return EITFileData(
        vendor=VENDOR,
        paths=(path,),
        sample_frequency=sample_frequency,
        pixel_impedance=pixel_signal,
        signals=signals,
        events=events,
        intervals=intervals,
    )


def _waveform(
    values: NDArray,
    time: NDArray,
    sample_frequency: float,
    *,
    unit: str,
    name: str,
    category: str,
    description: str,
) -> Signal:
    """Return one ventilator waveform of the file as a ``Signal``."""

    return Signal(
        values=values,
        time=time,
        sample_frequency=sample_frequency,
        unit=unit,
        name=name,
        metadata={"description": description},
        modality="ventilator",
        category=category,
        source=VENDOR,
    )


def _device_marks(
    times: NDArray, *, name: str, category: str, description: str
) -> EventData:
    """Return the times of one kind of device mark as ``EventData``."""

    return EventData(
        name=name,
        modality="eit",
        events=[
            Event(name=category, modality="eit", time=float(mark_time))
            for mark_time in times
        ],
        category=category,
        metadata={"description": description},
    )
