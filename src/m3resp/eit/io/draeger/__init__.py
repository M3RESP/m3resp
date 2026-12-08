"""Read a Draeger ``.bin`` EIT file.

A Draeger file is a row of frames of the same size. Each frame holds:

- the time, as a fraction of a day;
- one 32 by 32 image of the impedance;
- a flag that marks a breath minimum (-1) or maximum (1) found by the device;
- an event marker number and a text of 30 characters, set by the user;
- a timing error flag;
- the Medibus values, which the ventilator sends to the EIT device.

The frame size tells the file format. An "original" frame (4,358 bytes)
holds 52 Medibus values. A "pressure pod" frame (4,382 bytes) holds 58: the
pod adds the airway, esophageal, transpulmonary and gastric pressure. The
reader keeps the Medibus values that change in each frame (pressure, flow,
volume and CO2). It reads the other Medibus values (settings such as PEEP)
and does not keep them.

---------------------------------------------------------------------------
Provenance
----------
Portions of this module are derived from eitprocessing.

    Source:     https://github.com/EIT-ALIVE/eitprocessing
    Revision:   m3resp-integration (6d6da6a825a08201ad01c0a7b68f4de07d4501f3),
                version 1.8.7
    Original:   eitprocessing/datahandling/loading/draeger.py::
                load_from_single_path, _estimate_sample_frequency,
                _convert_medibus_data, _read_frame, _MedibusField,
                _bin_file_formats
    Copyright:  Copyright (c) Netherlands eScience Center and Erasmus MC
    License:    Apache License, Version 2.0

Modified for M3RESP:
    - `load_from_single_path` is `read_draeger`. It returns an
      `EITFileData` of m3resp types: the pixel impedance and the waveforms are
      `Signal`s, the breath minima and maxima and the event markers are
      `EventData`. The dictionary keys are the eitprocessing labels.
    - An event marker is an `Event` with the text as `label` and the number
      in `EventData.values`.
    - Docstrings and comments are reworded.

The original copyright and license notices are retained per Apache-2.0 §4.
Full attribution notice: see top-level NOTICE.md.
---------------------------------------------------------------------------
"""

from __future__ import annotations

import math
import mmap
import os
import sys
import warnings
from pathlib import Path
from typing import Literal
from warnings import catch_warnings

import numpy as np
import scipy as sp
from numpy.typing import NDArray

from m3resp.data.event_data import EventData, IntervalData
from m3resp.data.events import Event
from m3resp.data.signals import Signal
from m3resp.eit.io._shared import _make_breaths
from m3resp.eit.io.binreader import BinReader
from m3resp.eit.io.draeger._medibus import (
    _convert_medibus_data,
    _get_medibus_info,
    _MedibusField,
)
from m3resp.eit.io.file_data import EITFileData

VENDOR = "draeger"

#: The estimated sample frequency is rounded to this number of digits.
SAMPLE_FREQUENCY_ESTIMATION_PRECISION = 4


def read_draeger(
    path: str | os.PathLike[str],
    *,
    sample_frequency: float | None = None,
    first_frame: int = 0,
    max_frames: int | None = None,
) -> EITFileData:
    """Read one Draeger ``.bin`` file.

    The time in the file is the time of day. It starts again at 0 after
    midnight, so the reader adds a day at each such jump. The sample
    frequency comes from a straight line fit of time against frame number,
    rounded to 4 digits.

    Args:
        path (str | os.PathLike[str]): The ``.bin`` file.
        sample_frequency (float | None): The sample frequency in Hz. If it
            differs from the estimate by more than 1 in 10,000, a warning is
            given, and this value is used. ``None`` uses the estimate.
        first_frame (int): The index of the first frame to read, counted
            from 0.
        max_frames (int | None): The largest number of frames to read.
            ``None`` reads up to the end of the file.

    Returns:
        EITFileData: The pixel impedance, the global impedance, the Medibus
            waveforms, the breath minima and maxima found by the device and
            the event markers. Time is in seconds of the day.

    Raises:
        OSError: If the file size is not a whole number of frames of a known
            format.
        ValueError: If ``first_frame`` is after the last frame, no frame is
            left to read, the time does not increase from frame to frame, or
            the sample frequency cannot be estimated and none is given.
        TypeError: If ``sample_frequency`` is not a number.

    Warns:
        RuntimeWarning: If ``max_frames`` is more than the frames left after
            ``first_frame``, a frame has a timing error, or the given sample
            frequency differs from the estimate.
    """
    path = Path(path)
    file_size = path.stat().st_size

    frame_size: int
    medibus_fields: list[_MedibusField]

    try:
        medibus_fields, frame_size = _get_medibus_info(file_size)
    except ValueError as e:
        msg = (
            f"File size {file_size} of file {path!s} does not match the "
            "supported *.bin file formats.\n"
            "Currently this package does not support loading files containing "
            "esophageal pressure or other non-standard data. "
            "Make sure this is a valid and uncorrupted Dräger data file."
        )
        raise OSError(msg) from e

    total_frames = file_size // frame_size

    if (f0 := first_frame) > (fn := total_frames):
        msg = (
            f"Invalid input: `first_frame` ({f0}) is larger than the total "
            f"number of frames in the file ({fn})."
        )
        raise ValueError(msg)

    n_frames = min(
        total_frames - first_frame,
        max_frames if max_frames is not None else sys.maxsize,
    )
    if n_frames < 1:
        msg = f"No frames to load with `{first_frame=}` and `{max_frames=}`."
        raise ValueError(msg)

    if max_frames and max_frames != n_frames:
        msg = (
            f"The number of frames requested ({max_frames}) is larger "
            f"than the available number ({n_frames}) of frames after "
            f"the first frame selected ({first_frame}, total frames: "
            f"{total_frames}).\n {n_frames} frames will be loaded."
        )
        warnings.warn(msg, RuntimeWarning, stacklevel=2)

    # The frame before the first frame is read too, only to see whether the
    # first frame starts a new event marker. Its data is not kept.
    load_dummy_frame = first_frame > 0
    first_frame_to_load = first_frame - 1 if load_dummy_frame else 0

    pixel_impedance = np.zeros((n_frames, 32, 32))
    time = np.zeros((n_frames,))
    events: list[tuple[float, int, str]] = []
    min_indices: list[int] = []
    max_indices: list[int] = []
    medibus_data = np.zeros((n_frames, len(medibus_fields)), dtype=np.float32)

    with (
        open(path, "rb") as fo,
        mmap.mmap(fo.fileno(), length=0, access=mmap.ACCESS_READ) as fh,
    ):
        fh.seek(first_frame_to_load * frame_size)
        reader = BinReader(fh)
        previous_marker = None

        first_index = -1 if load_dummy_frame else 0
        for index in range(first_index, n_frames):
            previous_marker = _read_frame(
                reader,
                index,
                time,
                pixel_impedance,
                medibus_data,
                len(medibus_fields),
                events,
                min_indices,
                max_indices,
                previous_marker,
            )

    # The time of day starts again after 24 hours.
    time = np.unwrap(time, period=24 * 60 * 60)

    if not np.all(np.diff(time) > 0):
        msg = "The time axis is not strictly monotonically increasing."
        raise ValueError(msg)

    signals: dict[str, Signal] = {}
    eventdata: dict[str, EventData] = {}

    sample_frequency = _estimate_sample_frequency(time, sample_frequency)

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
    signals["global_impedance_(raw)"] = Signal(
        values=global_impedance,
        time=time,
        sample_frequency=sample_frequency,
        unit="a.u.",
        name="Global impedance (raw)",
        modality="eit",
        category="impedance",
        channel="global_impedance",
        source=VENDOR,
    )

    breaths = _make_breaths(
        time,
        np.array(min_indices),
        np.array(max_indices),
        global_impedance,
        signal=signals["global_impedance_(raw)"],
    )
    eventdata["breaths_(draeger)"] = IntervalData(
        name="breaths_(draeger)",
        modality="eit",
        intervals=list(breaths),
        category="breaths",
        metadata={
            "description": "Breaths (Dräger)",
            "default_partial_inclusion": False,
        },
    )

    eventdata |= {
        "minvalues_(draeger)": _phase_events(time[min_indices], "Minimum", "minvalue"),
        "maxvalues_(draeger)": _phase_events(time[max_indices], "Maximum", "maxvalue"),
        "events_(draeger)": EventData(
            name="events_(draeger)",
            modality="eit",
            events=[
                Event(name="event", modality="eit", time=event_time, label=text)
                for event_time, _, text in events
            ],
            values=[marker for _, marker, _ in events],
            category="event",
            metadata={"description": "Events loaded from Draeger data"},
        ),
    }

    medibus_signals, medibus_events, medibus_intervals = _convert_medibus_data(
        medibus_data, medibus_fields, time, sample_frequency, breaths
    )
    signals |= medibus_signals
    eventdata |= medibus_events

    return EITFileData(
        vendor=VENDOR,
        paths=(path,),
        sample_frequency=sample_frequency,
        pixel_impedance=pixel_signal,
        signals=signals,
        events=eventdata,
        intervals=medibus_intervals,
    )


def _phase_events(
    phase_times: list[float], kind: Literal["Minimum", "Maximum"], category: str
) -> EventData:
    """Return the times of one min/max flag value as ``EventData``."""

    label = f"{category}s_(draeger)"
    return EventData(
        name=label,
        modality="eit",
        events=[
            Event(name=category, modality="eit", time=float(phase_time))
            for phase_time in phase_times
        ],
        category=category,
        metadata={"description": f"{kind} values detected by Draeger device."},
    )


def _estimate_sample_frequency(
    time: np.ndarray, sample_frequency: float | None
) -> float:
    """Estimate the sample frequency from the time, and compare it with the given one.

    Args:
        time (np.ndarray): The frame times in seconds.
        sample_frequency (float | None): The sample frequency the user gave,
            in Hz, or ``None``.

    Returns:
        float: The given sample frequency, or else the estimate rounded to
            4 digits.

    Raises:
        ValueError: If the estimate fails (too few frames) and no sample
            frequency is given.
        TypeError: If ``sample_frequency`` is not a number.

    Warns:
        RuntimeWarning: If the estimate fails and a sample frequency is
            given, or the given value differs from the estimate by more
            than 1 in 10,000.
    """
    with catch_warnings():
        warnings.filterwarnings("ignore", category=RuntimeWarning)
        unrounded_estimated_sample_frequency = (
            1 / sp.stats.linregress(np.arange(len(time)), time).slope
        )

    if np.isnan(unrounded_estimated_sample_frequency):
        msg = (
            "Could not estimate sample frequency from time axis, "
            f"which could be due to too few data points ({len(time)})."
        )
        if sample_frequency is not None:
            warnings.warn(msg, RuntimeWarning, stacklevel=2)
            return float(sample_frequency)

        raise ValueError(msg)

    # Round to a number of digits, counted from the first digit that is not 0.
    estimated_sample_frequency = round(
        unrounded_estimated_sample_frequency,
        -math.ceil(np.log10(abs(unrounded_estimated_sample_frequency)))
        + SAMPLE_FREQUENCY_ESTIMATION_PRECISION,
    )

    if sample_frequency is None:
        return float(estimated_sample_frequency)
    if not isinstance(sample_frequency, (int, float)):
        msg = (
            f"Provided sample frequency has invalid type {type(sample_frequency)}; "
            "should be int or float."
        )
        raise TypeError(msg)

    if not np.isclose(
        sample_frequency,
        unrounded_estimated_sample_frequency,
        rtol=10**-SAMPLE_FREQUENCY_ESTIMATION_PRECISION,
        atol=0,
    ):
        digits = SAMPLE_FREQUENCY_ESTIMATION_PRECISION + 2
        msg = (
            "Provided sample frequency "
            f"({sample_frequency:.{digits}f} Hz) "
            "does not match the estimated sample frequency "
            f"({unrounded_estimated_sample_frequency:.{digits}f} Hz) "
            f"within {SAMPLE_FREQUENCY_ESTIMATION_PRECISION} digits. "
            "Note that the estimate might not be as accurate for very short signals."
        )
        warnings.warn(msg, RuntimeWarning, stacklevel=2)

    return float(sample_frequency)


def _read_frame(
    reader: BinReader,
    index: int,
    time: NDArray,
    pixel_impedance: NDArray,
    medibus_data: NDArray,
    n_medibus_fields: int,
    events: list[tuple[float, int, str]],
    min_indices: list[int],
    max_indices: list[int],
    previous_marker: int | None,
) -> int:
    """Read one frame and store its data at ``index``.

    With a negative ``index`` nothing is stored. In both cases the event
    marker of the frame is returned.

    Args:
        reader (BinReader): The reader, at the start of the frame.
        index (int): Where to store the frame, or -1 to store nothing.
        time (NDArray): Frame times in seconds; ``time[index]`` is set.
        pixel_impedance (NDArray): Images; ``pixel_impedance[index]`` is set.
        medibus_data (NDArray): Medibus values; ``medibus_data[:, index]`` is
            set.
        n_medibus_fields (int): The number of Medibus values in a frame.
        events (list[tuple[float, int, str]]): Time, marker number and text
            of each new event marker; a new one is added here.
        phases (list[tuple[float, int]]): Time and flag of each breath
            minimum (-1) or maximum (1); a new one is added here.
        previous_marker (int | None): The event marker of the frame before.

    Returns:
        int: The event marker of this frame.

    Warns:
        RuntimeWarning: If the frame has a timing error.
    """
    frame_time = reader.float64() * 24 * 60 * 60
    _ = reader.float32()
    frame_pixel_impedance = reader.npfloat32(length=1024)
    frame_pixel_impedance = np.reshape(frame_pixel_impedance, (32, 32), "C")
    min_max_flag = reader.int32()
    event_marker = reader.int32()
    event_text = reader.string(length=30)
    timing_error = reader.int32()

    frame_medibus_data = reader.npfloat32(length=n_medibus_fields)

    if index < 0:
        return event_marker

    time[index] = frame_time
    pixel_impedance[index, :, :] = frame_pixel_impedance
    medibus_data[index, :] = frame_medibus_data

    # The event marker number stays the same until the next event. A higher
    # number than in the frame before starts a new event.
    if ((previous_marker is not None) and (event_marker > previous_marker)) or (
        index == 0 and event_text
    ):
        events.append((frame_time, event_marker, event_text))
    if timing_error:
        warnings.warn(
            "A timing error was encountered during loading.",
            RuntimeWarning,
            stacklevel=2,
        )

    if min_max_flag == 1:
        max_indices.append(index)
    elif min_max_flag == -1:
        min_indices.append(index)

    return event_marker
