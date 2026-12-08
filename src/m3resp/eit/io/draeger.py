"""Read a Draeger ``.bin`` EIT file.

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
      `EventData`. The dictionary keys are labels such as
      ``"minvalues_draeger"``. The original writes the device maker in
      brackets (``"minvalues_(draeger)"``).
    - An event marker is an `Event` with the text as `label` and the number
      in `EventData.values`.
    - The breath minima and maxima and the event markers get the time of
      their frame, after the reader adds a day at midnight.
    - The error for a file of unknown size names the supported Draeger
      software versions, SW 1.2 and SW 1.3.
    - A breath flag other than -1, 0 or 1 gives one warning for each file,
      with the values and their number of frames.
    - The reader gives no global impedance waveform. The file holds none;
      ``global_impedance`` in ``m3resp.eit.processing`` sums the pixels.
    - The frames with a timing error are kept as the ``EventData``
      ``"timing_errors_draeger"``, and the file gives one warning with
      their number.
    - `_estimate_sample_frequency` is `estimate_sample_frequency` in
      `m3resp.data.time_axis`: 1 / the mean step of the frame times, rounded
      to 6 significant digits. The sample frequency comes only from the
      frame times.
    - Each Medibus waveform gets a category of the m3resp category tree
      (`MEDIBUS_CATEGORIES`), for example "airflow" for "flow".
    - Docstrings and comments are reworded.

The original copyright and license notices are retained per Apache-2.0 §4.
Full attribution notice: see top-level NOTICE.md.
---------------------------------------------------------------------------
"""

from __future__ import annotations

import mmap
import os
import sys
import warnings
from collections import Counter
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
from numpy.typing import NDArray

from m3resp.core.exceptions import DeviceFileWarning, TimingErrorWarning
from m3resp.data.event_data import EventData
from m3resp.data.events import Event
from m3resp.data.signals import Signal
from m3resp.data.time_axis import check_loaded_time_axis, estimate_sample_frequency
from m3resp.eit.io.binreader import BinReader
from m3resp.eit.io.file_data import TIMING_ERROR_CATEGORY, EITFileData

VENDOR = "draeger"

#: The category (`m3resp.data.categories`) of each Medibus waveform. The
#: field "gastric pressure/auxiliary pressure (pod)" can hold any pressure.
MEDIBUS_CATEGORIES: dict[str, str] = {
    "airway pressure": "airway_pressure",
    "airway pressure (pod)": "airway_pressure",
    "esophageal pressure (pod)": "esophageal_pressure",
    "transpulmonary pressure (pod)": "transpulmonary_pressure",
    "gastric pressure/auxiliary pressure (pod)": "pressure",
    "flow": "airflow",
    "volume": "volume",
    "CO2 (%)": "carbon_dioxide_percentage",
    "CO2 (kPa)": "partial_pressure_of_carbon_dioxide",
    "CO2 (mmHg)": "partial_pressure_of_carbon_dioxide",
}

#: The key of the frames with a timing error in ``EITFileData.events``.
TIMING_ERRORS_KEY = "timing_errors_draeger"

#: Medibus values below this number mean "not measured" and become NaN.
NAN_VALUE_INDICATOR = -1e30


def read_draeger(
    path: str | os.PathLike[str],
    *,
    first_frame: int = 0,
    max_n_frames: int | None = None,
) -> EITFileData:
    """Read one Draeger ``.bin`` file.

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
    volume and CO2), and leaves out the settings such as PEEP.

    The time in the file is the time of day. It starts again at 0 after
    midnight, so the reader adds a day at each such jump. The sample
    frequency is 1 / the mean step of the frame times, rounded to 6
    significant digits (``estimate_sample_frequency``).

    Args:
        path (str | os.PathLike[str]): The ``.bin`` file.
        first_frame (int): The index of the first frame to read, counted
            from 0.
        max_n_frames (int | None): The largest number of frames to read.
            ``None`` reads up to the end of the file.

    Returns:
        EITFileData: The pixel impedance, the Medibus waveforms, the
            breath minima and maxima found by the device, the
            event markers and the frames with a timing error. Time is in
            seconds of the day.

    Raises:
        OSError: If the file size is not a whole number of frames of a known
            format.
        ValueError: If ``first_frame`` is after the last frame, no frame is
            left to read, the time does not increase from frame to frame, or
            only one frame is read, which gives no sample frequency.

    Warns:
        DeviceFileWarning: If ``max_n_frames`` is more than the frames left
            after ``first_frame``, or a frame has a breath flag other than
            -1, 0 or 1.
        TimingErrorWarning: If one or more frames have a timing error.
        TimeAxisWarning: If the time axis has gaps, or steps that differ from the
            median step by more than 0.1 % (``check_loaded_time_axis``).
    """
    path = Path(path)
    file_size = path.stat().st_size

    frame_size: int
    medibus_fields: list[_MedibusField]

    # The file format is the one whose frame size divides the file size.
    for _file_format_data in _bin_file_formats.values():
        frame_size = _file_format_data["frame_size"]
        if file_size % frame_size == 0:
            medibus_fields = _file_format_data["medibus_fields"]
            break
    else:
        msg = (
            f"File size {file_size} of file {path!s} does not match the "
            "supported *.bin file formats. "
            "Files exported using SW 1.2 and SW 1.3 are supported.\n"
            "Make sure this is a valid and uncorrupted Dräger data file."
        )
        raise OSError(msg)
    total_frames = file_size // frame_size

    if (f0 := first_frame) > (fn := total_frames):
        msg = (
            f"Invalid input: `first_frame` ({f0}) is larger than the total "
            f"number of frames in the file ({fn})."
        )
        raise ValueError(msg)

    n_frames = min(
        total_frames - first_frame,
        max_n_frames if max_n_frames is not None else sys.maxsize,
    )
    if n_frames < 1:
        msg = f"No frames to load with `{first_frame=}` and `{max_n_frames=}`."
        raise ValueError(msg)

    if max_n_frames and max_n_frames != n_frames:
        msg = (
            f"The number of frames requested ({max_n_frames}) is larger "
            f"than the available number ({n_frames}) of frames after "
            f"the first frame selected ({first_frame}, total frames: "
            f"{total_frames}).\n {n_frames} frames will be loaded."
        )
        warnings.warn(msg, DeviceFileWarning, stacklevel=2)

    # The frame before the first frame is read too, only to see whether the
    # first frame starts a new event marker. Its data is not kept.
    load_dummy_frame = first_frame > 0
    first_frame_to_load = first_frame - 1 if load_dummy_frame else 0

    pixel_impedance = np.zeros((n_frames, 32, 32))
    time = np.zeros((n_frames,))
    events: list[tuple[int, int, str]] = []
    phases: list[tuple[int, int]] = []
    timing_errors: list[int] = []
    medibus_data = np.zeros((len(medibus_fields), n_frames), dtype=np.float32)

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
                phases,
                timing_errors,
                previous_marker,
            )

    _warn_unknown_phase_flags(phases, path)
    _warn_timing_errors(timing_errors, path)

    # The time of day starts again after 24 hours.
    time = np.unwrap(time, period=24 * 60 * 60)

    if not np.all(np.diff(time) > 0):
        msg = "The time axis is not strictly monotonically increasing."
        raise ValueError(msg)

    sample_frequency = estimate_sample_frequency(time, name=path.name)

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
    signals = _convert_medibus_data(
        medibus_data, medibus_fields, time, sample_frequency
    )

    marks = {
        "minvalues_draeger": _phase_events(phases, time, -1, "minvalue"),
        "maxvalues_draeger": _phase_events(phases, time, 1, "maxvalue"),
        "events_draeger": EventData(
            name="events_draeger",
            modality="eit",
            events=[
                Event(
                    name="event",
                    modality="eit",
                    time=float(time[frame_index]),
                    label=text,
                )
                for frame_index, _, text in events
            ],
            values=[marker for _, marker, _ in events],
            category="event",
            metadata={"description": "Events loaded from Draeger data"},
        ),
        TIMING_ERRORS_KEY: EventData(
            name=TIMING_ERRORS_KEY,
            modality="eit",
            events=[
                Event(name="timing_error", modality="eit", time=float(time[index]))
                for index in timing_errors
            ],
            category=TIMING_ERROR_CATEGORY,
            metadata={"description": "Frames with a timing error in Draeger data"},
        ),
    }

    check_loaded_time_axis(time, sample_frequency, name=path.name)

    return EITFileData(
        vendor=VENDOR,
        paths=(path,),
        sample_frequency=sample_frequency,
        pixel_impedance=pixel_signal,
        signals=signals,
        events=marks,
    )


def _phase_events(
    phases: list[tuple[int, int]], time: NDArray, flag: int, category: str
) -> EventData:
    """Return the times of one min/max flag value as ``EventData``.

    Only the frames whose flag equals ``flag`` give an event.

    Args:
        phases (list[tuple[int, int]]): Frame index and flag of each frame
            whose breath flag is not 0.
        time (NDArray): The frame times in seconds.
        flag (int): The flag to keep: -1 or 1.
        category (str): The category of the events: ``"minvalue"`` or
            ``"maxvalue"``.

    Returns:
        EventData: One event at the time of each frame with this flag.
    """
    kind = "Minimum" if flag == -1 else "Maximum"
    label = f"{category}s_draeger"
    return EventData(
        name=label,
        modality="eit",
        events=[
            Event(name=category, modality="eit", time=float(time[frame_index]))
            for frame_index, phase_flag in phases
            if phase_flag == flag
        ],
        category=category,
        metadata={"description": f"{kind} values detected by Draeger device."},
    )


def _convert_medibus_data(
    medibus_data: NDArray,
    medibus_fields: list[_MedibusField],
    time: NDArray,
    sample_frequency: float,
) -> dict[str, Signal]:
    """Turn the Medibus waveforms into ``Signal``s.

    Values below ``NAN_VALUE_INDICATOR`` become NaN, in ``medibus_data``
    itself. Only the fields marked ``continuous`` are kept.

    Args:
        medibus_data (NDArray): One row of float32 values per Medibus field.
        medibus_fields (list[_MedibusField]): Name, unit and kind of each row.
        time (NDArray): The frame times in seconds.
        sample_frequency (float): The sample frequency in Hz.

    Returns:
        dict[str, Signal]: One ``Signal`` per waveform, by field name.
    """
    signals: dict[str, Signal] = {}

    for field_info, data in zip(medibus_fields, medibus_data, strict=True):
        data[data < NAN_VALUE_INDICATOR] = np.nan
        if field_info.continuous:
            signals[field_info.signal_name] = Signal(
                values=data,
                time=time,
                sample_frequency=sample_frequency,
                unit=field_info.unit,
                name=field_info.signal_name,
                metadata={
                    "description": (
                        f"Continuous {field_info.signal_name} data loaded from file"
                    )
                },
                modality="ventilator",
                category=MEDIBUS_CATEGORIES.get(
                    field_info.signal_name, field_info.signal_name
                ),
                source=VENDOR,
            )

    return signals


def _read_frame(
    reader: BinReader,
    index: int,
    time: NDArray,
    pixel_impedance: NDArray,
    medibus_data: NDArray,
    n_medibus_fields: int,
    events: list[tuple[int, int, str]],
    phases: list[tuple[int, int]],
    timing_errors: list[int],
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
        events (list[tuple[int, int, str]]): Frame index, marker number and
            text of each new event marker; a new one is added here.
        phases (list[tuple[int, int]]): Frame index and flag of each frame
            whose breath flag is not 0: -1 for a breath minimum, 1 for a
            maximum, or a value with no known meaning. A new one is added
            here.
        timing_errors (list[int]): Frame index of each frame with a timing
            error; ``index`` is added here when this frame has one.
        previous_marker (int | None): The event marker of the frame before.

    Returns:
        int: The event marker of this frame.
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
    medibus_data[:, index] = frame_medibus_data

    # The event marker number stays the same until the next event. A higher
    # number than in the frame before starts a new event.
    if ((previous_marker is not None) and (event_marker > previous_marker)) or (
        index == 0 and event_text
    ):
        events.append((index, event_marker, event_text))
    if timing_error:
        timing_errors.append(index)
    if min_max_flag != 0:
        phases.append((index, min_max_flag))

    return event_marker


def _warn_unknown_phase_flags(phases: list[tuple[int, int]], path: Path) -> None:
    """Warn once if a breath flag is not -1, 0 or 1.

    The Draeger device marks a breath minimum with -1 and a maximum with 1.
    Frames with another flag value get no minimum or maximum event.

    Args:
        phases (list[tuple[int, int]]): Frame index and flag of each frame
            whose breath flag is not 0.
        path (Path): The file, for the warning text.

    Warns:
        DeviceFileWarning: If a flag is not -1, 0 or 1. The warning names each
            such value and its number of frames.
    """
    unknown = Counter(flag for _, flag in phases if flag not in (-1, 1))
    if not unknown:
        return
    counts = ", ".join(
        f"{flag} ({n} frame{'s' if n > 1 else ''})"
        for flag, n in sorted(unknown.items())
    )
    msg = (
        f"Unknown breath minimum/maximum flag values in {path.name}: {counts}. "
        "The known values are -1 (minimum), 0 (none) and 1 (maximum). "
        "These frames get no minimum or maximum event."
    )
    warnings.warn(msg, DeviceFileWarning, stacklevel=3)


def _warn_timing_errors(timing_errors: list[int], path: Path) -> None:
    """Warn once if one or more frames have a timing error.

    Args:
        timing_errors (list[int]): Frame index of each frame with a timing
            error.
        path (Path): The file, for the warning text.

    Warns:
        TimingErrorWarning: If ``timing_errors`` is not empty. The warning gives
            the number of frames.
    """
    if not timing_errors:
        return
    count = len(timing_errors)
    msg = (
        f"{count} frame{'s' if count > 1 else ''} in {path.name} "
        f"{'have' if count > 1 else 'has'} a timing error. Their times are in "
        f"the events {TIMING_ERRORS_KEY!r}."
    )
    warnings.warn(msg, TimingErrorWarning, stacklevel=3)


class _MedibusField(NamedTuple):
    """Name, unit and kind of one Medibus value.

    ``continuous`` is True for a waveform (a new value in each frame) and
    False for a setting or a value per breath.
    """

    signal_name: str
    unit: str
    continuous: bool


_bin_file_formats: dict[str, dict[str, Any]] = {
    "original": {
        "frame_size": 4358,
        "medibus_fields": [
            _MedibusField("airway pressure", "mbar", True),
            _MedibusField("flow", "L/min", True),
            _MedibusField("volume", "mL", True),
            _MedibusField("CO2 (%)", "%", True),
            _MedibusField("CO2 (kPa)", "kPa", True),
            _MedibusField("CO2 (mmHg)", "mmHg", True),
            _MedibusField("dynamic compliance", "mL/mbar", False),
            _MedibusField("resistance", "mbar/L/s", False),
            _MedibusField("r^2", "", False),
            _MedibusField("spontaneous inspiratory time", "s", False),
            _MedibusField("minimal pressure", "mbar", False),
            _MedibusField("P0.1", "mbar", False),
            _MedibusField("mean pressure", "mbar", False),
            _MedibusField("plateau pressure", "mbar", False),
            _MedibusField("PEEP", "mbar", False),
            _MedibusField("intrinsic PEEP", "mbar", False),
            _MedibusField("mandatory respiratory rate", "/min", False),
            _MedibusField("mandatory minute volume", "L/min", False),
            _MedibusField("peak inspiratory pressure", "mbar", False),
            _MedibusField("mandatory tidal volume", "L", False),
            _MedibusField("spontaneous tidal volume", "L", False),
            _MedibusField("trapped volume", "mL", False),
            _MedibusField("mandatory expiratory tidal volume", "mL", False),
            _MedibusField("spontaneous expiratory tidal volume", "mL", False),
            _MedibusField("mandatory inspiratory tidal volume", "mL", False),
            _MedibusField("tidal volume", "mL", False),
            _MedibusField("spontaneous inspiratory tidal volume", "mL", False),
            _MedibusField("negative inspiratory force", "mbar", False),
            _MedibusField("leak minute volume", "L/min", False),
            _MedibusField("leak percentage", "%", False),
            _MedibusField("spontaneous respiratory rate", "/min", False),
            _MedibusField("percentage of spontaneous minute volume", "%", False),
            _MedibusField("spontaneous minute volume", "L/min", False),
            _MedibusField("minute volume", "L/min", False),
            _MedibusField("airway temperature", "degrees C", False),
            _MedibusField("rapid shallow breating index", "1/min/L", False),
            _MedibusField("respiratory rate", "/min", False),
            _MedibusField("inspiratory:expiratory ratio", "", False),
            _MedibusField("CO2 flow", "mL/min", False),
            _MedibusField("dead space volume", "mL", False),
            _MedibusField(
                "percentage dead space of expiratory tidal volume", "%", False
            ),
            _MedibusField("end-tidal CO2", "%", False),
            _MedibusField("end-tidal CO2", "kPa", False),
            _MedibusField("end-tidal CO2", "mmHg", False),
            _MedibusField("fraction inspired O2", "%", False),
            _MedibusField("spontaneous inspiratory:expiratory ratio", "", False),
            _MedibusField("elastance", "mbar/L", False),
            _MedibusField("time constant", "s", False),
            _MedibusField(
                "ratio between upper 20% pressure range and total dynamic compliance",
                "",
                False,
            ),
            _MedibusField("end-inspiratory pressure", "mbar", False),
            _MedibusField("expiratory tidal volume", "mL", False),
            _MedibusField("time at low pressure", "s", False),
        ],
    },
    "pressure_pod": {
        "frame_size": 4382,
        "medibus_fields": [
            _MedibusField("airway pressure", "mbar", True),
            _MedibusField("flow", "L/min", True),
            _MedibusField("volume", "mL", True),
            _MedibusField("CO2 (%)", "%", True),
            _MedibusField("CO2 (kPa)", "kPa", True),
            _MedibusField("CO2 (mmHg)", "mmHg", True),
            _MedibusField("dynamic compliance", "mL/mbar", False),
            _MedibusField("resistance", "mbar/L/s", False),
            _MedibusField("r^2", "", False),
            _MedibusField("spontaneous inspiratory time", "s", False),
            _MedibusField("minimal pressure", "mbar", False),
            _MedibusField("P0.1", "mbar", False),
            _MedibusField("mean pressure", "mbar", False),
            _MedibusField("plateau pressure", "mbar", False),
            _MedibusField("PEEP", "mbar", False),
            _MedibusField("intrinsic PEEP", "mbar", False),
            _MedibusField("mandatory respiratory rate", "/min", False),
            _MedibusField("mandatory minute volume", "L/min", False),
            _MedibusField("peak inspiratory pressure", "mbar", False),
            _MedibusField("mandatory tidal volume", "L", False),
            _MedibusField("spontaneous tidal volume", "L", False),
            _MedibusField("trapped volume", "mL", False),
            _MedibusField("mandatory expiratory tidal volume", "mL", False),
            _MedibusField("spontaneous expiratory tidal volume", "mL", False),
            _MedibusField("mandatory inspiratory tidal volume", "mL", False),
            _MedibusField("tidal volume", "mL", False),
            _MedibusField("spontaneous inspiratory tidal volume", "mL", False),
            _MedibusField("negative inspiratory force", "mbar", False),
            _MedibusField("leak minute volume", "L/min", False),
            _MedibusField("leak percentage", "%", False),
            _MedibusField("spontaneous respiratory rate", "/min", False),
            _MedibusField("percentage of spontaneous minute volume", "%", False),
            _MedibusField("spontaneous minute volume", "L/min", False),
            _MedibusField("minute volume", "L/min", False),
            _MedibusField("airway temperature", "degrees C", False),
            _MedibusField("rapid shallow breating index", "1/min/L", False),
            _MedibusField("respiratory rate", "/min", False),
            _MedibusField("inspiratory:expiratory ratio", "", False),
            _MedibusField("CO2 flow", "mL/min", False),
            _MedibusField("dead space volume", "mL", False),
            _MedibusField(
                "percentage dead space of expiratory tidal volume", "%", False
            ),
            _MedibusField("end-tidal CO2", "%", False),
            _MedibusField("end-tidal CO2", "kPa", False),
            _MedibusField("end-tidal CO2", "mmHg", False),
            _MedibusField("fraction inspired O2", "%", False),
            _MedibusField("spontaneous inspiratory:expiratory ratio", "", False),
            _MedibusField("elastance", "mbar/L", False),
            _MedibusField("time constant", "s", False),
            _MedibusField(
                "ratio between upper 20% pressure range and total dynamic compliance",
                "",
                False,
            ),
            _MedibusField("end-inspiratory pressure", "mbar", False),
            _MedibusField("expiratory tidal volume", "mL", False),
            _MedibusField("high pressure", "mbar", False),
            _MedibusField("low pressure", "mbar", False),
            _MedibusField("time at low pressure", "s", False),
            _MedibusField("airway pressure (pod)", "mbar", True),
            _MedibusField("esophageal pressure (pod)", "mbar", True),
            _MedibusField("transpulmonary pressure (pod)", "mbar", True),
            _MedibusField("gastric pressure/auxiliary pressure (pod)", "mbar", True),
        ],
    },
}
