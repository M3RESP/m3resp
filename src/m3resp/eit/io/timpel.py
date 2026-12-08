"""Read a Timpel ``.txt`` EIT file.

---------------------------------------------------------------------------
Provenance
----------
Portions of this module are derived from eitprocessing.

    Source:     https://github.com/EIT-ALIVE/eitprocessing
    Revision:   m3resp-integration (6d6da6a825a08201ad01c0a7b68f4de07d4501f3),
                version 1.8.7
    Original:   eitprocessing/datahandling/loading/timpel.py::
                load_from_single_path, TIMPEL_SAMPLE_FREQUENCY,
                _COLUMN_WIDTH, _NAN_VALUE
    Copyright:  Copyright (c) Netherlands eScience Center and Erasmus MC
    License:    Apache License, Version 2.0

Modified for M3RESP:
    - `load_from_single_path` is `read_timpel`. It returns an
      `EITFileData` of m3resp types: the pixel impedance and the waveforms are
      `Signal`s, and the minima, maxima and QRS complexes are `EventData`.
      The dictionary keys are labels such as ``"airway_pressure_timpel"``
      and ``"minvalues_timpel"``. The original writes the device maker in
      brackets (``"minvalues_(timpel)"``).
    - The text is read with `numpy.loadtxt(..., ndmin=2)`, and the
      "no frames" check comes before the column check. So 0 frames left
      after `first_frame` give a ValueError, and 1 frame is read.
    - The reader gives no global impedance waveform. The file holds none;
      ``global_impedance`` in ``m3resp.eit.processing`` sums the pixels.
    - The reader gives no breaths. ``breaths_from_device_marks`` in
      ``m3resp.eit.processing`` makes breaths from the minima and maxima.
    - The waveforms get categories of the m3resp category tree:
      "airway_pressure", "airflow" and "volume".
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

from m3resp.core.exceptions import DeviceFileWarning
from m3resp.data.event_data import EventData
from m3resp.data.events import Event
from m3resp.data.signals import Signal
from m3resp.data.time_axis import check_loaded_time_axis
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
    max_n_frames: int | None = None,
) -> EITFileData:
    """Read one Timpel ``.txt`` file.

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
    frequency. ``breaths_from_device_marks`` in ``m3resp.eit.processing`` makes
    breaths from the minima and maxima of the device.

    Args:
        path (str | os.PathLike[str]): The ``.txt`` file.
        sample_frequency (float | None): The sample frequency in Hz. ``None``
            or 0 uses 50 Hz.
        first_frame (int): The index of the first frame (line) to read,
            counted from 0. The time of that frame is
            ``first_frame / sample_frequency``.
        max_n_frames (int | None): The largest number of frames to read.
            ``None`` reads up to the end of the file.

    Returns:
        EITFileData: The pixel impedance, the airway pressure, flow and
            volume, and the minima, maxima and QRS complexes found by the
            device. Time is in seconds from the first line of the file.

    Raises:
        OSError: If the file is not text, or a line does not hold 1,030
            values.
        ValueError: If no frame is left after ``first_frame``.

    Warns:
        DeviceFileWarning: If fewer than ``max_n_frames`` frames are left after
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
            max_rows=max_n_frames,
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

    if max_n_frames and data.shape[0] == max_n_frames:
        nframes = max_n_frames
    else:
        if max_n_frames:
            warnings.warn(
                f"The number of frames requested ({max_n_frames}) is larger "
                f"than the available number ({data.shape[0]}) of frames after "
                f"the first frame selected ({first_frame}).\n"
                f"{data.shape[0]} frames have been loaded.",
                DeviceFileWarning,
                stacklevel=2,
            )
        nframes = data.shape[0]

    # Frame k of the file is at k / sample_frequency seconds.
    time = (np.arange(nframes) + first_frame) / sample_frequency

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

    signals = {
        "airway_pressure_timpel": _waveform(
            data[:, 1024],
            time,
            sample_frequency,
            unit="cmH2O",
            name="Airway pressure",
            category="airway_pressure",
            description="Airway pressure measured by Timpel device",
        ),
        "flow_timpel": _waveform(
            data[:, 1025],
            time,
            sample_frequency,
            unit="L/s",
            name="Flow",
            category="airflow",
            description="Flow measures by Timpel device",
        ),
        "volume_timpel": _waveform(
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
        "minvalues_timpel": _device_marks(
            time[min_indices],
            name="minvalues_timpel",
            category="minvalue",
            description="Minimum values detected by Timpel device.",
        ),
        "maxvalues_timpel": _device_marks(
            time[max_indices],
            name="maxvalues_timpel",
            category="maxvalue",
            description="Maximum values detected by Timpel device.",
        ),
        "qrscomplexes_timpel": _device_marks(
            time[qrs_indices],
            name="qrscomplexes_timpel",
            category="qrs_complex",
            description="QRS complexes detected by Timpel device",
        ),
    }

    check_loaded_time_axis(time, sample_frequency, name=path.name)

    return EITFileData(
        vendor=VENDOR,
        paths=(path,),
        sample_frequency=sample_frequency,
        pixel_impedance=pixel_signal,
        signals=signals,
        events=events,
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
