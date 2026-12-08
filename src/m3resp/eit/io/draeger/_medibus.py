import itertools
from collections.abc import Callable
from typing import Any, Literal, NamedTuple

import numpy as np
from numpy.typing import NDArray

from m3resp.data.event_data import EventData, IntervalData
from m3resp.data.events import BreathEvent, Event
from m3resp.data.signals import Signal

VENDOR = "draeger"

#: Medibus values that are true using the function and comparator value mean
# "not measured" and become NaN.
NAN_VALUE_INDICATORS: list[tuple[Callable, float]] = [
    (np.less, -1e30),
    (np.equal, -1000.0),
]


class _MedibusField(NamedTuple):
    """Name, unit and kind of one Medibus value.

    `timing` indicates how often the value appears.
      - 'continuous' is a new value at each timepoint (i.e., waveforms)
      - 'per breath (insp)' is measured after an inspiration ends
      - 'per breath (exp)' is measured after an expiration ends
      - 'timed' is polled at regular intervals
      - 'sparse' is only provided after a maneuver was performed
      - 'unknown' is not currently known, and is treated as a continuous stream
        of data
    """

    signal_name: str
    unit: str | None
    timing: Literal[
        "continuous",
        "per breath (insp)",
        "per breath (exp)",
        "timed",
        "sparse",
        "unknown",
    ]


def _convert_medibus_data(
    medibus_data: NDArray,
    medibus_fields: list[_MedibusField],
    time: NDArray,
    sample_frequency: float,
    breaths: list[BreathEvent],
) -> (dict[str, Signal], dict[str, EventData]):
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
    eventdata: dict[str, EventData] = {}
    intervaldata: dict[str, IntervalData] = {}

    breath_extremum_indices = [b.extremum_index for b in breaths]
    breath_end_indices = [b.end_index for b in breaths]

    for func, value in NAN_VALUE_INDICATORS:
        medibus_data[func(medibus_data, value)] = np.nan

    timed_value_indices = _get_timed_value_indices(medibus_fields, medibus_data)

    for field_info, data in zip(medibus_fields, medibus_data.T, strict=True):
        signal_name = f"{field_info.signal_name} (draeger)"

        valid = ~np.isnan(data)
        if not np.any(valid):
            continue

        if field_info.timing.startswith("per breath"):
            if field_info.timing == "per breath (exp)":
                # value _after_ breath ends, at the extremum of the next breath
                intervals = breaths[:-1]
                values = data[breath_extremum_indices[1:]]
            elif field_info.timing == "per breath (insp)":
                # value at end of breath, _after_ inspiration ends
                intervals = breaths
                values = data[breath_end_indices]

            is_nonnan = ~np.isnan(values)

            intervaldata[signal_name] = IntervalData(
                name=signal_name,
                modality="ventilator",
                unit=field_info.unit,
                intervals=list(itertools.compress(intervals, is_nonnan)),
                values=values[is_nonnan],
            )

        elif field_info.timing in ("sparse",):
            # force the first value to be lower than any, resulting in a
            # positive first diff
            previous = np.concat([[np.nan], data[:-1]])
            value_change_indices = valid & ~(data == previous)
            eventdata[signal_name] = EventData(
                name=signal_name,
                modality="ventilator",
                events=[
                    Event(
                        name=f"{signal_name} event",
                        modality="ventilator",
                        time=float(t),
                    )
                    for t in time[value_change_indices]
                ],
                values=data[value_change_indices],
                unit=field_info.unit,
            )

        elif field_info.timing == "timed":
            values = data[timed_value_indices]
            time_ = time[timed_value_indices]
            is_nonnan = ~np.isnan(values)
            eventdata[signal_name] = EventData(
                name=signal_name,
                modality="ventilator",
                events=[
                    Event(
                        time=float(t),
                        modality="ventilator",
                        name=f"{signal_name} event",
                    )
                    for t in time_[is_nonnan]
                ],
                values=values[is_nonnan],
                category=field_info.signal_name,
            )
        else:
            ## Continuous data or stream of non-continuous data of unknown timing
            if field_info.timing == "unknown":
                signal_name = f"{field_info.signal_name} stream (draeger)"

            signals[signal_name] = Signal(
                values=data,
                time=time,
                sample_frequency=sample_frequency,
                unit=field_info.unit,
                name=signal_name,
                metadata={
                    "description": (f"Continuous {signal_name} data loaded from file")
                },
                modality="ventilator",
                category=field_info.signal_name,
                source=VENDOR,
            )

    return signals, eventdata, intervaldata


def _get_timed_value_indices(
    medibus_fields: list[_MedibusField], medibus_data: np.NDArray
) -> np.NDArray[bool]:
    """Return the indices at which at least one of the timed fields is updated."""
    is_timed = [f.timing == "timed" for f in medibus_fields]
    timed_data = medibus_data[:, is_timed]
    new_row = np.full((1, timed_data.shape[1]), np.nan, dtype=timed_data.dtype)
    previous = np.concatenate([new_row, timed_data[:-1, :]])
    return np.any(~np.isnan(timed_data) & ~(timed_data == previous), axis=1)


def _get_medibus_info(
    file_size: int,
) -> tuple[list[_MedibusField], int]:
    """Return a list of Medibus fields and the frame size of the bin file.

    The file format is the one whose frame size divides the file size.
    """
    for _file_format_data in _bin_file_formats:
        frame_size = _file_format_data["frame_size"]
        if file_size % frame_size == 0:
            return _file_format_data["medibus_fields"], frame_size

    raise ValueError("No BIN file format matching file size '{file_size}' found.")


_bin_file_formats: list[dict[str, Any]] = [
    {
        "format": 51,
        "frame_size": 4358,
        "medibus_fields": [
            _MedibusField("airway pressure", "mbar", "continuous"),
            _MedibusField("flow", "L/min", "continuous"),
            _MedibusField("volume", "mL", "continuous"),
            _MedibusField("CO2 (%)", "%", "continuous"),
            _MedibusField("CO2 (kPa)", "kPa", "continuous"),
            _MedibusField("CO2 (mmHg)", "mmHg", "continuous"),
            _MedibusField("dynamic compliance", "mL/mbar", "per breath (insp)"),
            _MedibusField("resistance", "mbar/L/s", "per breath (insp)"),
            _MedibusField("r^2", None, "per breath (insp)"),
            _MedibusField("spontaneous inspiratory time", "s", "per breath (exp)"),
            _MedibusField("minimal pressure", "mbar", "per breath (exp)"),
            _MedibusField("P0.1", "mbar", "sparse"),
            _MedibusField("mean pressure", "mbar", "unknown"),
            _MedibusField("plateau pressure", "mbar", "unknown"),
            _MedibusField("PEEP", "mbar", "per breath (exp)"),
            _MedibusField("intrinsic PEEP", "mbar", "unknown"),
            _MedibusField("mandatory respiratory rate", "/min", "timed"),
            _MedibusField("mandatory minute volume", "L/min", "timed"),
            _MedibusField("peak inspiratory pressure", "mbar", "per breath (exp)"),
            _MedibusField("mandatory tidal volume", "L", "per breath (exp)"),
            _MedibusField("spontaneous tidal volume", "L", "per breath (exp)"),
            _MedibusField("trapped volume", "mL", "unknown"),
            _MedibusField(
                "mandatory expiratory tidal volume", "mL", "per breath (exp)"
            ),
            _MedibusField(
                "spontaneous expiratory tidal volume", "mL", "per breath (exp)"
            ),
            _MedibusField(
                "mandatory inspiratory tidal volume", "mL", "per breath (exp)"
            ),
            _MedibusField("tidal volume", "mL", "per breath (exp)"),
            _MedibusField(
                "spontaneous inspiratory tidal volume", "mL", "per breath (exp)"
            ),
            _MedibusField("negative inspiratory force", "mbar", "sparse"),
            _MedibusField("leak minute volume", "L/min", "timed"),
            _MedibusField("leak percentage", "%", "timed"),
            _MedibusField("spontaneous respiratory rate", "/min", "timed"),
            _MedibusField("percentage of spontaneous minute volume", "%", "timed"),
            _MedibusField("spontaneous minute volume", "L/min", "timed"),
            _MedibusField("minute volume", "L/min", "timed"),
            _MedibusField("airway temperature", "degrees C", "unknown"),
            _MedibusField(
                "rapid shallow breating index", "1/min/L", "per breath (exp)"
            ),
            _MedibusField("respiratory rate", "/min", "timed"),
            _MedibusField("inspiratory:expiratory ratio", None, "unknown"),
            _MedibusField("CO2 flow", "mL/min", "unknown"),
            _MedibusField("dead space volume", "mL", "unknown"),
            _MedibusField(
                "percentage dead space of expiratory tidal volume", "%", "unknown"
            ),
            _MedibusField("end-tidal CO2", "%", "unknown"),
            _MedibusField("end-tidal CO2", "kPa", "unknown"),
            _MedibusField("end-tidal CO2", "mmHg", "unknown"),
            _MedibusField("fraction inspired O2", "%", "timed"),
            _MedibusField(
                "spontaneous inspiratory:expiratory ratio", "", "per breath (exp)"
            ),
            _MedibusField("elastance", "mbar/L", "per breath (insp)"),
            _MedibusField("time constant", "s", "per breath (insp)"),
            _MedibusField(
                "ratio between upper 20% pressure range and total dynamic compliance",
                "",
                "per breath (insp)",
            ),
            _MedibusField("end-inspiratory pressure", "mbar", "unknown"),
            _MedibusField("expiratory tidal volume", "mL", "per breath (exp)"),
            _MedibusField("time at low pressure", "s", "unknown"),
        ],
    },
    {
        "format": None,
        "frame_size": 4382,
        "medibus_fields": [
            _MedibusField("airway pressure", "mbar", "continuous"),
            _MedibusField("flow", "L/min", "continuous"),
            _MedibusField("volume", "mL", "continuous"),
            _MedibusField("CO2 (%)", "%", "continuous"),
            _MedibusField("CO2 (kPa)", "kPa", "continuous"),
            _MedibusField("CO2 (mmHg)", "mmHg", "continuous"),
            _MedibusField("dynamic compliance", "mL/mbar", "per breath (insp)"),
            _MedibusField("resistance", "mbar/L/s", "per breath (insp)"),
            _MedibusField("r^2", None, "per breath (insp)"),
            _MedibusField("spontaneous inspiratory time", "s", "per breath (exp)"),
            _MedibusField("minimal pressure", "mbar", "per breath (exp)"),
            _MedibusField("P0.1", "mbar", "sparse"),
            _MedibusField("mean pressure", "mbar", "unknown"),
            _MedibusField("plateau pressure", "mbar", "unknown"),
            _MedibusField("PEEP", "mbar", "per breath (exp)"),
            _MedibusField("intrinsic PEEP", "mbar", "unknown"),
            _MedibusField("mandatory respiratory rate", "/min", "timed"),
            _MedibusField("mandatory minute volume", "L/min", "timed"),
            _MedibusField("peak inspiratory pressure", "mbar", "per breath (exp)"),
            _MedibusField("mandatory tidal volume", "L", "per breath (exp)"),
            _MedibusField("spontaneous tidal volume", "L", "per breath (exp)"),
            _MedibusField("trapped volume", "mL", "unknown"),
            _MedibusField(
                "mandatory expiratory tidal volume", "mL", "per breath (exp)"
            ),
            _MedibusField(
                "spontaneous expiratory tidal volume", "mL", "per breath (exp)"
            ),
            _MedibusField(
                "mandatory inspiratory tidal volume", "mL", "per breath (exp)"
            ),
            _MedibusField("tidal volume", "mL", "per breath (exp)"),
            _MedibusField(
                "spontaneous inspiratory tidal volume", "mL", "per breath (exp)"
            ),
            _MedibusField("negative inspiratory force", "mbar", "sparse"),
            _MedibusField("leak minute volume", "L/min", "timed"),
            _MedibusField("leak percentage", "%", "timed"),
            _MedibusField("spontaneous respiratory rate", "/min", "timed"),
            _MedibusField("percentage of spontaneous minute volume", "%", "timed"),
            _MedibusField("spontaneous minute volume", "L/min", "timed"),
            _MedibusField("minute volume", "L/min", "timed"),
            _MedibusField("airway temperature", "degrees C", "unknown"),
            _MedibusField(
                "rapid shallow breating index", "1/min/L", "per breath (exp)"
            ),
            _MedibusField("respiratory rate", "/min", "timed"),
            _MedibusField("inspiratory:expiratory ratio", None, "unknown"),
            _MedibusField("CO2 flow", "mL/min", "unknown"),
            _MedibusField("dead space volume", "mL", "unknown"),
            _MedibusField(
                "percentage dead space of expiratory tidal volume", "%", "unknown"
            ),
            _MedibusField("end-tidal CO2", "%", "unknown"),
            _MedibusField("end-tidal CO2", "kPa", "unknown"),
            _MedibusField("end-tidal CO2", "mmHg", "unknown"),
            _MedibusField("fraction inspired O2", "%", "timed"),
            _MedibusField(
                "spontaneous inspiratory:expiratory ratio", "", "per breath (exp)"
            ),
            _MedibusField("elastance", "mbar/L", "per breath (insp)"),
            _MedibusField("time constant", "s", "per breath (insp)"),
            _MedibusField(
                "ratio between upper 20% pressure range and total dynamic compliance",
                "",
                "per breath (insp)",
            ),
            _MedibusField("end-inspiratory pressure", "mbar", "unknown"),
            _MedibusField("expiratory tidal volume", "mL", "per breath (exp)"),
            _MedibusField("high pressure", "mbar", "unknown"),
            _MedibusField("low pressure", "mbar", "unknown"),
            _MedibusField("time at low pressure", "s", "unknown"),
            _MedibusField("airway pressure (pod)", "mbar", "continuous"),
            _MedibusField("esophageal pressure (pod)", "mbar", "continuous"),
            _MedibusField("transpulmonary pressure (pod)", "mbar", "continuous"),
            _MedibusField(
                "gastric pressure/auxiliary pressure (pod)", "mbar", "continuous"
            ),
        ],
    },
]

# TODO: Check the timing of the Medibus fields on more recordings.
#
# The timing above was checked on one recording (Draeger V800, spontaneous
# mode, no CO2 sensor, original format). Missing values there are -1000.0 in
# every frame (the .asc export shows "-"). The fields below were missing, never
# changed, or changed too rarely there. Their timing is "unknown", except the
# CO2 and pod pressures, which stay "continuous" as in eitprocessing, P0.1
# and negative inspiratory force, which are "sparse" from 3 changes each, and
# the fields marked "assumed" below.
# The same timing is used for the pressure pod format, which was not checked.
# A recording with a CO2 sensor, mandatory breaths, an inspiratory and
# expiratory hold, P0.1 and NIF manoeuvres, APRV, and a pressure pod would
# settle most of them.
#
# - plateau pressure: per breath, or sparse (only after an inspiratory hold)?
#   Missing in the whole recording, so 0 changes.
# - end-inspiratory pressure: per breath? Missing in the whole recording.
# - spontaneous inspiratory tidal volume: assumed "per breath (exp)", like the
#   other tidal volumes. Missing in the whole recording.
# - end-tidal CO2 (%, kPa, mmHg): per breath? Missing (no CO2 sensor).
# - dead space volume, percentage dead space of expiratory tidal volume: per
#   breath, or averaged over several breaths (timed)? Missing (no CO2 sensor).
# - CO2 flow: timed? Missing (no CO2 sensor).
# - CO2 (%), CO2 (kPa), CO2 (mmHg): continuous? Missing (no CO2 sensor; the
#   .bin export has -3.4e38 here, not -1000.0).
# - mandatory minute volume, leak minute volume: assumed "timed", like the
#   other minute volumes. Missing in the whole recording.
# - airway temperature: timed? Missing in the whole recording.
# - inspiratory:expiratory ratio: setting, or measured per (mandatory) breath?
#   Missing in the whole recording.
# - fraction inspired O2: assumed "timed" (measured, not the setting). Only 2
#   changes: 45 -> 46 -> 45 within 3.6 s, at the ~1 s update times of minute
#   volume.
# - high pressure, low pressure, time at low pressure: settings (APRV)?
#   Time at low pressure is missing in the whole recording; the other two are
#   only in the pressure pod format, which was not checked.
# - airway, esophageal, transpulmonary and gastric pressure (pod): continuous?
#   Pressure pod format not checked.
# - intrinsic PEEP, trapped volume: sparse (expiratory hold)? Constant in the
#   whole recording (7.1 mbar, 179 mL).
# - P0.1, negative inspiratory force: sparse (manoeuvre), or measured
#   automatically per breath? 3 changes each. The changes come at the
#   per-breath update times (just after end of expiration), but each value is
#   held for minutes (P0.1: -1.2 mbar for the first 914 s, then missing).
# - mean pressure: 8 changes only, at the per-breath (exp) update times.
# - mandatory respiratory rate: assumed "timed", like the other respiratory
#   rates; its 4 changes are all at the update times of minute volume.
# - mandatory tidal volume, mandatory expiratory tidal volume and mandatory
#   inspiratory tidal volume: assumed "per breath (exp)", like the other tidal
#   volumes; 4 changes each, all at the per-breath (exp) update times.
