"""Build an eitprocessing ``Sequence`` from the data of one EIT file.

The m3resp readers (``m3resp.eit.io``) return an ``EITFileData``. The EIT
steps after loading read an eitprocessing ``Sequence``.
``file_data_to_sequence`` builds the ``Sequence`` that eitprocessing 1.8.7's
``load_eit_data`` gives for the same file, field by field.
``load_eit_file_as_sequence`` reads one file and builds its ``Sequence``.
``sequence_to_file_data`` goes the other way, for a ``Sequence`` from a
custom loader or a cut ``Sequence``. ``recording_to_sequence`` builds the
``Sequence`` of a loaded ``EITRecording``.
"""

from __future__ import annotations

import copy
import dataclasses
import os
from pathlib import Path
from typing import Any, cast

import numpy as np

from m3resp.data.event_data import EventData, IntervalData
from m3resp.data.events import BreathEvent, Event, Interval
from m3resp.data.signals import Signal
from m3resp.eit.io.draeger import MEDIBUS_CATEGORIES, TIMING_ERRORS_KEY
from m3resp.eit.io.file_data import EITFileData
from m3resp.eit.io.read_file import read_eit_file
from m3resp.eit.processing import breaths_from_device_marks
from m3resp.modalities.eit import EITRecording

from ._shared import _lazy_import

#: The words that eitprocessing puts in brackets at the end of a label, and
#: m3resp joins with ``_``: ``"minvalues_(draeger)"`` is ``"minvalues_draeger"``.
_LABEL_TAGS = ("draeger", "timpel", "raw", "mdn_filtered")


def _m3resp_key(label: str) -> str:
    """Return the m3resp key of an eitprocessing label.

    Args:
        label (str): The eitprocessing label, for example
            ``"airway_pressure_(timpel)"``.

    Returns:
        str: The m3resp key, for example ``"airway_pressure_timpel"``.
    """
    for tag in _LABEL_TAGS:
        if label.endswith(f"_({tag})"):
            return f"{label[: -len(tag) - 3]}_{tag}"
    return label


def _upstream_key(key: str) -> str:
    """Return the eitprocessing label of an m3resp key.

    Args:
        key (str): The m3resp key, for example ``"airway_pressure_timpel"``.

    Returns:
        str: The eitprocessing label, for example
            ``"airway_pressure_(timpel)"``.
    """
    for tag in _LABEL_TAGS:
        if key.endswith(f"_{tag}"):
            return f"{key[: -len(tag) - 1]}_({tag})"
    return key


def sequence_to_file_data(sequence: Any) -> EITFileData | None:
    """Return the m3resp data of an eitprocessing ``Sequence``.

    The result has the fields and labels the m3resp readers give for the same
    file: the raw images as ``pixel_impedance``, each ``ContinuousData`` as a
    ``Signal``, each ``SparseData`` as ``EventData`` and each
    ``IntervalData`` as ``IntervalData`` (of ``BreathEvent``s when its values
    are breaths).

    Args:
        sequence (Any): An eitprocessing ``Sequence``, or what a custom loader
            returns.

    Returns:
        EITFileData | None: The m3resp data, or None when ``sequence`` has no
            raw EIT data with images and time (for example the result of a
            custom loader that returns another kind of object).
    """
    eit_collection = getattr(sequence, "eit_data", None)
    raw = None
    if eit_collection is not None and "raw" in eit_collection:
        raw = eit_collection["raw"]
    if raw is None or not all(
        hasattr(raw, field) for field in ("pixel_impedance", "time", "vendor")
    ):
        return None

    vendor = str(getattr(raw.vendor, "value", raw.vendor))
    path = getattr(raw, "path", "")
    paths = (
        tuple(Path(item) for item in path)
        if isinstance(path, list | tuple)
        else (Path(path),)
    )
    pixel_impedance = Signal(
        values=raw.pixel_impedance,
        time=raw.time,
        sample_frequency=raw.sample_frequency,
        name=raw.label,
        modality="eit",
        category="impedance",
        channel="pixel_impedance",
        source=vendor,
    )

    signals = {}
    for key, data in getattr(sequence, "continuous_data", {}).items():
        is_global_impedance = key.startswith("global_impedance")
        description = getattr(data, "description", "")
        signals[_m3resp_key(key)] = Signal(
            values=data.values,
            time=data.time,
            sample_frequency=data.sample_frequency,
            unit=data.unit,
            name=data.name,
            metadata={"description": description} if description else {},
            modality="eit" if is_global_impedance else "ventilator",
            category=_m3resp_category(vendor, key, data.category),
            channel="global_impedance" if is_global_impedance else None,
            source=vendor,
        )

    events = {}
    for key, data in getattr(sequence, "sparse_data", {}).items():
        values = None if data.values is None else list(data.values)
        events[_m3resp_key(key)] = EventData(
            name=_m3resp_key(key),
            modality="eit",
            events=[
                Event(
                    name=data.category,
                    modality="eit",
                    time=float(time),
                    label=None if values is None else getattr(values[i], "text", None),
                )
                for i, time in enumerate(data.time)
            ],
            values=None
            if values is None
            else [getattr(value, "marker", value) for value in values],
            category=data.category,
            metadata={"description": data.name},
        )

    intervals = {}
    for key, data in getattr(sequence, "interval_data", {}).items():
        values = [] if data.values is None else data.values
        items: list[Interval] = []
        for index, interval in enumerate(data.intervals):
            value = values[index] if index < len(values) else None
            if value is not None and hasattr(value, "middle_time"):
                items.append(
                    BreathEvent(
                        "eit",
                        float(value.start_time),
                        float(value.end_time),
                        extremum_time=float(value.middle_time),
                    )
                )
            else:
                items.append(
                    Interval(
                        "eit",
                        float(interval.start_time),
                        float(interval.end_time),
                        name=data.category,
                    )
                )
        metadata: dict[str, Any] = {"description": data.name}
        if hasattr(data, "default_partial_inclusion"):
            # eitprocessing cuts the intervals partly inside a window when
            # default_partial_inclusion is True, and drops them otherwise.
            metadata["partial"] = "cut" if data.default_partial_inclusion else "drop"
        intervals[_m3resp_key(key)] = IntervalData(
            name=_m3resp_key(key),
            modality="eit",
            intervals=items,
            values=None
            if data.values is None
            or all(hasattr(value, "middle_time") for value in values)
            else copy.deepcopy(data.values),
            category=data.category,
            metadata=metadata,
        )

    return EITFileData(
        vendor=vendor,
        paths=paths,
        sample_frequency=raw.sample_frequency,
        pixel_impedance=pixel_impedance,
        signals=signals,
        events=events,
        intervals=intervals,
    )


def load_eit_file_as_sequence(
    path: str | os.PathLike[str],
    vendor: Any,
    label: str | None = None,
    name: str | None = None,
    description: str = "",
    first_frame: int | None = 0,
    max_frames: int | None = None,
) -> Any:
    """Read one EIT file with the m3resp reader and return its ``Sequence``.

    It takes the arguments of eitprocessing 1.8.7's ``load_eit_data`` for
    one file, without ``sample_frequency``.

    Args:
        path (str | os.PathLike[str]): The file.
        vendor (Any): ``"draeger"``, ``"sentec"`` or ``"timpel"``.
        label (str | None): The label of the ``Sequence``.
        name (str | None): The name of the ``Sequence``.
        description (str): The description of the ``Sequence``.
        first_frame (int | None): The index of the first frame to read.
        max_frames (int | None): The largest number of frames to read.

    Returns:
        Sequence: The eitprocessing ``Sequence``.

    Raises:
        OptionalDependencyError: If eitprocessing is not installed.
        NotImplementedError: If there is no reader for ``vendor``.
        FileNotFoundError: If the file does not exist.
    """
    file_data = read_eit_file(
        path,
        vendor,
        first_frame=first_frame,
        max_n_frames=max_frames,
    )
    return file_data_to_sequence(
        file_data, label=label, name=name, description=description
    )


#: The m3resp category of each Timpel waveform, by label, where it differs from
#: the eitprocessing category. The Draeger Medibus waveforms use
#: `MEDIBUS_CATEGORIES`.
_TIMPEL_M3RESP_CATEGORIES = {
    "airway_pressure_(timpel)": "airway_pressure",
    "flow_(timpel)": "airflow",
}


def _m3resp_category(vendor: str, key: str, upstream: str) -> str:
    """Return the category that the m3resp reader gives a waveform.

    Args:
        vendor (str): ``"draeger"``, ``"timpel"`` or ``"sentec"``.
        key (str): The label of the waveform.
        upstream (str): The eitprocessing category of the waveform.

    Returns:
        str: The m3resp category name.
    """

    if vendor == "timpel":
        return _TIMPEL_M3RESP_CATEGORIES.get(key, upstream)
    if vendor == "draeger":
        return MEDIBUS_CATEGORIES.get(upstream, upstream)
    return upstream


#: The eitprocessing category of each waveform, by vendor and label, where it
#: differs from the label. m3resp writes categories in its own names (for
#: example "airflow" for "flow"), so the eitprocessing names are kept here.
#: The other Draeger waveforms (the Medibus fields) have their label as
#: category.
_UPSTREAM_CATEGORIES = {
    ("draeger", "global_impedance_(raw)"): "impedance",
    ("timpel", "global_impedance_(raw)"): "global_impedance",
    ("timpel", "airway_pressure_(timpel)"): "pressure",
    ("timpel", "flow_(timpel)"): "flow",
    ("timpel", "volume_(timpel)"): "volume",
}


def file_data_to_sequence(
    file_data: EITFileData,
    label: str | None = None,
    name: str | None = None,
    description: str = "",
) -> Any:
    """Return the eitprocessing ``Sequence`` of one EIT file.

    The result is equal to ``load_eit_data(path, vendor=...)`` of
    eitprocessing 1.8.7 for the same file and options: the same labels,
    names, units, categories, values and times, the same order, the Draeger
    Medibus waveforms locked, and the same ``derived_from`` links.

    Args:
        file_data (EITFileData): The data of one file, from an m3resp reader.
        label (str | None): The label of the ``Sequence``. ``None`` gives
            ``"Sequence_<number>"``.
        name (str | None): The name of the ``Sequence``. ``None`` gives the
            label.
        description (str): The description of the ``Sequence``.

    Returns:
        Sequence: The eitprocessing ``Sequence``.

    Raises:
        OptionalDependencyError: If eitprocessing is not installed.
    """
    (
        Breath,
        ContinuousData,
        DataCollection,
        EITData,
        Vendor,
        Event,
        IntervalData,
        Sequence,
        SparseData,
    ) = _lazy_import(
        "eitprocessing.datahandling.breath.Breath",
        "eitprocessing.datahandling.continuousdata.ContinuousData",
        "eitprocessing.datahandling.datacollection.DataCollection",
        "eitprocessing.datahandling.eitdata.EITData",
        "eitprocessing.datahandling.eitdata.Vendor",
        "eitprocessing.datahandling.event.Event",
        "eitprocessing.datahandling.intervaldata.IntervalData",
        "eitprocessing.datahandling.sequence.Sequence",
        "eitprocessing.datahandling.sparsedata.SparseData",
    )

    file_data = _with_eitprocessing_extras(file_data)
    vendor = file_data.vendor
    pixels = file_data.pixel_impedance
    eit_data = EITData(
        vendor=Vendor(vendor),
        path=file_data.paths[0] if len(file_data.paths) == 1 else list(file_data.paths),
        sample_frequency=file_data.sample_frequency,
        nframes=pixels.n_samples,
        time=pixels.time,
        label="raw",
        pixel_impedance=pixels.values,
    )

    continuous = DataCollection(ContinuousData)
    for key, signal in file_data.signals.items():
        is_global_impedance = signal.channel == "global_impedance"
        data = ContinuousData(
            label=_upstream_key(key),
            name=signal.name,
            unit=signal.unit,
            category=_UPSTREAM_CATEGORIES.get(
                (vendor, _upstream_key(key)), _upstream_key(key)
            ),
            description=signal.metadata.get("description", ""),
            derived_from=(
                [eit_data] if is_global_impedance and vendor == "draeger" else []
            ),
            time=signal.time,
            values=np.array(signal.values),
            sample_frequency=signal.sample_frequency,
        )
        if vendor == "draeger" and not is_global_impedance:
            data.lock()
        continuous.add(data)

    sparse = DataCollection(SparseData)
    for key, marks in file_data.events.items():
        values = None
        if marks.values is not None:
            values = [
                Event(int(marker), event.label or "")
                for marker, event in zip(marks.values, marks.events, strict=True)
            ]
        sparse.add(
            SparseData(
                label=_upstream_key(key),
                name=marks.metadata.get("description", _upstream_key(key)),
                unit=None,
                category=marks.category,
                derived_from=[eit_data],
                time=np.array([event.time for event in marks.events]),
                values=values,
            )
        )

    intervals = DataCollection(IntervalData)
    for key, breaths in file_data.intervals.items():
        breath_events = cast("list[BreathEvent]", breaths.intervals)
        intervals.add(
            IntervalData(
                label=_upstream_key(key),
                name=breaths.metadata.get("description", _upstream_key(key)),
                unit=None,
                category=breaths.category,
                intervals=[(b.start_time, b.end_time) for b in breath_events],
                values=[
                    Breath(b.start_time, b.extremum_time, b.end_time)
                    for b in breath_events
                ],
                default_partial_inclusion=breaths.metadata.get("partial", "drop")
                != "drop",
            )
        )

    return Sequence(
        label=label,
        name=name,
        description=description,
        eit_data=DataCollection(EITData, raw=eit_data),
        continuous_data=continuous,
        sparse_data=sparse,
        interval_data=intervals,
    )


def _with_eitprocessing_extras(file_data: EITFileData) -> EITFileData:
    """Return the file data with the items that eitprocessing 1.8.7 adds.

    eitprocessing gives a Draeger and a Timpel file the sum of the raw pixels
    as ``"global_impedance_(raw)"`` (Draeger: after the Medibus waveforms;
    Timpel: first), and a Timpel file the breaths of the device marks as
    ``"breaths_(timpel)"``. It keeps no timing errors.

    Args:
        file_data (EITFileData): The data of one file, from an m3resp reader.

    Returns:
        EITFileData: A copy with these items, or ``file_data`` itself for
            other vendors or when the items are there.
    """

    vendor = file_data.vendor
    key = "global_impedance_raw"
    if vendor not in ("draeger", "timpel") or key in file_data.signals:
        return file_data
    pixels = file_data.pixel_impedance
    summed = Signal(
        values=np.nansum(pixels.values, axis=(1, 2)),
        time=pixels.time,
        sample_frequency=pixels.sample_frequency,
        unit="a.u.",
        name="Global impedance (raw)" if vendor == "draeger" else "Global impedance",
        metadata=(
            {}
            if vendor == "draeger"
            else {"description": "Global impedance calculated from raw EIT data"}
        ),
        modality="eit",
        category="impedance" if vendor == "draeger" else "global_impedance",
        channel="global_impedance",
        source=vendor,
    )
    if vendor == "draeger":
        signals = {**file_data.signals, key: summed}
    else:
        signals = {key: summed, **file_data.signals}
    events = {k: v for k, v in file_data.events.items() if k != TIMING_ERRORS_KEY}
    intervals = dict(file_data.intervals)
    if vendor == "timpel" and {
        "minvalues_timpel",
        "maxvalues_timpel",
    } <= set(file_data.events):
        breaths = breaths_from_device_marks(
            file_data.events["minvalues_timpel"],
            file_data.events["maxvalues_timpel"],
            summed,
        )
        intervals["breaths_timpel"] = IntervalData(
            name="breaths_timpel",
            modality="eit",
            intervals=list(breaths),
            category="breaths",
            metadata={
                "description": "Breaths (Timpel)",
                "partial": "drop",
            },
        )
    return dataclasses.replace(
        file_data, signals=signals, events=events, intervals=intervals
    )


def recording_to_sequence(recording: EITRecording) -> Any:
    """Return a loaded EIT recording as an eitprocessing ``Sequence``.

    The Sequence holds the raw images, the waveforms, marks and breaths of
    the device, and the raw global impedance under
    ``"global_impedance_(raw)"``.

    Args:
        recording (EITRecording): The loaded recording.

    Returns:
        Any: An eitprocessing ``Sequence``.

    Raises:
        OptionalDependencyError: If eitprocessing is not installed.
    """

    from ._shared import add_to_collection
    from ._signals import EITPROCESSING_FIELDS, signal_to_continuous_data

    sequence = file_data_to_sequence(recording.to_file_data())
    if "global_impedance_(raw)" not in sequence.continuous_data:
        summed = recording.raw_global_impedance
        summed = dataclasses.replace(summed, metadata=dict(summed.metadata))
        summed.metadata[EITPROCESSING_FIELDS] = {
            "label": "global_impedance_(raw)",
            "unit": "AU",
            "description": "Global impedance calculated from EIT pixel data.",
        }
        add_to_collection(sequence.continuous_data, signal_to_continuous_data(summed))
    return sequence
