"""The time axis that a ventilator reader gives in ``metadata["time"]``.

Ventilator data from an EIT file has the EIT frame times, and a reader of
another format can give its own times. The ventilator signals, breaths,
synchronization traces and slicing use these times, which can start at any
value.
"""

from __future__ import annotations

from pathlib import Path
from types import MappingProxyType

import numpy as np
import pytest

from m3resp import M3Session
from m3resp.adapters.ventilator_adapter import (
    infer_ventilator_time,
    normalize_ventilator_breaths,
    register_ventilator_loader,
    split_channels,
    unregister_ventilator_loader,
)
from m3resp.data import Signal
from m3resp.eit.io import EITFileData
from m3resp.synchronization.raw_traces import raw_synchronization_traces

FS = 50.0
N_SAMPLES = 1500
#: The reader's times start here, as the time of day of a device would.
FIRST_TIME = 1000.0
EXTENSION = ".timetest"


def _waveforms(time: np.ndarray) -> np.ndarray:
    """Airway pressure, flow and volume of breaths at 0.25 Hz."""

    phase = 2 * np.pi * 0.25 * (time - time[0])
    return np.vstack([10 + 5 * np.sin(phase), 30 * np.cos(phase), 250 * np.sin(phase)])


def _reader(time: np.ndarray, **metadata: object):
    def read(path, **kwargs):
        return {
            "array": _waveforms(time),
            "metadata": {
                "time": time,
                "labels": ["Paw", "Flow", "Volume"],
                "units": ["cmH2O", "L/min", "mL"],
                **metadata,
            },
        }

    return read


@pytest.fixture
def times() -> np.ndarray:
    return FIRST_TIME + np.arange(N_SAMPLES) / FS


@pytest.fixture
def load_with():
    """Load a ventilator recording with a registered test reader."""

    def load(reader) -> M3Session:
        register_ventilator_loader(EXTENSION, reader)
        session = M3Session()
        session.load_ventilator(f"recording{EXTENSION}")
        return session

    yield load
    unregister_ventilator_loader(EXTENSION)


def _ventilator_signals(session: M3Session) -> list[Signal]:
    return [s for s in session.signals if s.modality == "ventilator"]


# A reader with its own times


def test_the_signals_have_the_times_of_the_reader(load_with, times) -> None:
    session = load_with(_reader(times))

    session.preprocess_ventilator()

    signals = _ventilator_signals(session)
    assert len(signals) == 3
    for signal in signals:
        np.testing.assert_array_equal(signal.time, times)
        assert signal.sample_frequency == pytest.approx(FS)


def test_without_fs_the_sample_frequency_comes_from_the_times(load_with, times):
    session = load_with(_reader(times))

    assert session.ventilator.fs == pytest.approx(FS)


def test_the_breaths_have_the_times_of_their_samples(load_with, times) -> None:
    session = load_with(_reader(times))
    session.preprocess_ventilator()

    breaths = session.detect_ventilator_breaths()

    assert len(breaths) > 3
    for breath in breaths:
        assert breath.extremum_time == times[breath.metadata["sample_index"]]
        assert times[0] <= breath.start_time <= breath.end_time
        assert breath.end_time <= times[-1] + 1 / FS


def test_the_own_first_time_is_the_first_time_of_the_reader(load_with, times):
    session = load_with(_reader(times))
    session.clock.start_times["ventilator"] = 25.0

    assert session.clock.own_first_time("ventilator") == FIRST_TIME
    assert session.clock.shared_clock_shift("ventilator") == 25.0 - FIRST_TIME


def test_the_synchronization_trace_has_the_times_of_the_reader(load_with, times):
    session = load_with(_reader(times))

    traces = raw_synchronization_traces(session, "ventilator")

    trace = next(trace for trace in traces.values() if trace)
    np.testing.assert_array_equal(trace["time"], times)


def test_slicing_keeps_the_times_and_the_clock_shift(load_with, times) -> None:
    session = load_with(_reader(times))
    shift_before = session.clock.shared_clock_shift("ventilator")

    session.slice_ventilator(start_time=FIRST_TIME + 2.0, end_time=FIRST_TIME + 5.0)

    kept = session.ventilator.data["metadata"]["time"]
    assert kept[0] == pytest.approx(FIRST_TIME + 2.0)
    assert len(kept) == 150
    assert session.clock.shared_clock_shift("ventilator") == pytest.approx(shift_before)


def test_a_wrong_number_of_times_raises(load_with, times) -> None:
    read_full = _reader(times, fs=FS)

    def read_one_time_short(path, **kwargs):
        recording = read_full(path, **kwargs)
        recording["metadata"]["time"] = times[:-1]
        return recording

    session = load_with(read_one_time_short)

    with pytest.raises(ValueError, match="1499 times in metadata"):
        session.preprocess_ventilator()


def test_uneven_times_give_a_warning(load_with, times) -> None:
    uneven = times.copy()
    uneven[700:] += 0.01 / FS

    session = load_with(_reader(uneven))

    with pytest.warns(UserWarning, match="is not even"):
        session.preprocess_ventilator()


def test_fs_that_does_not_match_the_times_raises(load_with, times) -> None:
    session = load_with(_reader(times, fs=60.0))

    with pytest.raises(ValueError, match="does not match its time axis"):
        session.preprocess_ventilator()


# Ventilator data from an EIT file


def _eit_file_data() -> EITFileData:
    time = FIRST_TIME + np.arange(N_SAMPLES) / 20.0
    waveforms = _waveforms(time)
    return EITFileData(
        vendor="draeger",
        paths=(Path("study.bin"),),
        sample_frequency=20.0,
        pixel_impedance=Signal(
            values=np.ones((N_SAMPLES, 32, 32)),
            time=time,
            sample_frequency=20.0,
            name="raw",
            modality="eit",
            channel="pixel_impedance",
            source="draeger",
        ),
        signals={
            label: Signal(
                values=values,
                time=time,
                sample_frequency=20.0,
                unit=unit,
                name=label,
                modality="eit",
                source="draeger",
            )
            for label, unit, values in zip(
                ("airway pressure", "flow", "volume"),
                ("cmH2O", "L/min", "mL"),
                waveforms,
                strict=True,
            )
        },
    )


def _eit_session() -> M3Session:
    session = M3Session(eit_loader=lambda *args, **kwargs: _eit_file_data())
    session.load_eit("study.bin")
    session.load_ventilator("study.bin", source="eit")
    return session


def test_ventilator_data_from_an_eit_file_has_the_eit_frame_times() -> None:
    session = _eit_session()

    session.preprocess_ventilator()

    eit_time = session.eit.pixel_impedance.time
    for signal in _ventilator_signals(session):
        np.testing.assert_array_equal(signal.time, eit_time)


def test_ventilator_data_from_an_eit_file_has_the_eit_clock_shift() -> None:
    session = _eit_session()
    session.clock.start_times["eit"] = 12.0

    assert session.clock.own_first_time("ventilator") == FIRST_TIME
    assert session.clock.shared_clock_shift(
        "ventilator"
    ) == session.clock.shared_clock_shift("eit")
    assert session.clock.shared_clock_shift("eit") == 12.0 - FIRST_TIME


# Breaths of a named recording


def test_the_breaths_name_the_recording_they_come_from() -> None:
    session = _eit_session()
    session.preprocess_ventilator()

    breaths = session.detect_ventilator_breaths()

    assert breaths
    assert {breath.metadata["recording"] for breath in breaths} == {"default"}


def test_breaths_of_a_named_recording_use_the_clock_of_that_recording(
    load_with,
) -> None:
    """The primary recording has the EIT times (from 1000 s), "servo" counts
    from 0 s. Breaths found in "servo" keep their place on the EIT clock."""

    session = _eit_session()
    register_ventilator_loader(EXTENSION, _reader_without_times())
    session.load_ventilator(f"servo{EXTENSION}", name="servo")
    session.clock.start_times["ventilator"] = 3.0
    session.preprocess_ventilator(name="servo")

    breaths = session.detect_ventilator_breaths(variant="servo")

    assert {breath.metadata["recording"] for breath in breaths} == {"servo"}
    assert session.clock.shared_clock_shift("ventilator") == -FIRST_TIME
    assert session.clock.shared_clock_shift("ventilator", "servo") == 3.0
    on_eit_clock = session.clock.on_clock_of(breaths, "eit")
    shared = session.clock.on_shared_clock(breaths)
    for breath, moved, on_shared in zip(breaths, on_eit_clock, shared, strict=True):
        assert moved.start_time == pytest.approx(breath.start_time + 3.0 + FIRST_TIME)
        assert on_shared.start_time == pytest.approx(breath.start_time + 3.0)


def _reader_without_times():
    def read(path, **kwargs):
        time = np.arange(N_SAMPLES) / FS
        return {
            "array": _waveforms(time),
            "metadata": {
                "fs": FS,
                "labels": ["Paw", "Flow", "Volume"],
                "units": ["cmH2O", "L/min", "mL"],
            },
        }

    return read


def test_many_breaths_read_the_time_axis_once(times) -> None:
    breaths = normalize_ventilator_breaths(
        [0, 10, N_SAMPLES - 1],
        fs=FS,
        width_seconds=0.4,
        time=times,
        recording="servo",
    )

    assert [breath.extremum_time for breath in breaths] == [
        times[0],
        times[10],
        times[-1],
    ]
    assert breaths[0].start_time == times[0]
    assert breaths[-1].end_time == pytest.approx(times[-1] + 1 / FS)
    assert all(breath.metadata["recording"] == "servo" for breath in breaths)


def test_a_breath_index_outside_the_time_axis_raises(times) -> None:
    with pytest.raises(ValueError, match="outside the time axis of 1500 samples"):
        normalize_ventilator_breaths([N_SAMPLES], fs=FS, width_seconds=0.4, time=times)


def test_reader_times_of_the_wrong_length_raise(times) -> None:
    recording = {"array": _waveforms(times), "metadata": {"time": times[:-1]}}

    with pytest.raises(ValueError, match="1499 times in metadata"):
        infer_ventilator_time(recording)


# Breaths from sample indices without the reader's times


def test_breaths_without_the_reader_times_count_from_zero_on_the_shared_clock():
    """A plain array gives breaths at index / fs. The primary recording has
    the EIT times (from 1000 s), but these breaths are moved by the start
    time only."""

    session = _eit_session()
    session.clock.start_times["eit"] = 12.0

    breaths = normalize_ventilator_breaths([50, 100], fs=FS, width_seconds=0.4)

    assert [breath.metadata["times_from_zero"] for breath in breaths] == [True, True]
    shared = session.clock.on_shared_clock(breaths)
    on_eit_clock = session.clock.on_clock_of(breaths, "eit")
    for breath, on_shared, moved in zip(breaths, shared, on_eit_clock, strict=True):
        assert on_shared.extremum_time == pytest.approx(breath.extremum_time + 12.0)
        assert moved.extremum_time == pytest.approx(breath.extremum_time + FIRST_TIME)


def test_breaths_with_the_reader_times_are_marked(times) -> None:
    breaths = normalize_ventilator_breaths([50], fs=FS, width_seconds=0.4, time=times)

    assert breaths[0].metadata["times_from_zero"] is False


def test_the_reader_times_are_read_from_any_mapping(times) -> None:
    metadata = MappingProxyType({"time": times, "fs": FS})

    split = split_channels({"array": _waveforms(times), "metadata": metadata})

    np.testing.assert_array_equal(split["time"], times)
