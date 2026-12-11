"""Keeping only a time window of the loaded EMG recording (`emg.slice_recording`)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from m3resp import M3Session
from m3resp.core.exceptions import MissingModalityDataError
from m3resp.workflows.steps.emg.slicing import slice_recording

FS = 100.0
DURATION_SECONDS = 60.0


def _recording() -> dict:
    """A Biopac-like export: channel 0 airway pressure, channel 1 EMG.

    Each sample holds its own time in seconds, so what is kept is easy to check.
    """

    time = np.arange(int(DURATION_SECONDS * FS)) / FS
    return {
        "array": np.vstack([time, time + 1000.0]),
        "dataframe": None,
        "metadata": {"fs": FS, "labels": ["Paw", "EMGdi"], "units": ["cmH2O", "uV"]},
    }


def _session() -> M3Session:
    # Every load reads the file again, as the real loader does.
    session = M3Session(emg_loader=lambda *args, **kwargs: _recording())
    session.load_emg("study.txt")
    return session


def _emg_array(session: M3Session) -> np.ndarray:
    """The loaded EMG channels, one row per channel."""

    return np.vstack([signal.values for signal in session.emg.signals.values()])


@pytest.mark.emg
@pytest.mark.ventilator
def test_slice_keeps_only_the_window():
    """Slicing keeps only the requested window and stores a summary."""
    session = _session()

    summary = session.slice_emg(10.0, 25.0)

    array = _emg_array(session)
    assert array.shape[1] == int(15.0 * FS)
    assert array[0, 0] == pytest.approx(10.0)
    assert array[0, -1] == pytest.approx(25.0 - 1 / FS)
    assert summary["kept_samples"] == int(15.0 * FS)
    assert session.parameters["emg_slice"] == summary


@pytest.mark.emg
@pytest.mark.ventilator
def test_without_an_end_the_rest_of_the_recording_is_kept():
    """Without an end time, everything after the start is kept."""
    session = _session()

    session.slice_emg(50.0)

    array = _emg_array(session)
    assert array.shape[1] == int(10.0 * FS)
    assert array[0, -1] == pytest.approx(DURATION_SECONDS - 1 / FS)


@pytest.mark.emg
@pytest.mark.ventilator
def test_airway_pressure_from_the_same_file_is_cut_the_same_way():
    """Paw and EMG share one clock, so they must stay lined up."""

    session = _session()
    session.load_ventilator("study.txt")

    session.slice_emg(10.0, 25.0)

    emg = _emg_array(session)
    ventilator = np.asarray(session.ventilator.data["array"])
    np.testing.assert_array_equal(ventilator, emg)


@pytest.mark.emg
@pytest.mark.ventilator
def test_ventilator_data_at_its_own_rate_is_cut_at_the_same_times():
    """Ventilator data from the EMG file, sampled at a different rate and a
    little longer, is cut at the same times, counted at its own rate: the
    start from its first sample, the end from its own last sample."""

    ventilator_fs = 50.0
    n_ventilator = int(DURATION_SECONDS * ventilator_fs) + 7
    time = np.arange(n_ventilator) / ventilator_fs
    payload = {
        "array": np.vstack([time, time, time]),
        "metadata": {"fs": ventilator_fs, "labels": ["Paw", "Flow", "Volume"]},
    }
    session = M3Session(
        emg_loader=lambda *args, **kwargs: _recording(),
        ventilator_loader=lambda *args, **kwargs: payload,
    )
    session.load_emg("study.txt")
    session.load_ventilator("study.txt")  # on the EMG clock

    session.slice_emg(10.0, 25.0)

    ventilator = session.ventilator.data["array"]
    # 10 s at 50 Hz off the front; 35 s at 50 Hz off its own end.
    assert ventilator.shape == (3, n_ventilator - 500 - 1750)
    assert ventilator[0, 0] == pytest.approx(10.0)
    assert session.ventilator.raw is ventilator


@pytest.mark.emg
@pytest.mark.ventilator
def test_emg_data_given_as_lists_is_sliced():
    """EMG data a loader gives as nested lists is sliced like an array."""
    session = M3Session(
        emg_loader=lambda *args, **kwargs: {
            "array": _recording()["array"].tolist(),
            "metadata": {"fs": FS},
        }
    )
    session.load_emg("study.txt")

    session.slice_emg(10.0, 25.0)

    array = _emg_array(session)
    assert array.shape[1] == int(15.0 * FS)
    assert array[0, 0] == pytest.approx(10.0)


@pytest.mark.emg
@pytest.mark.ventilator
@pytest.mark.parametrize(
    ("start", "end"),
    [(-1.0, 10.0), (20.0, 10.0), (10.0, 10.0), (0.0, DURATION_SECONDS + 1.0)],
)
def test_a_window_outside_the_recording_is_refused(start, end):
    """A window outside the recording raises ValueError and keeps the data."""
    session = _session()

    with pytest.raises(ValueError, match="start < end"):
        session.slice_emg(start, end)

    assert _emg_array(session).shape[1] == int(DURATION_SECONDS * FS)


@pytest.mark.emg
def test_slicing_needs_a_loaded_recording():
    """Slicing without loaded EMG raises MissingModalityDataError."""
    with pytest.raises(MissingModalityDataError):
        M3Session().slice_emg(0.0, 1.0)


@pytest.mark.emg
@pytest.mark.ventilator
def test_step_calls_the_session_method():
    """`emg.slice_recording` calls `session.slice_emg`."""
    session = _session()

    result = slice_recording(session, start_seconds=5.0)

    assert result["emg_slice"]["start_seconds"] == 5.0
    assert _emg_array(session).shape[1] == int(55.0 * FS)


@pytest.mark.emg
@pytest.mark.ventilator
def test_steps_after_the_slice_step_read_the_cut_recording(tmp_path):
    """Steps after `emg.slice_recording` in a workflow see the cut recording."""
    from m3resp.workflows import load_spec, run_workflow

    (tmp_path / "study.txt").write_text("")
    session = M3Session(emg_loader=lambda *args, **kwargs: _recording())
    spec = {
        "name": "cut",
        "steps": [
            {"uses": "emg.load", "with": {"file_path": "study.txt"}},
            {
                "uses": "emg.slice_recording",
                "with": {"start_seconds": 10.0, "end_seconds": 25.0},
            },
        ],
    }

    context = run_workflow(load_spec(spec, root=tmp_path), session=session).context

    signals = context.get("raw_emg_signals")
    assert [signal.channel for signal in signals] == ["Paw", "EMGdi"]
    assert all(len(signal.values) == int(15.0 * FS) for signal in signals)
    assert signals[0].values[0] == pytest.approx(10.0)
    raw_in_session = [
        signal
        for signal in session.signals.items
        if signal.modality == "emg" and signal.processing_state == "raw"
    ]
    assert len(raw_in_session) == 2
    assert all(len(signal.values) == int(15.0 * FS) for signal in raw_in_session)


@pytest.mark.emg
def test_slicing_keeps_the_original_times_as_eit_does():
    """After slicing, each sample keeps the time it had before, as in `slice_eit`."""
    session = _session()

    session.slice_emg(10.0, 25.0)

    for signal in session.emg.signals.values():
        assert signal.time[0] == pytest.approx(10.0)
        assert signal.time[-1] == pytest.approx(25.0 - 1 / FS)
        # Each sample of channel 0 holds its own original time.
        if signal.metadata.get("label") == "Paw":
            np.testing.assert_allclose(signal.time, signal.values)


@pytest.mark.emg
def test_events_found_after_slicing_have_the_original_times():
    """Breaths and ECG peaks found in a sliced EMG are on its original times."""
    from m3resp.data.signals import Signal
    from m3resp.emg.processing import detect_breaths, detect_ecg_peaks

    fs = 1000.0
    time = 30.0 + np.arange(int(20 * fs)) / fs  # a slice from 30 s to 50 s
    envelope = np.maximum(0.0, np.sin(2 * np.pi * 0.25 * time)) ** 2
    signal = Signal(
        values=envelope, time=time, sample_frequency=fs, unit="uV", name="env"
    )

    breaths = detect_breaths(signal, distance_seconds=1.0)

    assert breaths
    for breath in breaths:
        assert breath.extremum_time == pytest.approx(30.0 + breath.extremum_index / fs)
        assert 30.0 <= breath.extremum_time < 50.0

    spikes = np.zeros_like(time)
    spikes[::800] = 1.0
    peaks = detect_ecg_peaks(
        Signal(values=spikes, time=time, sample_frequency=fs, unit="uV", name="ecg"),
        apply_bandpass_filter=False,
    )
    assert peaks
    for peak in peaks:
        assert peak.time == pytest.approx(30.0 + peak.sample_index / fs)


@pytest.mark.emg
def test_device_marks_are_kept_and_cut_with_the_recording():
    """Marks of a custom reader are cut to the kept window, as for EIT."""
    from m3resp.data.event_data import EventData
    from m3resp.data.events import Event
    from m3resp.emg.io import EMGFileData
    from m3resp.emg.io.loaders import _file_data_from_payload

    def reader(path, **kwargs):
        file_data = _file_data_from_payload(
            _recording(), path=Path(path), file_format="custom"
        )
        marks = [Event(name="mark", modality="emg", time=t) for t in (5.0, 15.0, 40.0)]
        file_data.events = {
            "marks": EventData(name="marks", modality="emg", events=marks)
        }
        return file_data

    session = M3Session(emg_loader=reader)
    session.load_emg("study.txt")
    assert isinstance(session.emg.to_file_data(), EMGFileData)
    assert [e.time for e in session.emg.events["marks"].events] == [5.0, 15.0, 40.0]

    session.slice_emg(10.0, 25.0)

    assert [e.time for e in session.emg.events["marks"].events] == [15.0]
    assert session.emg.intervals == {}
