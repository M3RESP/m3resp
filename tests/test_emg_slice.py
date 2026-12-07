"""Keeping only a time window of the loaded EMG recording (`emg.slice_recording`)."""

from __future__ import annotations

import numpy as np
import pytest

from m3resp import M3Session
from m3resp.adapters.ventilator_adapter import VentilatorAdapter
from m3resp.core.exceptions import MissingModalityDataError
from m3resp.emg import ReSurfEMG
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
    session = M3Session(
        emg_adapter=ReSurfEMG(loader=lambda *args, **kwargs: _recording())
    )
    session.load_emg("study.txt")
    return session


def test_slice_keeps_only_the_window():
    """Slicing keeps only the requested window and stores a summary."""
    session = _session()

    summary = session.slice_emg(start_time=10.0, end_time=25.0)

    array = session.emg.data["array"]
    assert array.shape[1] == int(15.0 * FS)
    assert array[0, 0] == pytest.approx(10.0)
    assert array[0, -1] == pytest.approx(25.0 - 1 / FS)
    assert summary["kept_samples"] == int(15.0 * FS)
    assert session.parameters["emg_slice"] == summary


def test_without_an_end_the_rest_of_the_recording_is_kept():
    """Without an end time, everything after the start is kept."""
    session = _session()

    session.slice_emg(start_time=50.0)

    array = session.emg.data["array"]
    assert array.shape[1] == int(10.0 * FS)
    assert array[0, -1] == pytest.approx(DURATION_SECONDS - 1 / FS)


def test_airway_pressure_from_the_same_file_is_cut_the_same_way():
    """Paw and EMG share one clock, so they must stay lined up."""

    session = _session()
    session.load_ventilator("study.txt")

    session.slice_emg(start_time=10.0, end_time=25.0)

    emg = session.emg.data["array"]
    ventilator = session.ventilator.data["array"]
    np.testing.assert_array_equal(ventilator, emg)


def test_ventilator_data_at_its_own_rate_is_cut_at_the_same_times():
    """Ventilator data from the EMG file, sampled at a different rate and a
    little longer, keeps its own samples in the same time window."""

    ventilator_fs = 50.0
    n_ventilator = int(DURATION_SECONDS * ventilator_fs) + 7
    time = np.arange(n_ventilator) / ventilator_fs
    payload = {
        "array": np.vstack([time, time, time]),
        "metadata": {"fs": ventilator_fs, "labels": ["Paw", "Flow", "Volume"]},
    }
    session = M3Session(
        emg_adapter=ReSurfEMG(loader=lambda *args, **kwargs: _recording()),
        ventilator_adapter=VentilatorAdapter(loader=lambda *args, **kwargs: payload),
    )
    session.load_emg("study.txt")
    session.load_ventilator("study.txt")  # on the EMG clock

    session.slice_emg(start_time=10.0, end_time=25.0)

    ventilator = session.ventilator.data["array"]
    # 10 s up to 25 s at 50 Hz: 750 samples.
    assert ventilator.shape == (3, 750)
    assert ventilator[0, 0] == pytest.approx(10.0)
    assert ventilator[0, -1] == pytest.approx(25.0 - 1 / ventilator_fs)
    assert session.ventilator.raw is ventilator


def test_emg_data_held_as_a_list_stays_a_list():
    """EMG data held as nested lists is sliced and stays a list."""
    session = M3Session(
        emg_adapter=ReSurfEMG(
            loader=lambda *args, **kwargs: {
                "array": _recording()["array"].tolist(),
                "metadata": {"fs": FS},
            }
        )
    )
    session.load_emg("study.txt")

    session.slice_emg(start_time=10.0, end_time=25.0)

    assert isinstance(session.emg.data["array"], list)
    assert len(session.emg.data["array"][0]) == int(15.0 * FS)
    assert session.emg.raw is session.emg.data["array"]


@pytest.mark.parametrize(
    ("start", "end"),
    [(20.0, 10.0), (10.0, 10.0), (-5.0, -1.0), (DURATION_SECONDS, 70.0)],
)
def test_a_window_without_samples_is_refused(start, end):
    """A window without samples raises ValueError and keeps the data."""
    session = _session()

    with pytest.raises(ValueError, match="Cutting the EMG recording"):
        session.slice_emg(start_time=start, end_time=end)

    assert session.emg.data["array"].shape[1] == int(DURATION_SECONDS * FS)


def test_slicing_needs_a_loaded_recording():
    """Slicing without loaded EMG raises MissingModalityDataError."""
    with pytest.raises(MissingModalityDataError):
        M3Session().slice_emg(start_time=0.0, end_time=1.0)


def test_step_calls_the_session_method():
    """`emg.slice_recording` calls `session.slice_emg`."""
    session = _session()

    result = slice_recording(session, start_time=5.0)

    assert result["emg_slice"]["start_time"] == 5.0
    assert session.emg.data["array"].shape[1] == int(55.0 * FS)


def test_steps_after_the_slice_step_read_the_cut_recording(tmp_path):
    """Steps after `emg.slice_recording` in a workflow see the cut recording."""
    from m3resp.workflows import load_spec, run_workflow

    (tmp_path / "study.txt").write_text("")
    session = M3Session(
        emg_adapter=ReSurfEMG(loader=lambda *args, **kwargs: _recording())
    )
    spec = {
        "name": "cut",
        "steps": [
            {"uses": "emg.load", "with": {"file_path": "study.txt"}},
            {
                "uses": "emg.slice_recording",
                "with": {"start_time": 10.0, "end_time": 25.0},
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


def test_the_kept_samples_keep_their_times():
    """After a cut, the EMG signals start at the time of the first kept sample."""

    session = _session()
    session.slice_emg(start_time=10.0, end_time=25.0)

    raw = slice_recording(session, start_time=0.0)["raw_emg_signals"]
    # Each sample holds its own time in the original recording.
    for signal in raw:
        np.testing.assert_allclose(signal.time, signal.values % 1000.0, atol=1e-9)
    assert session.clock.own_first_time("emg") == pytest.approx(10.0)


def test_preprocessed_signals_are_on_the_recording_clock():
    session = _session()
    session.slice_emg(start_time=10.0, end_time=25.0)

    session.preprocess_emg(channel=1, remove_ecg=False)

    emg_signals = [s for s in session.signals.items if s.modality == "emg"]
    assert {s.processing_state for s in emg_signals} >= {"raw", "processed"}
    for signal in emg_signals:
        assert signal.time[0] == pytest.approx(10.0)


def test_shared_clock_times_stay_the_same_after_a_cut():
    """A sample has the same time on the shared clock before and after a cut."""

    session = _session()
    session.synchronize_raw_modalities(
        offset_seconds={"emg": 5.0}, reference_modality="eit"
    )
    before = 12.34 + session.clock.shared_clock_shift("emg")

    session.slice_emg(start_time=10.0, end_time=25.0)

    assert 12.34 + session.clock.shared_clock_shift("emg") == pytest.approx(before)
    assert session.clock.start_times["emg"] == pytest.approx(15.0)


def test_peak_indices_count_from_the_first_kept_sample():
    from types import SimpleNamespace

    from m3resp.emg.processing import peak_indices_from_events

    fs = 2000.0
    first_time = 140.0
    events = [
        SimpleNamespace(extremum_time=first_time + index / fs)
        for index in (0, 3, 12340, 119_999)
    ]

    indices = peak_indices_from_events(events, fs, first_time=first_time)

    assert indices == [0, 3, 12340, 119_999]
