"""Sequences: named time windows of the recordings of one session.

The session has three synthetic recordings of 60 s whose samples hold their
own time, so what is kept is easy to check:

- EIT at 20 Hz, Draeger-like frame times from FIRST_TIME (the time of day);
- EMG at 100 Hz (channel 0 airway pressure, channel 1 EMG);
- a standalone ventilator recording at 50 Hz.

On the shared clock the EIT starts at 0 s, the EMG at -2 s and the
ventilator at 1 s.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from m3resp import M3Session, RecordingSequence, read_sequence
from m3resp.core.exceptions import MissingModalityDataError
from m3resp.data import Signal
from m3resp.eit.io import EITFileData
from m3resp.emg import ReSurfEMG
from m3resp.modalities.emg import first_sample_time
from m3resp.modalities.ventilator import DEFAULT_VENTILATOR_NAME
from m3resp.synchronization import read_sequences, save_sequences

FIRST_TIME = 36528.5
EIT_FS = 20.0
EMG_FS = 100.0
VENT_FS = 50.0
DURATION = 60.0
START_TIMES = {"eit": 0.0, "emg": -2.0, "ventilator": 1.0}


def _eit_file_data() -> EITFileData:
    n_frames = int(DURATION * EIT_FS)
    time = FIRST_TIME + np.arange(n_frames) / EIT_FS
    pixels = np.broadcast_to(
        np.arange(n_frames, dtype=float)[:, None, None], (n_frames, 32, 32)
    ).copy()
    return EITFileData(
        vendor="draeger",
        paths=(Path("study.bin"),),
        sample_frequency=EIT_FS,
        pixel_impedance=Signal(
            values=pixels,
            time=time,
            sample_frequency=EIT_FS,
            name="raw",
            modality="eit",
            channel="pixel_impedance",
            processing_state="raw",
            source="draeger",
        ),
        signals={
            label: Signal(
                values=time.copy(),
                time=time,
                sample_frequency=EIT_FS,
                unit=unit,
                name=label,
                modality="eit",
                source="draeger",
            )
            for label, unit in (
                ("airway pressure", "cmH2O"),
                ("flow", "L/min"),
                ("volume", "mL"),
            )
        },
    )


def _emg_or_ventilator_file(path, **kwargs) -> dict:
    """The EMG export for 'emg.txt', the ventilator export for anything else."""

    if "emg" in str(path):
        time = np.arange(int(DURATION * EMG_FS)) / EMG_FS
        return {
            "array": np.vstack([time, time + 1000.0]),
            "dataframe": None,
            "metadata": {
                "fs": EMG_FS,
                "labels": ["Paw", "EMGdi"],
                "units": ["cmH2O", "uV"],
            },
        }
    time = np.arange(int(DURATION * VENT_FS)) / VENT_FS
    return {
        "array": np.vstack([time, time, time]),
        "metadata": {"fs": VENT_FS, "labels": ["pressure", "flow", "volume"]},
    }


def _new_session() -> M3Session:
    return M3Session(
        emg_adapter=ReSurfEMG(loader=_emg_or_ventilator_file),
        eit_loader=lambda *args, **kwargs: _eit_file_data(),
    )


def _session() -> M3Session:
    session = _new_session()
    session.load_eit("study.bin", loader="custom")
    session.load_emg("emg.txt")
    session.load_ventilator("ventilator.txt", source="ventilator")
    session.clock.start_times.update(START_TIMES)
    session.clock.sync_methods.update(dict.fromkeys(START_TIMES, "manual"))
    return session


def _sequence(start: float = 10.0, end: float = 20.0, name: str = "PEEP 10"):
    return RecordingSequence(
        name=name,
        windows=((start, end),),
        modalities=("eit", "emg", "ventilator"),
        start_times=START_TIMES,
        sync_methods=dict.fromkeys(START_TIMES, "manual"),
    )


def _eit_shared_times(session: M3Session) -> np.ndarray:
    return session.eit.pixel_impedance.time + session.clock.shared_clock_shift("eit")


def _emg_shared_first_time(session: M3Session) -> float:
    return first_sample_time(session.emg.data) + session.clock.shared_clock_shift("emg")


class TestRecordingSequence:
    def test_the_values_are_stored_as_numbers_and_names(self):
        sequence = RecordingSequence(
            name=" PEEP 10 ",
            windows=[[10, 20]],
            modalities=["EIT", "vent"],
            start_times={"emg": -2},
        )

        assert sequence.name == "PEEP 10"
        assert sequence.windows == ((10.0, 20.0),)
        assert sequence.modalities == ("eit", "ventilator")
        assert sequence.clock == "shared"
        assert sequence.start_times == {"emg": -2.0}
        assert sequence.duration == 10.0

    @pytest.mark.parametrize(
        ("kwargs", "message"),
        [
            ({"name": " "}, "needs a name"),
            ({"windows": ()}, "no time window"),
            ({"windows": ((20.0, 10.0),)}, "start before its end"),
            ({"windows": ((0.0, 10.0), (5.0, 15.0))}, "overlap"),
            ({"windows": (("a", 1.0),)}, "pair"),
            ({"modalities": ("eit", "eit")}, "each once"),
            ({"modalities": ("ecg",)}, "each once"),
            ({"clock": "local"}, "clock must be"),
            ({"clock": "own"}, "shared clock"),
        ],
    )
    def test_wrong_values_are_refused(self, kwargs, message):
        values = {
            "name": "PEEP 10",
            "windows": ((10.0, 20.0),),
            "modalities": ("eit", "emg"),
            **kwargs,
        }

        with pytest.raises(ValueError, match=message):
            RecordingSequence(**values)

    def test_the_own_clock_is_allowed_for_one_modality(self):
        sequence = RecordingSequence(
            name="EIT part", windows=((1.0, 2.0),), modalities=("eit",), clock="own"
        )

        assert sequence.clock == "own"

    def test_neighbouring_windows_are_allowed(self):
        sequence = RecordingSequence(
            name="two parts",
            windows=((0.0, 10.0), (10.0, 20.0)),
            modalities=("eit",),
        )

        assert sequence.duration == 20.0

    def test_a_cut_takes_one_window(self):
        sequence = RecordingSequence(
            name="two parts",
            windows=((0.0, 10.0), (30.0, 40.0)),
            modalities=("eit",),
        )

        with pytest.raises(ValueError, match="has 2 windows"):
            _ = sequence.window

    def test_from_session_copies_the_clock_and_the_loaded_modalities(self):
        session = _session()

        sequence = RecordingSequence.from_session(session, "PEEP 10", [(10, 20)])

        assert sequence.modalities == ("eit", "emg", "ventilator")
        assert sequence.start_times == START_TIMES
        assert sequence.sync_methods == dict.fromkeys(START_TIMES, "manual")

    def test_a_sequence_can_be_a_dictionary_key(self):
        one, same = _sequence(), _sequence()

        assert {one: "PEEP 10"}[same] == "PEEP 10"
        assert len({one, same, _sequence(name="PEEP 12")}) == 2

    def test_start_times_of_one_recording(self):
        sequence = RecordingSequence(
            name="s",
            windows=((0.0, 1.0),),
            modalities=("eit", "ventilator"),
            start_times={"eit": 0.0, "ventilator": 1.0, "ventilator:monitor": 3.0},
        )

        assert sequence.start_times_of("eit") == {"eit": 0.0}
        assert sequence.start_times_of("ventilator", "monitor") == {
            "ventilator": 1.0,
            "ventilator:monitor": 3.0,
        }


class TestFiles:
    @pytest.mark.parametrize("suffix", [".yaml", ".json"])
    def test_a_saved_sequence_reads_back_the_same(self, tmp_path, suffix):
        sequence = _sequence()

        path = sequence.save(tmp_path / f"peep{suffix}")

        assert read_sequence(path) == sequence

    def test_several_sequences_in_one_file(self, tmp_path):
        sequences = [_sequence(10, 20, "PEEP 10"), _sequence(20, 30, "PEEP 8")]

        path = save_sequences(sequences, tmp_path / "trial.yaml")

        assert list(read_sequences(path)) == ["PEEP 10", "PEEP 8"]
        assert read_sequence(path, "PEEP 8") == sequences[1]
        with pytest.raises(ValueError, match="choose one by name"):
            read_sequence(path)
        with pytest.raises(ValueError, match="no sequence named 'PEEP 5'"):
            read_sequence(path, "PEEP 5")

    def test_two_sequences_with_one_name_are_refused(self, tmp_path):
        with pytest.raises(ValueError, match="its own name"):
            save_sequences([_sequence(), _sequence(20, 30)], tmp_path / "x.yaml")

    def test_a_file_with_an_unknown_key_is_refused(self, tmp_path):
        path = tmp_path / "wrong.yaml"
        path.write_text("name: a\nwindows: [[0, 1]]\nmodalities: [eit]\nlength: 1\n")

        with pytest.raises(ValueError, match=r"unknown \['length'\]"):
            read_sequence(path)

    def test_a_file_without_a_mapping_is_refused(self, tmp_path):
        path = tmp_path / "wrong.yaml"
        path.write_text("- 1\n- 2\n")

        with pytest.raises(TypeError, match="does not hold a sequence"):
            read_sequence(path)


class TestCutSequence:
    def test_the_new_session_holds_the_window_of_each_recording(self):
        session = _session()

        cut = session.cut_sequence(_sequence(10.0, 20.0))

        # EIT: own time FIRST_TIME + 10 s, frames 200 to 399.
        assert cut.eit.pixel_impedance.values.shape[0] == 200
        assert cut.eit.pixel_impedance.values[0, 0, 0] == 200.0
        # EMG: started 2 s earlier, so own time 12 s to 22 s.
        assert cut.emg.data["array"].shape[1] == 1000
        assert cut.emg.data["array"][0, 0] == pytest.approx(12.0)
        # Ventilator: started 1 s later, so own time 9 s to 19 s.
        assert cut.ventilator.data["array"].shape[1] == 500
        assert cut.ventilator.data["array"][0, 0] == pytest.approx(9.0)

    def test_the_kept_samples_keep_their_shared_clock_times(self):
        session = _session()

        cut = session.cut_sequence(_sequence(10.0, 20.0))

        assert _eit_shared_times(cut)[0] == pytest.approx(10.0)
        assert _eit_shared_times(cut)[-1] == pytest.approx(20.0 - 1 / EIT_FS)
        assert _emg_shared_first_time(cut) == pytest.approx(10.0)
        vent_shift = cut.clock.shared_clock_shift("ventilator")
        assert cut.clock.own_first_time("ventilator") + vent_shift == pytest.approx(
            10.0
        )

    def test_the_cut_is_the_same_as_three_slices_by_hand(self):
        session = _session()
        by_hand = _session()

        cut = session.cut_sequence(_sequence(10.0, 20.0))
        for slicer in (by_hand.slice_eit, by_hand.slice_emg, by_hand.slice_ventilator):
            slicer(start_time=10.0, end_time=20.0, clock="shared")

        np.testing.assert_array_equal(
            cut.eit.pixel_impedance.values, by_hand.eit.pixel_impedance.values
        )
        np.testing.assert_array_equal(cut.emg.data["array"], by_hand.emg.data["array"])
        np.testing.assert_array_equal(
            cut.ventilator.data["array"], by_hand.ventilator.data["array"]
        )
        assert cut.clock.start_times == by_hand.clock.start_times

    def test_a_sequence_without_start_times_keeps_those_of_the_session(self):
        session = _session()
        bare = RecordingSequence(
            name="PEEP 10", windows=((10.0, 20.0),), modalities=("eit", "emg")
        )

        cut = session.cut_sequence(bare)

        assert cut.clock.sync_methods == dict.fromkeys(START_TIMES, "manual")
        assert _eit_shared_times(cut)[0] == pytest.approx(10.0)
        assert _emg_shared_first_time(cut) == pytest.approx(10.0)
        assert cut.emg.data["array"][0, 0] == pytest.approx(12.0)

    def test_the_session_itself_stays_whole(self):
        session = _session()

        session.cut_sequence(_sequence(10.0, 20.0))

        assert session.eit.pixel_impedance.values.shape[0] == 1200
        assert session.emg.data["array"].shape[1] == 6000
        assert session.ventilator.data["array"].shape[1] == 3000
        assert session.clock.start_times == START_TIMES

    def test_neighbouring_sequences_share_no_sample_and_miss_none(self):
        session = _session()

        first = session.cut_sequence(_sequence(10.0, 20.0, "a"))
        second = session.cut_sequence(_sequence(20.0, 30.0, "b"))

        assert (
            first.eit.pixel_impedance.values[-1, 0, 0] + 1
            == (second.eit.pixel_impedance.values[0, 0, 0])
        )
        last_emg = first.emg.data["array"][0, -1]
        assert second.emg.data["array"][0, 0] == pytest.approx(last_emg + 1 / EMG_FS)

    def test_the_new_session_records_the_sequence(self):
        session = _session()
        sequence = _sequence()

        cut = session.cut_sequence(sequence)

        assert cut.parameters["sequence"] == sequence.to_dict()
        assert cut.provenance[-1].action == "cut_sequence"
        assert cut.eit_loader is session.eit_loader

    def test_only_the_modalities_of_the_sequence_are_copied(self):
        session = _session()
        sequence = RecordingSequence(
            name="EIT only",
            windows=((10.0, 20.0),),
            modalities=("eit",),
            start_times=START_TIMES,
        )

        cut = session.cut_sequence(sequence)

        assert cut.eit is not None
        assert cut.emg is None
        assert not cut.ventilators

    def test_a_modality_without_a_recording_is_refused(self):
        session = _new_session()
        session.load_eit("study.bin", loader="custom")

        with pytest.raises(MissingModalityDataError, match="no emg or ventilator"):
            session.cut_sequence(_sequence())

    def test_a_window_outside_a_recording_is_refused(self):
        session = _session()

        with pytest.raises(ValueError, match="Cutting the EIT recording"):
            session.cut_sequence(_sequence(100.0, 110.0))

    def test_ventilator_data_from_the_eit_file_needs_the_eit(self):
        session = _new_session()
        session.load_eit("study.bin", loader="custom")
        session.load_ventilator("study.bin", source="eit")
        sequence = RecordingSequence(
            name="ventilator", windows=((1.0, 2.0),), modalities=("ventilator",)
        )

        with pytest.raises(ValueError, match="Add 'eit' to the modalities"):
            session.cut_sequence(sequence)

    def test_ventilator_data_from_the_eit_file_is_cut_with_the_eit(self):
        session = _new_session()
        session.load_eit("study.bin", loader="custom")
        session.load_ventilator("study.bin", source="eit")
        sequence = RecordingSequence(
            name="EIT", windows=((1.0, 2.0),), modalities=("eit", "ventilator")
        )

        cut = session.cut_sequence(sequence)

        assert cut.ventilator.data["array"].shape == (3, 20)
        assert cut.ventilator.data["array"][0, 0] == pytest.approx(FIRST_TIME + 1.0)


class TestCutWindows:
    @staticmethod
    def _two_windows() -> RecordingSequence:
        return RecordingSequence(
            name="PEEP 12",
            windows=((10.0, 20.0), (40.0, 45.0)),
            modalities=("eit", "emg", "ventilator"),
            start_times=START_TIMES,
            sync_methods=dict.fromkeys(START_TIMES, "manual"),
        )

    def test_each_window_gives_the_same_session_as_a_one_window_cut(self):
        session = _session()

        first, second = session.cut_windows(self._two_windows())
        by_hand = session.cut_sequence(_sequence(40.0, 45.0, "PEEP 12"))

        assert first.eit.pixel_impedance.values.shape[0] == 200
        np.testing.assert_array_equal(
            second.eit.pixel_impedance.values, by_hand.eit.pixel_impedance.values
        )
        np.testing.assert_array_equal(
            second.emg.data["array"], by_hand.emg.data["array"]
        )
        np.testing.assert_array_equal(
            second.ventilator.data["array"], by_hand.ventilator.data["array"]
        )
        assert _eit_shared_times(second)[0] == pytest.approx(40.0)

    def test_each_session_records_its_window(self):
        session = _session()

        cuts = session.cut_windows(self._two_windows())

        assert [cut.parameters["sequence_window"] for cut in cuts] == [
            {
                "sequence": "PEEP 12",
                "window": 1,
                "windows": 2,
                "start_time": 10.0,
                "end_time": 20.0,
            },
            {
                "sequence": "PEEP 12",
                "window": 2,
                "windows": 2,
                "start_time": 40.0,
                "end_time": 45.0,
            },
        ]
        assert cuts[1].parameters["sequence"]["windows"] == [[40.0, 45.0]]

    def test_a_sequence_with_one_window_gives_one_session(self):
        session = _session()

        (cut,) = session.cut_windows(_sequence(10.0, 20.0))

        assert cut.parameters["sequence"] == _sequence(10.0, 20.0).to_dict()
        assert cut.parameters["sequence_window"]["windows"] == 1

    def test_the_session_itself_stays_whole(self):
        session = _session()
        n_frames = session.eit.pixel_impedance.values.shape[0]

        session.cut_windows(self._two_windows())

        assert session.eit.pixel_impedance.values.shape[0] == n_frames
        assert "sequence_window" not in session.parameters


class TestApplySequence:
    def test_a_loaded_recording_takes_the_start_time_and_the_window(self):
        session = _new_session()
        session.load_emg("emg.txt")

        summary = session.apply_sequence(_sequence(10.0, 20.0), "emg")

        assert summary["sequence"] == "PEEP 10"
        # The EMG started at -2 s; the cut moves its start to the window start.
        assert session.clock.start_times == {"emg": pytest.approx(10.0)}
        assert session.clock.sync_methods == {"emg": "manual"}
        assert session.emg.data["array"][0, 0] == pytest.approx(12.0)

    def test_ventilator_data_from_the_eit_file_is_cut_on_the_eit_clock(self):
        session = _new_session()
        session.load_eit("study.bin", loader="custom")
        session.apply_sequence(_sequence(10.0, 20.0), "eit")
        session.load_ventilator("study.bin", source="eit")

        summary = session.apply_sequence(_sequence(10.0, 20.0), "ventilator")

        assert session.ventilator.data["array"].shape == (3, 200)
        assert session.ventilator.data["array"][0, 0] == pytest.approx(
            FIRST_TIME + 10.0
        )
        assert summary["recordings"][DEFAULT_VENTILATOR_NAME]["kept_samples"] == 200

    def test_ventilator_data_from_the_eit_file_needs_the_eit_first(self):
        session = _new_session()
        session.load_ventilator("study.bin", source="eit")

        with pytest.raises(ValueError, match="Load the EIT recording first"):
            session.apply_sequence(_sequence(), "ventilator")

    def test_a_modality_outside_the_sequence_is_refused(self):
        session = _new_session()
        session.load_emg("emg.txt")
        sequence = RecordingSequence(
            name="EIT only", windows=((1.0, 2.0),), modalities=("eit",)
        )

        with pytest.raises(ValueError, match="not 'emg'"):
            session.apply_sequence(sequence, "emg")


class TestWorkflow:
    def test_the_load_steps_cut_their_recording_to_the_sequence(self, tmp_path):
        from m3resp.workflows import load_spec, run_workflow

        _sequence(10.0, 20.0).save(tmp_path / "peep10.yaml")
        for name in ("study.bin", "emg.txt", "ventilator.txt"):
            (tmp_path / name).write_bytes(b"")
        spec = {
            "name": "one_sequence",
            "steps": [
                {"uses": "sync.read_sequence", "with": {"file_path": "peep10.yaml"}},
                {"uses": "eit.load_custom", "with": {"file_path": "study.bin"}},
                {"uses": "emg.load", "with": {"file_path": "emg.txt"}},
                {
                    "uses": "ventilator.load",
                    "with": {"file_path": "ventilator.txt", "source": "ventilator"},
                },
            ],
        }
        session = _new_session()

        context = run_workflow(load_spec(spec, root=tmp_path), session=session).context

        assert context.get("raw_eit").values.shape[0] == 200
        assert session.clock.sync_methods == dict.fromkeys(START_TIMES, "manual")
        assert _eit_shared_times(session)[0] == pytest.approx(10.0)
        assert _emg_shared_first_time(session) == pytest.approx(10.0)
        assert context.get("ventilator_raw")["array"].shape[1] == 500
        raw_emg = context.get("raw_emg_signals")
        assert raw_emg[0].time[0] == pytest.approx(12.0)

    def test_without_a_sequence_the_load_steps_keep_everything(self, tmp_path):
        from m3resp.workflows import load_spec, run_workflow

        (tmp_path / "study.bin").write_bytes(b"")
        spec = {
            "name": "whole",
            "steps": [{"uses": "eit.load_custom", "with": {"file_path": "study.bin"}}],
        }

        context = run_workflow(
            load_spec(spec, root=tmp_path), session=_new_session()
        ).context

        assert context.get("raw_eit").values.shape[0] == 1200

    def test_several_windows_run_the_steps_once_for_each_window(self, tmp_path):
        from m3resp.workflows import load_spec, run_workflow

        RecordingSequence(
            name="PEEP 12",
            windows=((10.0, 20.0), (40.0, 45.0)),
            modalities=("eit", "emg", "ventilator"),
            start_times=START_TIMES,
            sync_methods=dict.fromkeys(START_TIMES, "manual"),
        ).save(tmp_path / "peep12.yaml")
        for name in ("study.bin", "emg.txt"):
            (tmp_path / name).write_bytes(b"")
        spec = {
            "name": "two_windows",
            "steps": [
                {"uses": "sync.read_sequence", "with": {"file_path": "peep12.yaml"}},
                {"uses": "eit.load_custom", "with": {"file_path": "study.bin"}},
                {"uses": "emg.load", "with": {"file_path": "emg.txt"}},
            ],
        }
        session = _new_session()

        result = run_workflow(load_spec(spec, root=tmp_path), session=session)

        raw_eit = result.context.get("raw_eit")
        assert raw_eit.values.shape[0] == 300
        assert raw_eit.metadata["window_lengths"] == [200, 100]
        assert raw_eit.time[200] - raw_eit.time[199] == pytest.approx(20.0 + 1 / EIT_FS)
        assert [(item.operation_id, item.window) for item in result.step_records] == [
            ("sync.read_sequence", None),
            ("eit.load_custom", 1),
            ("emg.load", 1),
            ("eit.load_custom", 2),
            ("emg.load", 2),
        ]
        _, second = result.window_sessions
        assert _eit_shared_times(second)[0] == pytest.approx(40.0)
        assert second.parameters["sequence_window"]["window"] == 2
        assert len(result.context.get("sequence").windows) == 2
        assert session.eit is None
        assert [item["window"] for item in session.parameters["windows"]] == [1, 2]

    def _two_window_spec(self, tmp_path, extra_steps):
        RecordingSequence(
            name="PEEP 12",
            windows=((10.0, 20.0), (40.0, 45.0)),
            modalities=("eit", "emg", "ventilator"),
            start_times=START_TIMES,
            sync_methods=dict.fromkeys(START_TIMES, "manual"),
        ).save(tmp_path / "peep12.yaml")
        for name in ("study.bin", "emg.txt"):
            (tmp_path / name).write_bytes(b"")
        return {
            "name": "two_windows",
            "steps": [
                {"uses": "sync.read_sequence", "with": {"file_path": "peep12.yaml"}},
                {"uses": "eit.load_custom", "with": {"file_path": "study.bin"}},
                {"uses": "emg.load", "with": {"file_path": "emg.txt"}},
                *extra_steps,
            ],
        }

    def test_export_steps_run_once_after_the_join(self, tmp_path):
        from m3resp.workflows import load_spec, run_workflow

        spec = self._two_window_spec(
            tmp_path,
            [
                {
                    "uses": "export.session_summary",
                    "with": {
                        "output_dir": "out",
                        "event_csvs": False,
                        "parameters_csv": False,
                        "postprocessing": False,
                        "structured_export": False,
                    },
                }
            ],
        )

        result = run_workflow(load_spec(spec, root=tmp_path), session=_new_session())

        assert [(item.operation_id, item.window) for item in result.step_records] == [
            ("sync.read_sequence", None),
            ("eit.load_custom", 1),
            ("emg.load", 1),
            ("eit.load_custom", 2),
            ("emg.load", 2),
            ("export.session_summary", None),
        ]
        assert result.context.get("output_dir") == str(tmp_path / "out")

    def test_the_session_holds_the_history_of_each_window(self, tmp_path):
        from m3resp.workflows import load_spec, run_workflow

        session = _new_session()

        run_workflow(
            load_spec(self._two_window_spec(tmp_path, []), root=tmp_path),
            session=session,
        )

        assert [
            (step.name, step.parameters.get("window"))
            for step in session.processing_history
        ] == [
            ("sync.read_sequence", None),
            ("eit.load_custom", 1),
            ("emg.load", 1),
            ("eit.load_custom", 2),
            ("emg.load", 2),
        ]
        provenance = [
            (item.action, item.parameters.get("window")) for item in session.provenance
        ]
        assert provenance[-1] == ("join_windows", None)
        assert ("slice_eit", 1) in provenance
        assert ("slice_emg", 2) in provenance

    def test_a_cancel_keeps_the_joined_windows_that_finished(self, tmp_path):
        from m3resp.workflows import load_spec, run_workflow
        from m3resp.workflows.lifecycle import CancellationToken

        token = CancellationToken()
        finished_in_window_1 = []

        def cancel_after_window_1(event):
            if event["event"] == "step_completed" and event.get("window") == 1:
                finished_in_window_1.append(event["step_id"])
                if len(finished_in_window_1) == 2:
                    token.cancel()

        session = _new_session()
        result = run_workflow(
            load_spec(self._two_window_spec(tmp_path, []), root=tmp_path),
            session=session,
            event_sink=cancel_after_window_1,
            cancellation_token=token,
        )

        assert result.status == "cancelled"
        raw_eit = result.context.get("raw_eit")
        assert raw_eit.values.shape[0] == 200
        assert raw_eit.metadata["windows"] == [1]
        assert [item["window"] for item in session.parameters["windows"]] == [1]
        assert len(result.window_sessions) == 1

    def test_a_window_shorter_than_a_step_window_gives_a_warning(self):
        from types import SimpleNamespace

        from m3resp.core.exceptions import ShortDataWarning
        from m3resp.workflows.engine.execution import _warn_short_windows

        steps = [
            SimpleNamespace(id="baseline", parameters={"window_seconds": 7.5}),
            SimpleNamespace(id="ecg", parameters={"ecg_removal_method": "wavelet"}),
        ]
        sequence = RecordingSequence(
            name="two parts", windows=((0.0, 20.0), (30.0, 40.0)), modalities=("emg",)
        )

        with pytest.warns(ShortDataWarning, match="window 2 .* 10 s long") as caught:
            _warn_short_windows(steps, sequence)

        assert len(caught) == 1
        assert "wavelet ECG removal" in str(caught[0].message)
