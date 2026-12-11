"""Warning when recordings that were never synchronized are compared (#115).

`session.sync_methods` records, per recording, how it was placed on the
shared clock. Steps that compare recordings on different clocks warn
(`UnsynchronizedDataWarning`) when one of them has no record.
"""

from __future__ import annotations

import json
import os
import warnings

import numpy as np
import pytest
from emg_array_api import breaths

from m3resp.core.exceptions import UnsynchronizedDataWarning
from m3resp.core.session import M3Session
from m3resp.data.events import BreathEvent
from m3resp.workflows.steps.emg.quality_events import evaluate_event_timing
from m3resp.workflows.steps.sync import skip

FS = 10.0


def _payload(n_samples: int = 100) -> dict:
    return {
        "array": np.zeros((3, n_samples)),
        "metadata": {"fs": FS, "labels": ["pressure", "flow", "volume"]},
    }


def _session() -> M3Session:
    return M3Session(emg_loader=lambda path, **kwargs: _payload())


def _breath(modality: str, peak: float) -> BreathEvent:
    return BreathEvent(modality, peak - 0.5, peak + 0.5, extremum_time=peak)


def _with_breaths(session: M3Session, *modalities: str) -> M3Session:
    for modality in modalities:
        session.add_events(f"{modality}_breaths", [_breath(modality, 2.0)])
    return session


def _link_warnings(session: M3Session) -> list[str]:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        session.link_breaths()
    return [
        str(w.message)
        for w in caught
        if issubclass(w.category, UnsynchronizedDataWarning)
    ]


class TestLinkBreaths:
    @pytest.mark.emg
    @pytest.mark.eit
    def test_warns_when_nothing_was_synchronized(self):
        session = _with_breaths(_session(), "eit", "emg")

        messages = _link_warnings(session)

        assert len(messages) == 1
        assert (
            "link_breaths compares the EIT recording and the EMG recording"
            in (messages[0])
        )
        assert "they were never synchronized" in messages[0]
        assert "skip_synchronization()" in messages[0]

    @pytest.mark.emg
    @pytest.mark.eit
    def test_no_warning_after_synchronize_raw_modalities(self):
        session = _with_breaths(_session(), "eit", "emg")
        session.synchronize_raw_modalities(offset_seconds={"emg": 0.0})

        assert _link_warnings(session) == []
        assert session.sync_methods == {"eit": "manual", "emg": "manual"}

    @pytest.mark.emg
    @pytest.mark.eit
    @pytest.mark.ventilator
    @pytest.mark.multimodal
    def test_no_warning_after_synchronize_multimodal_breaths(self):
        session = _with_breaths(_session(), "eit", "emg")
        session.synchronize_multimodal_breaths(offset_seconds={"emg": 0.0})

        assert _link_warnings(session) == []
        assert session.sync_methods == {"eit": "manual", "emg": "manual"}

    @pytest.mark.emg
    @pytest.mark.eit
    def test_no_warning_after_skip_synchronization(self):
        session = _with_breaths(_session(), "eit", "emg")

        skipped = session.skip_synchronization()

        assert skipped == ["eit", "emg"]
        assert session.sync_methods == {"eit": "none", "emg": "none"}
        assert _link_warnings(session) == []
        assert session.provenance[-2].action == "skip_synchronization"

    @pytest.mark.emg
    def test_no_warning_for_breaths_from_a_single_modality(self):
        session = _with_breaths(_session(), "emg")

        assert _link_warnings(session) == []

    @pytest.mark.emg
    @pytest.mark.ventilator
    def test_no_warning_when_the_ventilator_came_in_the_emg_file(self):
        # Airway pressure recorded in the EMG file shares the EMG's clock.
        session = _session()
        session.load_emg("biopac.txt")
        session.load_ventilator("biopac.txt")
        _with_breaths(session, "emg", "ventilator")

        assert _link_warnings(session) == []

    @pytest.mark.emg
    @pytest.mark.eit
    @pytest.mark.ventilator
    @pytest.mark.multimodal
    def test_names_only_the_recording_that_was_never_synchronized(self):
        session = _with_breaths(_session(), "eit", "emg")
        session.synchronize_raw_modalities(offset_seconds={"emg": 0.0})
        session.load_ventilator("ventilator.txt", source="ventilator")
        _with_breaths(session, "ventilator")

        messages = _link_warnings(session)

        assert len(messages) == 1
        assert "ventilator recording 'default' was never synchronized" in messages[0]


class TestSkipSynchronization:
    @pytest.mark.emg
    @pytest.mark.ventilator
    def test_already_synchronized_recordings_keep_their_record(self):
        session = _session()
        session.load_emg("emg.txt")
        session.synchronize_raw_modalities(offset_seconds={"emg": 0.0})
        session.load_ventilator("ventilator.txt", source="ventilator")

        skipped = session.skip_synchronization()

        assert skipped == ["ventilator:default"]
        assert session.sync_methods == {"emg": "manual", "ventilator:default": "none"}

    @pytest.mark.emg
    def test_the_workflow_step_calls_the_session_method(self):
        session = _session()
        session.load_emg("emg.txt")

        assert skip(session) == {"skipped_recordings": ["emg"]}
        assert session.sync_methods == {"emg": "none"}


class TestLoadingClearsTheRecord:
    @pytest.mark.emg
    @pytest.mark.eit
    def test_reloading_a_recording_clears_its_start_time_and_record(self):
        # A reloaded file is a new recording, back at its full length: an
        # older start time (e.g. moved by slicing) no longer applies.
        session = _session()
        session.load_emg("emg.txt")
        session.synchronize_raw_modalities(
            offset_seconds={"emg": -2.0}, reference_modality="eit"
        )
        session.slice_emg(1.0)

        session.load_emg("emg.txt")

        assert "emg" not in session.start_times
        assert "emg" not in session.sync_methods
        assert session.start_times["eit"] == 0.0

    @pytest.mark.emg
    @pytest.mark.ventilator
    def test_reloading_a_standalone_ventilator_clears_only_its_own_record(self):
        session = _session()
        session.load_emg("emg.txt")
        session.load_ventilator("ventilator.txt", source="ventilator")
        session.synchronize_raw_modalities(
            offset_seconds={"ventilator:default": 3.0}, reference_modality="emg"
        )

        session.load_ventilator("ventilator.txt", source="ventilator")

        assert "ventilator:default" not in session.start_times
        assert "ventilator:default" not in session.sync_methods
        assert session.sync_methods["emg"] == "manual"


class TestEvaluateEventTimingUsesTheSharedClock:
    def _run(self, session: M3Session) -> np.ndarray:
        """The ventilator-minus-EMG peak delays of the paired breaths."""
        flags = evaluate_event_timing(
            breaths([10, 110], FS),  # EMG breaths at 1 s and 11 s
            breaths([15, 115], FS, modality="ventilator"),  # at 1.5 s and 11.5 s
            session=session,
        )["evaluate_event_timing_flags"]
        return np.array(
            [flag.value for flag in flags if flag.name == "evaluate_event_timing"]
        )

    @pytest.mark.emg
    @pytest.mark.ventilator
    def test_a_standalone_ventilator_is_moved_by_its_start_time(self):
        session = _session()
        session.load_emg("emg.txt")
        session.load_ventilator("ventilator.txt", source="ventilator")
        session.synchronize_raw_modalities(
            offset_seconds={"emg": 0.0, "ventilator": 2.0}, reference_modality="emg"
        )

        delta = self._run(session)

        # The ventilator starts 2 s later on the shared clock.
        np.testing.assert_allclose(delta, [2.5, 2.5])

    @pytest.mark.emg
    @pytest.mark.eit
    @pytest.mark.ventilator
    @pytest.mark.multimodal
    def test_ventilator_data_from_the_emg_file_keeps_its_timing(self):
        session = _session()
        session.load_emg("biopac.txt")
        session.load_ventilator("biopac.txt")
        session.synchronize_raw_modalities(
            offset_seconds={"emg": -2.0}, reference_modality="eit"
        )

        with warnings.catch_warnings():
            warnings.simplefilter("error", UnsynchronizedDataWarning)
            delta = self._run(session)

        np.testing.assert_allclose(delta, [0.5, 0.5])

    @pytest.mark.emg
    @pytest.mark.ventilator
    def test_warns_when_a_standalone_ventilator_was_never_synchronized(self):
        session = _session()
        session.load_emg("emg.txt")
        session.load_ventilator("ventilator.txt", source="ventilator")

        with pytest.warns(UnsynchronizedDataWarning, match="emg.evaluate_event_timing"):
            self._run(session)


@pytest.mark.emg
@pytest.mark.eit
@pytest.mark.ventilator
@pytest.mark.multimodal
def test_the_exported_summary_records_the_synchronization(tmp_path):
    session = _session()
    session.load_emg("emg.txt")
    session.synchronize_raw_modalities(
        offset_seconds={"emg": 1.5}, reference_modality="eit"
    )

    session.export_summary(str(tmp_path))

    with open(os.path.join(tmp_path, "summary.json"), encoding="utf-8") as file:
        summary = json.load(file)
    assert summary["synchronization"] == {
        "start_times": {"eit": 0.0, "emg": 1.5, "ventilator": 0.0},
        "sync_methods": {"emg": "manual"},
    }
