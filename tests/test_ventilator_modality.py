"""`VentilatorRecording` and `M3Session.load_ventilator`, the ventilator
counterparts of the EIT/EMG loading path.

Ventilator data used to reach a session only as a keyword argument to
`postprocess_emg` or via the `emg.load_ventilator` workflow step, which stashed
a bare payload dict in `session.raw["vent"]`. It is now loaded like any other
modality, and `session.raw["ventilator"]` holds a recording object exactly as
`raw["eit"]`/`raw["emg"]` do.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from eit_file_data_cases import stand_in_eit_loader

from m3resp.core.session import M3Session
from m3resp.modalities.ventilator import (
    VentilatorRecording,
    keep_samples,
    ventilator_payload,
    ventilator_raw,
)


def _payload(n_samples: int = 100, fs: float = 10.0) -> dict:
    return {
        "array": np.arange(3 * n_samples, dtype=float).reshape(3, n_samples),
        "metadata": {"fs": fs, "labels": ["pressure", "flow", "volume"]},
    }


def _session(payload: dict | None = None) -> M3Session:
    data = payload if payload is not None else _payload()
    return M3Session(
        emg_loader=lambda path, **kwargs: data,
    )


class TestLoadVentilator:
    @pytest.mark.emg
    @pytest.mark.ventilator
    def test_returns_the_loader_payload(self):
        payload = _payload()
        assert _session(payload).load_ventilator("vent.txt") is payload

    @pytest.mark.emg
    @pytest.mark.ventilator
    def test_stores_a_recording_on_the_session(self):
        session = _session()
        session.load_ventilator("subject.txt")

        assert isinstance(session.ventilator, VentilatorRecording)
        assert session.ventilator.path == Path("subject.txt")

    @pytest.mark.emg
    @pytest.mark.ventilator
    def test_unpacks_metadata_sample_rate_and_array(self):
        session = _session()
        session.load_ventilator("subject.txt")

        assert session.ventilator.fs == 10.0
        assert session.ventilator.metadata["labels"] == ["pressure", "flow", "volume"]
        assert session.ventilator.raw.shape == (3, 100)

    @pytest.mark.emg
    @pytest.mark.ventilator
    def test_raw_holds_the_recording_under_both_keys(self):
        session = _session()
        session.load_ventilator("subject.txt")

        assert session.raw["ventilator"] is session.ventilator
        assert session.raw["vent"] is session.ventilator

    @pytest.mark.emg
    @pytest.mark.ventilator
    def test_records_provenance_like_the_other_loaders(self):
        session = _session()
        session.load_ventilator("subject.txt")

        entry = session.provenance[-1]
        assert entry.action == "load_ventilator"
        assert entry.modality == "ventilator"
        assert entry.parameters["path"] == "subject.txt"

    @pytest.mark.emg
    @pytest.mark.eit
    @pytest.mark.ventilator
    @pytest.mark.multimodal
    def test_sits_alongside_eit_and_emg_in_provenance(self):

        session = M3Session(
            eit_loader=stand_in_eit_loader,
            emg_loader=lambda path, **kwargs: _payload(),
        )
        session.load_eit("subject.eit")
        session.load_emg("subject.edf")
        session.load_ventilator("subject.txt")

        assert [entry.action for entry in session.provenance] == [
            "load_eit",
            "load_emg",
            "load_ventilator",
        ]


@pytest.mark.emg
@pytest.mark.ventilator
class TestLoaderInjection:
    def test_has_no_ventilator_loader_by_default(self):
        assert _session().ventilator_loader is None

    def test_loading_still_flows_through_the_emg_loader(self):
        # Ventilator channels usually arrive in the same multi-channel file as
        # the sEMG, so injecting one EMG loader must cover both without a
        # second injection - even though processing is now native.
        payload = _payload()
        session = _session(payload)
        assert session.load_ventilator("shared.txt") is payload

    def test_a_dedicated_loader_can_be_injected(self):
        ventilator_payload_dict = _payload()
        session = M3Session(
            emg_loader=lambda path, **kwargs: {"emg": True},
            ventilator_loader=lambda path, **kwargs: ventilator_payload_dict,
        )
        session.load_ventilator("vent.txt")

        assert session.ventilator.data is ventilator_payload_dict


class TestPayloadUnwrapping:
    @pytest.mark.emg
    @pytest.mark.ventilator
    def test_unwraps_a_recording(self):
        session = _session()
        session.load_ventilator("subject.txt")
        assert ventilator_payload(ventilator_raw(session)) is session.ventilator.data

    @pytest.mark.emg
    @pytest.mark.ventilator
    def test_accepts_a_bare_legacy_dict(self):
        # Stage 1 stored the payload directly under `raw["vent"]`.
        session = _session()
        payload = _payload()
        session.raw["vent"] = payload
        assert ventilator_payload(ventilator_raw(session)) is payload

    @pytest.mark.ventilator
    @pytest.mark.parametrize("value", [None, {}, {"no_array": 1}, object()])
    def test_returns_none_for_anything_without_a_payload(self, value):
        assert ventilator_payload(value) is None


class TestCuttingALoadedRecording:
    # `keep_samples` is what `slice_ventilator`, `slice_emg` and `slice_eit`
    # use to cut ventilator data. Keeping samples 10 to 100 at 10 Hz removes
    # the first second.
    @pytest.mark.emg
    @pytest.mark.ventilator
    def test_cuts_the_payload_in_place(self):
        session = _session()
        session.load_ventilator("subject.txt", source="ventilator")

        keep_samples(session.ventilator, 10, 100)

        assert session.ventilator.data["array"].shape[1] == 90

    @pytest.mark.emg
    @pytest.mark.ventilator
    def test_refreshes_the_recordings_convenience_fields(self):
        # `.raw` must not keep pointing at the array from before the cut.
        session = _session()
        session.load_ventilator("subject.txt", source="ventilator")

        keep_samples(session.ventilator, 10, 100)

        assert session.ventilator.raw is session.ventilator.data["array"]
        assert session.ventilator.raw.shape[1] == 90

    @pytest.mark.emg
    @pytest.mark.ventilator
    def test_both_raw_keys_observe_the_cut(self):
        session = _session()
        session.load_ventilator("subject.txt", source="ventilator")

        keep_samples(session.raw["vent"], 10, 100)

        assert session.raw["vent"].data["array"].shape[1] == 90
        assert session.raw["ventilator"] is session.raw["vent"]

    @pytest.mark.ventilator
    def test_a_legacy_bare_dict_is_still_cut(self):
        payload = _payload()

        keep_samples(payload, 10, 100)

        assert payload["array"].shape[1] == 90


@pytest.mark.emg
@pytest.mark.ventilator
class TestWorkflowStepDelegates:
    def test_load_ventilator_step_populates_the_session_recording(self):
        import m3resp.workflows.steps  # noqa: F401 - registers built-in steps
        from m3resp.workflows.registry import get_step

        session = _session()
        result = get_step("ventilator.load").func(session=session, file_path="vent.txt")

        # The step gives the typed recording the session now carries.
        assert result["ventilator_recording"] is session.ventilator
        assert isinstance(session.ventilator, VentilatorRecording)
        assert session.provenance[-1].action == "load_ventilator"
