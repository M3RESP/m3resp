import os
from pathlib import Path

import pytest
from eit_file_data_cases import stand_in_eit_loader

from m3resp import BreathEvent, M3Session


@pytest.mark.emg
@pytest.mark.eit
def test_session_loads_modalities_with_injected_adapters():
    session = M3Session(
        eit_loader=stand_in_eit_loader,
        emg_loader=lambda path, **kwargs: {
            "array": [[0.0, 1.0, 0.0]],
            "metadata": {"fs": 100.0},
        },
    )

    session.load_eit("subject.eit", vendor="sentec")
    session.load_emg("subject.edf")

    assert session.raw["eit"].vendor == "sentec"
    assert session.raw["emg"].path == Path("subject.edf")
    assert [entry.action for entry in session.provenance] == ["load_eit", "load_emg"]


@pytest.mark.emg
@pytest.mark.eit
@pytest.mark.ventilator
@pytest.mark.multimodal
def test_detection_alignment_and_export(tmp_path):
    session = M3Session(
        eit_loader=stand_in_eit_loader,
        emg_loader=lambda *args, **kwargs: {
            "array": [[0.0, 1.0, 0.0]],
            "metadata": {"fs": 100.0},
        },
    )
    session.load_eit("subject.eit", vendor="sentec")
    session.load_emg("subject.edf")

    def detector(data, **kwargs):
        return [BreathEvent("eit", 1.0, 2.0, extremum_time=1.5)]

    session.detect_eit_breaths(detector=detector)
    synchronized = session.synchronize_multimodal_breaths(offset_seconds=0.5)
    output_dir = session.export_summary(tmp_path)

    assert synchronized["eit_breaths"][0].start_time == 1.0
    assert session.parameters["alignment"]["reference_modality"] == "eit"
    assert session.parameters["alignment"]["fallback_reference_modality"] == "eit"
    assert os.path.exists(os.path.join(output_dir, "summary.json"))
    assert os.path.exists(os.path.join(output_dir, "eit_breaths.csv"))


@pytest.mark.emg
def test_session_event_helpers_keep_events_dict_as_backing_store():
    session = M3Session()
    events = [BreathEvent("emg", 0.0, 1.0, extremum_time=0.5)]

    stored = session.add_events("emg_breaths", events)

    assert stored == events
    assert session.events["emg_breaths"] == events
    assert session.get_events("emg_breaths") == events
    assert session.get_events("missing", default=[]) == []


@pytest.mark.emg
@pytest.mark.ventilator
def test_session_stores_ventilator_breaths_found_by_emg_postprocessing():
    np = pytest.importorskip("numpy")
    from m3resp.data import Signal

    fs = 100.0
    t = np.arange(int(20 * fs)) / fs
    # Volume peaks every 4 s, at 2, 6, 10, 14 and 18 s.
    volume = 0.25 * (1 - np.cos(2 * np.pi * t / 4.0))
    pressure = 5.0 + 10.0 * np.clip(np.sin(2 * np.pi * t / 4.0), 0.0, None)
    payload = {
        "array": np.vstack([pressure, np.gradient(volume) * fs, volume]),
        "metadata": {"fs": fs, "labels": ["Paw", "Flow", "Volume"]},
    }
    session = M3Session(ventilator_loader=lambda *args, **kwargs: payload)
    session.load_ventilator("ventilator.txt", source="ventilator")
    session.processed["emg"] = {
        "raw": None,
        "filtered": None,
        "ecg_cleaned": None,
        "envelope": Signal(
            values=np.abs(np.sin(2 * np.pi * t / 4.0)),
            time=t,
            sample_frequency=fs,
            modality="emg",
            name="EMGdi_envelope",
            channel="EMGdi",
        ),
        "ecg_peaks": None,
    }

    session.postprocess_emg(ventilator_breath_width_seconds=0.4)

    breaths = session.events["ventilator_breaths"]
    assert [breath.modality for breath in breaths] == ["ventilator"] * len(breaths)
    np.testing.assert_allclose(
        [breath.extremum_time for breath in breaths], [2.0, 6.0, 10.0, 14.0, 18.0]
    )
    # The raw recording was preprocessed first, and that result is stored.
    assert session.processed["ventilator"] is not None
    assert "default" in session.processed_variants["ventilator"]
    assert session.ventilator.volume is not None
    assert session.ventilator.fs == fs


@pytest.mark.emg
@pytest.mark.eit
@pytest.mark.ventilator
@pytest.mark.multimodal
def test_session_aligns_eit_emg_and_ventilator_events_with_offset_map():
    # Uses the legacy "vent" spelling for both the event modality
    # and the offset key: it must keep aligning correctly, even though the
    # recorded offsets are normalized to the canonical "ventilator".
    session = M3Session()
    eit_events = [BreathEvent("eit", 1.0, 2.0, extremum_time=1.5)]
    emg_events = [BreathEvent("emg", 1.0, 2.0, extremum_time=1.5)]
    vent_events = [BreathEvent("vent", 1.0, 2.0, extremum_time=1.5)]
    session.add_events("eit_breaths", eit_events)
    session.add_events("emg_breaths", emg_events)
    session.add_events("ventilator_breaths", vent_events)

    synchronized = session.synchronize_multimodal_breaths(
        offset_seconds={"eit": -0.1, "emg": 0.25, "vent": 0.0}
    )

    assert synchronized["eit_breaths"][0].start_time == 0.9
    assert synchronized["emg_breaths"][0].start_time == 1.25
    assert synchronized["ventilator_breaths"][0].start_time == 1.0
    assert session.events["emg_breaths"][0].start_time == 1.0
    assert session.parameters["alignment"]["reference_modality"] == "ventilator"
    assert session.parameters["alignment"]["fallback_reference_modality"] is None
    assert session.parameters["alignment"]["offset_seconds"] == {
        "eit": -0.1,
        "emg": 0.25,
        "ventilator": 0.0,
    }
    assert session.provenance[-1].action == "synchronize_multimodal_breaths"


@pytest.mark.emg
@pytest.mark.eit
@pytest.mark.ventilator
@pytest.mark.multimodal
def test_session_alignment_offsets_are_relative_to_the_reference_modality():
    # Every other test in this module resolves a reference modality whose own
    # configured offset happens to be 0, which cannot distinguish "applied
    # raw" from "applied relative to the reference" - both give the same
    # answer. This one gives the reference modality a nonzero offset, which
    # only the relative computation gets right: a modality's events must not
    # move relative to themselves just because they were named the reference.
    session = M3Session()
    session.add_events("eit_breaths", [BreathEvent("eit", 1.0, 2.0)])
    session.add_events("emg_breaths", [BreathEvent("emg", 1.0, 2.0)])
    session.add_events("ventilator_breaths", [BreathEvent("vent", 1.0, 2.0)])

    synchronized = session.synchronize_multimodal_breaths(
        offset_seconds={"eit": 0.2, "emg": 0.7, "ventilator": 0.2},
        reference_modality="eit",
    )

    assert synchronized["eit_breaths"][0].start_time == pytest.approx(1.0)
    assert synchronized["emg_breaths"][0].start_time == pytest.approx(1.5)
    assert synchronized["ventilator_breaths"][0].start_time == pytest.approx(1.0)
    assert session.parameters["alignment"]["offset_seconds"] == pytest.approx(
        {"eit": 0.0, "emg": 0.5, "ventilator": 0.0}
    )
    assert session.parameters["alignment"]["configured_offset_seconds"] == {
        "eit": 0.2,
        "emg": 0.7,
        "ventilator": 0.2,
    }


@pytest.mark.emg
@pytest.mark.eit
@pytest.mark.ventilator
@pytest.mark.multimodal
def test_session_scalar_alignment_offsets_emg_only_and_rejects_unknown_method():
    session = M3Session()
    session.add_events("eit_breaths", [BreathEvent("eit", 1.0, 2.0)])
    session.add_events("emg_breaths", [BreathEvent("emg", 1.0, 2.0)])
    session.add_events("ventilator_breaths", [BreathEvent("vent", 1.0, 2.0)])

    synchronized = session.synchronize_multimodal_breaths(offset_seconds=0.5)

    assert synchronized["eit_breaths"][0].start_time == 1.0
    assert synchronized["emg_breaths"][0].start_time == 1.5
    assert synchronized["ventilator_breaths"][0].start_time == 1.0

    try:
        session.align_modalities(method="timestamp")
    except ValueError as exc:
        assert "manual_offset" in str(exc)
    else:
        raise AssertionError(
            "Expected unsupported alignment method to raise ValueError"
        )
