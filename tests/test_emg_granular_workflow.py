"""Regression coverage for the granular `emg.*` postprocessing steps.

Confirms the per-function `emg.*` workflow steps (src/m3resp/workflows/steps/emg/)
are a faithful factoring of `M3Session.postprocess_emg`, not a behavioral
rewrite, by running both against the same committed sample data and
comparing numeric output.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from m3resp.core.session import M3Session
from m3resp.workflows import run_workflow

pytestmark = [pytest.mark.emg, pytest.mark.ventilator]

np = pytest.importorskip("numpy")

REPO_ROOT = Path(__file__).resolve().parents[1]
EMG_PATH = REPO_ROOT / "tests" / "data" / "emg_data_synth_quiet_breathing.Poly5"
VENT_PATH = REPO_ROOT / "tests" / "data" / "vent_data_synth_quiet_breathing.Poly5"

GRANULAR_SPEC = {
    "name": "emg-granular-postprocess",
    "inputs": {"emg_file": str(EMG_PATH), "vent_file": str(VENT_PATH)},
    "steps": [
        {"uses": "emg.load", "with": {"file_path": "@emg_file"}},
        {"uses": "ventilator.load", "with": {"file_path": "@vent_file"}},
        {"uses": "emg.preprocess", "with": {"channel": 0, "high_pass_hz": 80}},
        {"uses": "emg.envelope", "with": {"window_seconds": 0.5}},
        {
            "uses": "emg.moving_baseline",
            "with": {"window_seconds": 7.5, "step_seconds": 0.2, "percentile": 33.0},
        },
        # The default minimum width: these breaths are narrower than 1 s.
        {"uses": "emg.detect_breaths"},
        {
            "uses": "ventilator.channels",
            "with": {
                "airway_pressure_channel": 0,
                "flow_channel": 1,
                "volume_channel": 2,
            },
        },
        {"uses": "ventilator.find_occluded_breaths"},
        {"uses": "ventilator.detect_breaths", "with": {"breath_width_seconds": 0.5}},
        {"uses": "ventilator.detect_non_consecutive_manoeuvres"},
    ],
}


def _reference_session():
    """The same processing through the session methods and `postprocess_emg`."""
    session = M3Session()
    session.load_emg(str(EMG_PATH), verbose=False)
    session.preprocess_emg(
        channel=0, high_pass_hz=80, envelope_window_seconds=0.5, remove_ecg=False
    )
    baseline = session.emg_moving_baseline(
        window_seconds=7.5, step_seconds=0.2, percentile=33.0
    )
    session.detect_emg_breaths(baseline=baseline)
    session.load_ventilator(str(VENT_PATH), verbose=False)
    session.preprocess_ventilator(
        airway_pressure_channel=0, flow_channel=1, volume_channel=2
    )
    result = session.postprocess_emg(
        ventilator_breath_width_seconds=0.5,
        baseline_window_seconds=7.5,
        baseline_step_seconds=0.2,
        baseline_percentile=33.0,
        selected_functions={
            "baseline": {"moving_baseline": True},
            "event_detection": {
                "find_occluded_breaths": True,
                "detect_ventilator_breath": True,
            },
            "quality_assessment": {"detect_non_consecutive_manoeuvres": True},
        },
    )
    return session, result


def test_granular_emg_workflow_matches_monolithic_postprocess():
    """The step-by-step EMG workflow gives the same results as `postprocess_emg`."""
    result = run_workflow(GRANULAR_SPEC)
    reference_session, reference = _reference_session()

    np.testing.assert_allclose(
        result.value("emg_envelope").values,
        reference_session.processed["emg"]["envelope"].values,
    )
    np.testing.assert_allclose(
        result.value("baseline").values,
        reference.baselines["moving_baseline"].values,
    )
    assert [b.extremum_index for b in result.value("emg_breath_events")] == [
        b.extremum_index for b in reference_session.events["emg_breaths"]
    ]
    ventilator_breaths = result.value("ventilator_breath_events")
    assert [b.extremum_index for b in ventilator_breaths] == [
        b.extremum_index for b in reference.ventilator_breaths
    ]
    assert [b.extremum_index for b in result.value("pocc_events")] == [
        occlusion.extremum_index for occlusion in reference.occlusions
    ]
    assert [
        flag.passed for flag in result.value("detect_non_consecutive_manoeuvres_flags")
    ] == [
        flag.passed
        for flag in reference.quality_flags["detect_non_consecutive_manoeuvres"]
    ]
    assert result.session.events["ventilator_breaths"] == ventilator_breaths
    assert len(result.value("emg_breath_events")) > 0
    assert len(ventilator_breaths) > 0
    assert len(result.value("pocc_events")) > 0
