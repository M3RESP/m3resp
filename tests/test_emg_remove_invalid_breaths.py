"""'emg.remove_invalid_breaths' keeps only the breaths that passed the
chosen per-breath quality flags, and shortens the per-breath values
(`IntervalData`) with them. Flags belong to a breath when they have the same
start and end time. The inputs and the session are left unchanged.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from emg_array_api import breaths, signal

from m3resp.core.session import M3Session
from m3resp.data import BreathEvent, QualityFlag
from m3resp.workflows import run_workflow
from m3resp.workflows.steps.emg import (
    area_under_baseline,
    onoffpeak_baseline_crossing,
    remove_invalid_breaths,
    time_product,
    time_to_peak,
)

pytestmark = pytest.mark.emg

FS = 1000.0
REPO_ROOT = Path(__file__).resolve().parents[1]
EMG_PATH = REPO_ROOT / "tests" / "data" / "emg_data_synth_quiet_breathing.Poly5"


def _session_with_three_breaths() -> tuple[M3Session, dict[str, Any]]:
    """Constant baseline of 1.0. Samples 500-1500 rise above baseline once
    but hold two peaks (800 and 1200), so the first breath's window runs
    past the second peak and is marked invalid. Samples 2000-2500 hold one
    separate, valid breath (peak 2250)."""

    values = np.full(3000, 0.5)
    values[500:1500] = 1.5
    values[800] = 3.0
    values[1200] = 2.5
    values[2000:2500] = 1.5
    values[2250] = 2.0
    envelope = signal(values, FS, name="EMGdi_envelope")
    baseline = signal(np.ones(3000), FS, name="EMGdi_baseline")

    session = M3Session()
    bounded = onoffpeak_baseline_crossing(
        envelope, breaths([800, 1200, 2250], FS), baseline, session=session
    )["emg_breath_events"]
    outputs = {
        "breaths": bounded,
        "time_to_peak": time_to_peak(envelope, bounded, session=session)[
            "time_to_peak"
        ],
        "time_product": time_product(
            envelope, bounded, session=session, baseline=baseline
        )["time_product"],
        "area_under_baseline": area_under_baseline(
            envelope, bounded, baseline, session=session
        )["area_under_baseline"],
    }
    return session, outputs


def _emg_flag(
    name: str, breaths: list[BreathEvent], position: int, passed: bool
) -> QualityFlag:
    breath = breaths[position]
    return QualityFlag(
        name=name,
        passed=passed,
        severity="info",
        modality="emg",
        breath_id=str(position),
        start_time=breath.start_time,
        end_time=breath.end_time,
    )


def test_breath_with_invalid_window_is_removed_and_all_outputs_stay_aligned():
    """A breath with an invalid window is removed from every per-breath output."""
    session, outputs = _session_with_three_breaths()
    all_breaths = outputs["breaths"]
    original_products = np.array(outputs["time_product"].values, copy=True)

    result = remove_invalid_breaths(session=session, **outputs)
    kept = result["valid_breaths"]

    assert kept["breath_numbers"].tolist() == [1, 2]
    assert result["valid_emg_breath_events"] == all_breaths[1:]
    for name in ("time_to_peak", "time_product", "area_under_baseline"):
        feature = kept["features"][name]
        assert feature.intervals == outputs[name].intervals[1:], name
        np.testing.assert_array_equal(
            feature.values, np.asarray(outputs[name].values)[1:], err_msg=name
        )
    assert "pseudo_slope" not in kept["features"], "features not given are left out"

    [removed] = kept["removed"]
    assert removed["breath_number"] == 0
    assert removed["extremum_time"] == pytest.approx(0.8)
    assert removed["failed_flags"] == ["start_end_validity"]
    # The original per-breath output is not changed.
    np.testing.assert_array_equal(outputs["time_product"].values, original_products)


def test_flags_are_matched_to_breaths_by_their_start_and_end():
    """Flags are matched to breaths by time, not by position."""
    session, outputs = _session_with_three_breaths()
    # A check that only covered the last breath (like event timing, which
    # only scores breaths paired with the ventilator).
    session.quality.add(
        _emg_flag("evaluate_event_timing", outputs["breaths"], 2, passed=False)
    )

    kept = remove_invalid_breaths(
        outputs["breaths"],
        session=session,
        flag_names=["start_end_validity", "evaluate_event_timing"],
    )["valid_breaths"]

    assert kept["breath_numbers"].tolist() == [1]
    assert [item["failed_flags"] for item in kept["removed"]] == [
        ["start_end_validity"],
        ["evaluate_event_timing"],
    ]


def test_most_recent_result_of_a_check_counts():
    """When a check ran twice, its latest flag for a breath decides."""
    session, outputs = _session_with_three_breaths()
    session.quality.add(
        _emg_flag("start_end_validity", outputs["breaths"], 0, passed=True)
    )

    kept = remove_invalid_breaths(outputs["breaths"], session=session)["valid_breaths"]

    assert kept["breath_numbers"].tolist() == [0, 1, 2]
    assert kept["removed"] == []


def test_breaths_sharing_a_start_and_end_are_told_apart_by_breath_id():
    """Breaths 0 and 1 share their start and end; each keeps its own flag."""
    session, outputs = _session_with_three_breaths()
    first, second = outputs["breaths"][:2]
    assert (first.start_time, first.end_time) == (second.start_time, second.end_time)

    kept = remove_invalid_breaths(outputs["breaths"], session=session)["valid_breaths"]

    assert [item["breath_number"] for item in kept["removed"]] == [0]


def test_unknown_flag_name_raises():
    """Asking for a flag name with no EMG flags raises ValueError."""
    session, outputs = _session_with_three_breaths()
    with pytest.raises(ValueError, match="no per-breath EMG quality flag named"):
        remove_invalid_breaths(
            outputs["breaths"], session=session, flag_names=["snr_pseudo"]
        )


def test_whole_recording_flag_cannot_be_used():
    """A whole-recording flag is not a per-breath flag and cannot remove breaths."""
    session, outputs = _session_with_three_breaths()
    session.quality.add(
        QualityFlag(
            name="interpeak_dist", passed=False, severity="info", modality="emg"
        )
    )
    with pytest.raises(ValueError, match="no per-breath EMG quality flag"):
        remove_invalid_breaths(
            outputs["breaths"], session=session, flag_names=["interpeak_dist"]
        )


def test_empty_flag_names_raise():
    """At least one flag name is needed."""
    session, outputs = _session_with_three_breaths()
    with pytest.raises(ValueError, match="at least one"):
        remove_invalid_breaths(outputs["breaths"], session=session, flag_names=[])


def _emg_spec() -> dict[str, Any]:
    """An EMG workflow from loading to per-breath values and quality flags."""

    return {
        "name": "emg-remove-invalid-breaths",
        "inputs": {"emg_file": str(EMG_PATH)},
        "steps": [
            {"uses": "emg.load", "with": {"file_path": "@emg_file"}},
            {"uses": "emg.preprocess", "with": {"channel": 1}},
            {"uses": "emg.envelope"},
            {"uses": "emg.moving_baseline"},
            {"uses": "emg.detect_breaths"},
            {"uses": "emg.onoffpeak_baseline_crossing"},
            {"uses": "emg.time_to_peak"},
            {"uses": "emg.pseudo_slope"},
            {"uses": "emg.amplitude"},
            {"uses": "emg.time_product"},
            {"uses": "emg.area_under_baseline"},
            {"uses": "emg.evaluate_bell_curve_error"},
        ],
    }


def test_runs_at_the_end_of_an_emg_workflow():
    """The step runs at the end of an EMG workflow."""

    spec = _emg_spec()
    spec["steps"].append(
        {
            "uses": "emg.remove_invalid_breaths",
            "with": {"flag_names": ["start_end_validity", "evaluate_bell_curve_error"]},
        }
    )

    result = run_workflow(spec, session=M3Session())

    kept = result.value("valid_breaths")
    all_breaths = result.value("emg_breath_events")
    n_kept = len(kept["breath_numbers"])
    assert n_kept + len(kept["removed"]) == len(all_breaths)
    assert result.value("valid_emg_breath_events") == [
        all_breaths[i] for i in kept["breath_numbers"]
    ]
    for key in ("pseudo_slope", "amplitude", "time_product"):
        assert len(kept["features"][key].values) == n_kept, key
    # The full per-breath outputs keep every breath.
    assert len(result.value("time_product").values) == len(all_breaths)


def test_changes_nothing_that_other_steps_read():
    """Removing breaths must not change the full per-breath outputs or the
    session's breath events, quality flags, interval data or signals.
    Other steps (e.g. linking EMG with EIT and ventilator breaths, which
    uses session.events) read these. As long as this holds, it does not
    matter where the step sits in a workflow."""

    result = run_workflow(_emg_spec(), session=M3Session())
    session = result.session
    all_breaths = result.value("emg_breath_events")
    features = {
        key: result.value(key)
        for key in (
            "time_to_peak",
            "pseudo_slope",
            "amplitude",
            "time_product",
            "area_under_baseline",
        )
    }
    # Fail the first three breaths so the step really removes some.
    for position in range(3):
        session.quality.add(
            _emg_flag("manual_check", all_breaths, position, passed=False)
        )

    breaths_before = list(all_breaths)
    values_before = {
        key: np.array(value.values, copy=True) for key, value in features.items()
    }
    events_before = {name: list(events) for name, events in session.events.items()}
    quality_before = list(session.quality.items)
    interval_data_before = list(session.interval_data.items)
    signals_before = list(session.signals.items)

    kept = remove_invalid_breaths(
        all_breaths,
        session=session,
        flag_names=["start_end_validity", "manual_check"],
        **features,
    )["valid_breaths"]
    assert len(kept["removed"]) >= 3

    assert all_breaths == breaths_before
    for key, value in features.items():
        np.testing.assert_array_equal(value.values, values_before[key], err_msg=key)
    assert session.events.keys() == events_before.keys()
    for name, events in events_before.items():
        assert session.events[name] == events, name
    assert session.quality.items == quality_before
    assert session.interval_data.items == interval_data_before
    assert session.signals.items == signals_before
