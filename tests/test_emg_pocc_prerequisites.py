"""Stage 2 ReSurfEMG gap migration, Phase 4 (plan/stage2/
2_resurfemg_gap_migration_implementation_plan.md): Pocc interval and
pressure-time-product prerequisite steps for `emg.pocc_quality`.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from m3resp.data import IntervalData, Signal
from m3resp.data.events import BreathEvent
from m3resp.workflows import run_workflow

pytestmark = [pytest.mark.emg, pytest.mark.ventilator]

np = pytest.importorskip("numpy")

REPO_ROOT = Path(__file__).resolve().parents[1]
EMG_PATH = REPO_ROOT / "tests" / "data" / "emg_data_synth_quiet_breathing.Poly5"
VENT_PATH = REPO_ROOT / "tests" / "data" / "vent_data_synth_quiet_breathing.Poly5"

POCC_SPEC = {
    "name": "pocc-prerequisites",
    "inputs": {"emg_file": str(EMG_PATH), "vent_file": str(VENT_PATH)},
    "steps": [
        {"uses": "emg.load", "with": {"file_path": "@emg_file"}},
        {"uses": "ventilator.load", "with": {"file_path": "@vent_file"}},
        {"uses": "ventilator.channels"},
        {"uses": "ventilator.find_occluded_breaths"},
        {"uses": "ventilator.pocc_intervals"},
        {"uses": "ventilator.pocc_time_product"},
    ],
}


class TestPoccIntervals:
    """`ventilator.pocc_intervals`: on/offsets, validity and baseline settings."""

    def test_sets_start_end_validity_on_ventilator_modality_events(self):
        """Each Pocc of find_occluded_breaths gets a start, end and validity."""
        detected = run_workflow({**POCC_SPEC, "steps": POCC_SPEC["steps"][:4]})
        result = run_workflow(POCC_SPEC)
        peaks = [event.extremum_index for event in detected.value("pocc_events")]
        events = result.value("pocc_events")

        assert len(peaks) > 0
        assert [event.extremum_index for event in events] == peaks
        for event in events:
            assert isinstance(event, BreathEvent)
            assert event.modality == "ventilator"
            assert event.metadata["event_type"] == "pocc"
            assert event.start_index <= event.extremum_index <= event.end_index
            assert event.start_time == event.start_index / event.sample_frequency
            assert isinstance(event.metadata["valid"], bool)

        assert result.session.events["pocc_breaths"] == events

    def test_baseline_parameters_are_passed_through(self):
        """A lower `baseline_percentile` gives a baseline that is never higher."""
        spec = {**POCC_SPEC, "steps": [*POCC_SPEC["steps"]]}
        spec["steps"][-2] = {
            "uses": "ventilator.pocc_intervals",
            "with": {"baseline_percentile": 20.0},
        }
        low = run_workflow(spec).value("pressure_baseline")
        default = run_workflow(POCC_SPEC).value("pressure_baseline")
        assert isinstance(default, Signal)
        assert np.all(low.values <= default.values)
        assert np.any(low.values < default.values)

    def test_does_not_assume_emg_and_ventilator_fs_are_equal(self):
        """Pocc events carry the ventilator's sampling rate, not the EMG's."""
        result = run_workflow(POCC_SPEC)
        emg_fs = result.session.emg.sample_frequency
        vent_fs = result.value("ventilator_signals")["airway_pressure"].sample_frequency
        assert emg_fs != vent_fs
        # Every Pocc event's sample_frequency is the ventilator's, not EMG's.
        assert all(
            event.sample_frequency == vent_fs for event in result.value("pocc_events")
        )


class TestPoccTimeProduct:
    """`ventilator.pocc_time_product`: values, units and ReSurfEMG equivalence."""

    def test_writes_one_value_per_pocc_with_combined_pressure_time_unit(self):
        """One time product per Pocc is written in cmH2O*s as a ventilator result."""
        result = run_workflow(POCC_SPEC)
        time_products = result.value("pocc_time_products")
        events = result.value("pocc_events")

        assert isinstance(time_products, IntervalData)
        assert len(time_products.values) == len(events)
        assert time_products.intervals == events
        assert time_products.unit == "cmH2O*s"
        assert time_products.modality == "ventilator"
        assert time_products.category == "airway_pressure"
        assert np.all(np.asarray(time_products.values) > 0)
        assert time_products in result.session.interval_data

    def test_area_under_baseline_can_be_left_out(self):
        """`include_aub=False` gives the plain window integral."""
        from m3resp.processing.metrics import window_integral

        spec = {**POCC_SPEC, "steps": [*POCC_SPEC["steps"]]}
        spec["steps"][-1] = {
            "uses": "ventilator.pocc_time_product",
            "with": {"include_aub": False},
        }
        result = run_workflow(spec)
        pressure = result.value("ventilator_signals")["airway_pressure"]
        events = result.value("pocc_events")
        expected = window_integral(
            np.asarray(pressure.values),
            float(pressure.sample_frequency),
            np.asarray([event.start_index for event in events]),
            np.asarray([event.end_index for event in events]),
            result.value("pressure_baseline").values,
        )
        np.testing.assert_array_equal(
            result.value("pocc_time_products").values, expected
        )
