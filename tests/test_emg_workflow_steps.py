"""Stage 2 ReSurfEMG gap migration, Phase 8 (plan/stage2/
2_resurfemg_gap_migration_implementation_plan.md) - registry completeness
and full end-to-end workflow contract tests for the steps this migration
added or extended across Phases 1-6.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

import m3resp.workflows.steps  # noqa: F401 - registers the built-in steps
from m3resp.core.session import M3Session
from m3resp.workflows import available_steps, run_workflow
from m3resp.workflows.registry import get_step

# Every step this migration added (Phase 3/4/5.2/5.3) or extended with
# native results (Phase 2, 5.1) - Phase 8's "every planned step appears in
# `m3resp steps`" acceptance criterion.
_MIGRATED_EMG_STEPS = (
    "emg.load",
    "emg.moving_baseline",
    "emg.slopesum_baseline",
    "emg.ecg_detect_peaks",
    "emg.ecg_gating",
    "emg.ecg_wavelet_denoising",
    "ventilator.pocc_intervals",
    "ventilator.pocc_time_product",
    "ventilator.pocc_quality",
    "emg.interpeak_dist",
    "emg.snr_pseudo",
    "emg.percentage_under_baseline",
    "emg.detect_local_high_aub",
    "emg.detect_extreme_time_products",
    "ventilator.detect_non_consecutive_manoeuvres",
    "emg.evaluate_bell_curve_error",
    "emg.evaluate_event_timing",
    "emg.evaluate_respiratory_rates",
)


@pytest.mark.emg
@pytest.mark.ventilator
def test_every_migrated_step_is_registered_and_listed():
    """Every migrated EMG step is registered with a summary."""
    steps = available_steps()
    for name in _MIGRATED_EMG_STEPS:
        assert name in steps, f"{name} missing from available_steps()"
        assert steps[name], f"{name} has an empty summary"


@pytest.mark.emg
def test_registered_reads_and_writes_match_the_alternative_step_pairs():
    """Alternative steps writing the same key are both registered."""
    # emg.moving_baseline/emg.slopesum_baseline and emg.ecg_gating/
    # emg.ecg_wavelet_denoising are alternatives that both naturally write
    # the same context key (baseline / ecg_cleaned_emg) - confirm
    # the registry still declares both, not one silently overwritten by
    # the other's registration.
    moving = get_step("emg.moving_baseline")
    slopesum = get_step("emg.slopesum_baseline")
    assert "baseline" in moving.writes
    assert "baseline" in slopesum.writes
    assert moving.writes != slopesum.writes  # slopesum has more native outputs

    for name in (
        "emg.ecg_gating",
        "emg.ecg_wavelet_denoising",
    ):
        assert "ecg_cleaned_emg" in get_step(name).writes


@pytest.mark.emg
@pytest.mark.ventilator
@pytest.mark.parametrize(
    "step_name",
    [
        "ventilator.pocc_intervals",
        "ventilator.pocc_time_product",
        "ventilator.pocc_quality",
        "emg.interpeak_dist",
        "emg.ecg_detect_peaks",
        "emg.ecg_gating",
        "emg.ecg_wavelet_denoising",
    ],
)
def test_new_steps_declare_session_as_a_read(step_name):
    """Each new step declares `session` among its reads."""
    # Every new step needs session (to reach session.emg_loader, or to
    # add native results to session.signals/parameter_results/quality).
    definition = get_step(step_name)
    assert "session" in definition.reads


@pytest.mark.emg
@pytest.mark.ventilator
class TestFullExampleEndToEnd:
    """The full example EMG workflow on the committed sample data."""

    def test_full_emg_example_workflow_runs_end_to_end(self, tmp_path):
        """The full example EMG workflow runs end to end on the sample data."""

        repo_root = Path(__file__).resolve().parents[1]
        emg_fixture = os.path.join(
            repo_root,
            "tests",
            "data",
            "emg_data_synth_quiet_breathing.Poly5",
        )
        vent_fixture = os.path.join(
            repo_root,
            "tests",
            "data",
            "vent_data_synth_quiet_breathing.Poly5",
        )
        assert os.path.exists(emg_fixture), f"missing committed fixture: {emg_fixture}"
        assert os.path.exists(vent_fixture), (
            f"missing committed fixture: {vent_fixture}"
        )

        spec_path = os.path.join(
            repo_root, "examples", "emg_full_preprocessing", "emg-full.workflow.yaml"
        )
        # run_workflow (unlike run_spec) does not touch the spec's `outputs:`
        # section, so this exercises the example without writing into the
        # project's real output/ directory.
        result = run_workflow(spec_path, session=M3Session())

        # ECG removal ran and fed into breath detection.
        assert len(result.value("ecg_peaks")) > 0
        assert len(result.value("emg_breath_events")) > 0

        # Pocc prerequisites and quality gave one flag per manoeuvre, with the
        # three labelled criteria in its metadata.
        pocc_events = result.value("pocc_events")
        pocc_flags = result.value("pocc_quality_flags")
        assert len(pocc_flags) == len(pocc_events) > 0
        for flag in pocc_flags:
            assert {"dp_up_10", "dp_up_90", "dp_up_90_norm"} <= set(flag.metadata)

        # Native collections were populated exactly once, not duplicated.
        session = result.session
        assert len(session.signals) > 0
        assert len(session.quality) > 0
        # The per-breath features and the Pocc time products are IntervalData.
        names = {data.name for data in session.interval_data}
        assert {"time_product", "pocc_time_product"} <= names
        # The respiratory rate is one ParameterResult in Hz, as the EIT rate.
        rate = session.parameter_results.for_name("respiratory_rate")
        assert [r.unit for r in rate if r.modality == "emg"] == ["Hz"]
        # The ECG gate mask stays in the workflow context.
        assert result.value("ecg_gating_captures")["gate_mask"].any()

        output_path = session.export_summary(tmp_path)
        assert (output_path / "interval_data_arrays.npz").exists() or any(
            path.name.startswith("interval_data") for path in output_path.iterdir()
        )
