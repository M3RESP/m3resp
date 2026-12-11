"""Workflow steps and preprocessing options against direct ReSurfEMG calls.

Moved here from `tests/test_emg_pocc_prerequisites.py` and
`tests/test_multidomain_chain_options.py`, whose other tests check native
behaviour only and so run without `resurfemg` installed.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("resurfemg")

from emg_array_api import signal as as_signal
from resurfemg.postprocessing import features as feat
from resurfemg.postprocessing.baseline import moving_baseline
from resurfemg.preprocessing.filtering import emg_bandpass_butter

from m3resp.emg.processing import preprocess_emg
from m3resp.processing.filters import harmonic_notch_filter
from m3resp.workflows import run_workflow

REPO_ROOT = Path(__file__).resolve().parents[2]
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

NOTCH_FS = 2000.0
NOTCH_SETTINGS = {"notch_base_frequency": 50.0, "notch_max_frequency": 950.0}


@pytest.fixture(scope="module")
def pocc_result():
    """The Pocc prerequisite workflow run on the committed synthetic recordings."""
    return run_workflow(POCC_SPEC)


@pytest.mark.emg
@pytest.mark.ventilator
class TestPoccPrerequisites:
    """`ventilator.pocc_intervals` and `ventilator.pocc_time_product`."""

    def test_crossings_use_resurfemg_moving_pressure_baseline(self, pocc_result):
        """Pocc on/offsets use ReSurfEMG's moving pressure baseline, not PEEP."""
        # ReSurfEMG takes Pocc on/offset against the moving baseline of the
        # airway pressure (percentile 33, 7.5 s window), not the constant PEEP.
        signal = pocc_result.value("ventilator_signals")["airway_pressure"]
        pressure = np.asarray(signal.values, dtype=float)
        fs = float(signal.sample_frequency)
        expected = moving_baseline(
            pressure, int(7.5 * fs), int(0.2 * fs), set_percentile=33
        )

        baseline = pocc_result.value("pressure_baseline").values

        np.testing.assert_array_equal(baseline, expected)
        assert np.ptp(baseline) > 0

    def test_time_products_match_resurfemg_ptpocc(self, pocc_result):
        """Time products match ReSurfEMG's PTPocc, including the area under baseline."""
        # ReSurfEMG's PTPocc (basic_emg_pipeline_annotated.ipynb):
        # calculate_time_products(include_aub=True, aub_window_s=5 * fs,
        # aub_reference_signal=p_vent.y_baseline) = time product against the
        # moving baseline plus the area under that baseline.
        signal = pocc_result.value("ventilator_signals")["airway_pressure"]
        pressure = np.asarray(signal.values, dtype=float)
        fs = float(signal.sample_frequency)
        baseline = pocc_result.value("pressure_baseline").values
        events = pocc_result.value("pocc_events")
        starts = np.asarray([event.start_index for event in events])
        ends = np.asarray([event.end_index for event in events])
        peaks = np.asarray([event.extremum_index for event in events])

        time_products = feat.time_product(
            signal=pressure,
            fs=fs,
            start_idxs=starts,
            end_idxs=ends,
            baseline=baseline,
        )
        aub, _ = feat.area_under_baseline(
            signal=pressure,
            fs=fs,
            peak_idxs=peaks,
            start_idxs=starts,
            end_idxs=ends,
            aub_window_s=int(5 * fs),
            baseline=baseline,
            ref_signal=baseline,
        )

        np.testing.assert_allclose(
            pocc_result.value("pocc_time_products").values,
            np.asarray(time_products) + aub,
        )


@pytest.mark.emg
class TestNotchBeforeBandpass:
    """The `notch_before_bandpass` preprocessing option against ReSurfEMG's band-pass."""

    @staticmethod
    def _preprocess(**kwargs):
        rng = np.random.default_rng(0)
        time = np.arange(int(4 * NOTCH_FS)) / NOTCH_FS
        signal = rng.normal(0.0, 1.0, time.size) + 5.0 * np.sin(2 * np.pi * 50.0 * time)
        processed = preprocess_emg(
            as_signal(signal, NOTCH_FS), remove_ecg=False, **NOTCH_SETTINGS, **kwargs
        )
        return signal, processed

    def test_notch_first_equals_notching_the_raw_signal_then_band_passing(self):
        """With the option, the notch runs on the raw signal before the band-pass."""
        signal, processed = self._preprocess(notch_before_bandpass=True)

        expected = emg_bandpass_butter(
            emg_raw=harmonic_notch_filter(
                signal,
                base_frequency=50.0,
                sample_frequency=NOTCH_FS,
                max_frequency=950.0,
            ),
            high_pass=20.0,
            low_pass=500.0,
            fs_emg=NOTCH_FS,
        )

        np.testing.assert_array_equal(processed["filtered"].values, expected)
        # The last filter named the trace: here the band-pass.
        assert processed["filtered"].name == "emg_bandpass_filtered"

    def test_default_order_is_unchanged(self):
        """By default the band-pass runs first and the notch after it."""
        signal, processed = self._preprocess()

        expected = harmonic_notch_filter(
            emg_bandpass_butter(
                emg_raw=signal, high_pass=20.0, low_pass=500.0, fs_emg=NOTCH_FS
            ),
            base_frequency=50.0,
            sample_frequency=NOTCH_FS,
            max_frequency=950.0,
        )

        np.testing.assert_array_equal(processed["filtered"].values, expected)
        assert processed["filtered"].name == "emg_notch_filtered"
