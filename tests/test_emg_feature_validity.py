"""Breath features are computed for every detected breath, including
breaths whose onset/offset window is marked invalid. The validity flag
from 'emg.onoffpeak_baseline_crossing' is kept alongside the features, and
added to the session's quality flags, so the user can decide which breaths
to use; the feature values themselves are never replaced with NaN. The
same holds for the Pocc pressure-time product.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from emg_array_api import breaths, signal

from m3resp.core.session import M3Session
from m3resp.processing.intervals import onoff_from_baseline_crossings
from m3resp.processing.metrics import time_to_peak as _time_to_peak
from m3resp.processing.metrics import window_integral
from m3resp.workflows.steps.emg import (
    area_under_baseline,
    onoffpeak_baseline_crossing,
    pseudo_slope,
    time_product,
    time_to_peak,
)
from m3resp.workflows.steps.ventilator import pocc_time_product

FS = 1000.0
PEAK_INDICES = [800, 1200, 2250]


def _two_overlapping_breaths_and_one_clean_breath() -> tuple[dict[str, Any], Any, Any]:
    """Envelope with a constant baseline of 1.0, as arrays.

    Samples 500-1500 rise above baseline once but hold two peaks (800 and
    1200). The first peak's window then runs past the second peak, so the
    first breath is marked invalid. Samples 2000-2500 hold one separate
    breath (peak 2250) that is valid.
    """
    n_samples = 3000
    envelope = np.full(n_samples, 0.5)
    envelope[500:1500] = 1.5
    envelope[800] = 3.0
    envelope[1200] = 2.5
    envelope[2000:2500] = 1.5
    envelope[2250] = 2.0
    baseline = np.ones(n_samples)
    peak_indices = np.array(PEAK_INDICES)
    processed_emg = {"envelope": envelope, "fs": FS}
    return processed_emg, baseline, peak_indices


def _bounded_breaths(session: M3Session) -> tuple[Any, Any, dict[str, Any]]:
    """The envelope and baseline Signals and the step's breaths and flags."""
    processed_emg, baseline_values, peak_indices = (
        _two_overlapping_breaths_and_one_clean_breath()
    )
    envelope = signal(processed_emg["envelope"], FS, name="EMGdi_envelope")
    baseline = signal(baseline_values, FS, name="EMGdi_baseline")
    result = onoffpeak_baseline_crossing(
        envelope, breaths(peak_indices, FS), baseline, session=session
    )
    return envelope, baseline, result


@pytest.mark.emg
def test_invalid_breath_keeps_its_computed_features():
    """A breath with invalid on/offsets keeps its features and is flagged invalid."""
    session = M3Session()
    envelope, baseline, result = _bounded_breaths(session)
    bounded = result["emg_breath_events"]
    validity = [flag.passed for flag in result["start_end_validity_flags"]]
    assert validity == [False, True, True]
    starts = np.array([breath.start_index for breath in bounded])
    ends = np.array([breath.end_index for breath in bounded])

    times = time_to_peak(envelope, bounded, session=session)["time_to_peak"]
    slopes = pseudo_slope(envelope, bounded, session=session)["pseudo_slope"]
    products = time_product(envelope, bounded, session=session, baseline=baseline)[
        "time_product"
    ]
    areas = area_under_baseline(envelope, bounded, baseline, session=session)[
        "area_under_baseline"
    ]

    for feature in (times, slopes, products, areas):
        values = np.asarray(feature.values, dtype=float)
        assert len(values) == len(PEAK_INDICES), feature.name
        assert np.all(np.isfinite(values)), "no breath should be set to NaN"
        assert feature.intervals == bounded, feature.name

    expected_samples, _ = _time_to_peak(envelope.values, starts, ends)
    np.testing.assert_allclose(times.values, np.asarray(expected_samples) / FS)
    np.testing.assert_array_equal(
        products.values,
        window_integral(envelope.values, FS, starts, ends, baseline.values),
    )


@pytest.mark.emg
def test_onset_offset_validity_is_added_to_the_session_quality_flags():
    """On/offset validity becomes one EMG quality flag per breath."""
    session = M3Session()
    _, _, result = _bounded_breaths(session)
    bounded = result["emg_breath_events"]

    flags = result["start_end_validity_flags"]
    assert [flag.passed for flag in flags] == [False, True, True]
    assert [flag.breath_id for flag in flags] == ["0", "1", "2"]
    for flag, breath in zip(flags, bounded, strict=True):
        assert flag.name == "start_end_validity"
        assert flag.modality == "emg"
        assert (flag.start_time, flag.end_time) == (
            breath.start_time,
            breath.end_time,
        )
        assert flag.metadata["detected_start_index"] == breath.start_index
        assert flag.metadata["detected_end_index"] == breath.end_index
        assert any(flag is stored for stored in session.quality)
    assert [breath.extremum_index for breath in bounded] == PEAK_INDICES

    # The first breath's window runs past the second peak, so its offset
    # is the side marked invalid.
    assert flags[0].metadata["valid_start"] is True
    assert flags[0].metadata["valid_end"] is False


@pytest.mark.emg
@pytest.mark.ventilator
def test_invalid_pocc_manoeuvre_keeps_its_pressure_time_product():
    """An invalid Pocc manoeuvre keeps its pressure-time product."""
    processed_emg, baseline, peak_indices = (
        _two_overlapping_breaths_and_one_clean_breath()
    )
    pressure = processed_emg["envelope"]
    starts, ends, _valid_starts, _valid_ends, valid_peaks = (
        onoff_from_baseline_crossings(pressure, baseline, peak_indices)
    )
    assert valid_peaks == [False, True, True]

    pressure_signal = signal(
        pressure, FS, name="airway_pressure", modality="ventilator", unit="cmH2O"
    )
    result = pocc_time_product(
        {"airway_pressure": pressure_signal},
        breaths(peak_indices, FS, starts=starts, ends=ends, modality="ventilator"),
        signal(baseline, FS, name="pressure_baseline", modality="ventilator"),
        session=M3Session(),
        include_aub=False,
    )

    time_products = result["pocc_time_products"].values
    assert np.all(np.isfinite(time_products)), "no manoeuvre should be set to NaN"
    np.testing.assert_array_equal(
        time_products, window_integral(pressure, FS, starts, ends, baseline)
    )
