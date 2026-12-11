"""Tests for the default EMG pipeline: `preprocess_emg`, `detect_breaths` and
`postprocess_emg` in `m3resp.emg.processing`.

The postprocessing tests use a synthetic envelope with known breath peaks and,
where needed, a synthetic `VentilatorRecording` whose volume peaks at the same
times.
"""

from __future__ import annotations

import copy
import warnings
from dataclasses import replace
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest

from m3resp.data.events import BreathEvent, Event
from m3resp.data.parameters import ParameterResult
from m3resp.data.quality import QualityFlag
from m3resp.data.signals import Signal
from m3resp.emg.processing import (
    EMGPostprocessResult,
    breath_detection,
    detect_breaths,
    detect_ecg_peaks,
    postprocess_emg,
    preprocess_emg,
)
from m3resp.emg.processing.filters import _default_low_pass_hz
from m3resp.emg.processing.postprocess import _BOUNDS_REASON, _merge_selections
from m3resp.emg.processing.preprocess import _notch_max_frequency_hz
from m3resp.emg.processing.shared import (
    BASELINE_FUNCTIONS,
    EMG_EVENT_DETECTION_FUNCTIONS,
    EMG_QUALITY_ASSESSMENT_FUNCTIONS,
    FEATURES_FUNCTIONS,
    MULTIMODAL_QUALITY_ASSESSMENT_FUNCTIONS,
    VENTILATOR_EVENT_DETECTION_FUNCTIONS,
    VENTILATOR_QUALITY_ASSESSMENT_FUNCTIONS,
)
from m3resp.modalities.ventilator import VentilatorRecording

# --------------------------------------------------------------------------- #
# Synthetic data
# --------------------------------------------------------------------------- #

FS = 100  # Hz, envelope sampling rate
DURATION_S = 60.0
BREATH_PERIOD_S = 4.0  # 15 breaths per minute
BREATH_SIGMA_S = 0.3
BASELINE_LEVEL = 1.0
PEAK_HEIGHT = 2.0

VENT_FS = 50
PEEP_CMH2O = 5.0

ALL_SELECTIONS = (
    BASELINE_FUNCTIONS,
    EMG_EVENT_DETECTION_FUNCTIONS,
    VENTILATOR_EVENT_DETECTION_FUNCTIONS,
    VENTILATOR_QUALITY_ASSESSMENT_FUNCTIONS,
    FEATURES_FUNCTIONS,
    EMG_QUALITY_ASSESSMENT_FUNCTIONS,
    MULTIMODAL_QUALITY_ASSESSMENT_FUNCTIONS,
)

EMG_FEATURES = {
    "amplitude",
    "area_under_baseline",
    "pseudo_slope",
    "time_to_peak",
    "time_product",
}
VENTILATOR_ONLY = {
    "event_detection.detect_ventilator_breath",
    "event_detection.find_occluded_breaths",
    "quality_assessment.detect_non_consecutive_manoeuvres",
    "quality_assessment.ventilator_respiratory_rate",
}


def _breath_peaks(
    fs: float = FS, duration: float = DURATION_S, period: float = BREATH_PERIOD_S
) -> np.ndarray:
    times = np.arange(period / 2, duration - period / 2, period)
    return np.round(times * fs).astype(int)


def _signal(values: np.ndarray, fs: float, name: str, **kwargs) -> Signal:
    return Signal(
        values=np.asarray(values, dtype=float),
        time=np.arange(len(values)) / fs,
        sample_frequency=fs,
        modality="emg",
        name=name,
        channel=kwargs.pop("channel", "EMGdi"),
        **kwargs,
    )


def _envelope(peaks: np.ndarray) -> Signal:
    n = int(DURATION_S * FS)
    t = np.arange(n)
    sigma = BREATH_SIGMA_S * FS
    env = np.full(n, BASELINE_LEVEL)
    for p in peaks:
        env += PEAK_HEIGHT * np.exp(-0.5 * ((t - p) / sigma) ** 2)
    env += np.random.default_rng(0).normal(0.0, 0.02, n)
    return _signal(env, FS, "EMGdi_envelope", processing_state="processed")


def _flat_baseline(envelope: Signal) -> Signal:
    return _signal(np.full_like(envelope.values, BASELINE_LEVEL), FS, "EMGdi_baseline")


def _point_breaths(peaks: np.ndarray, fs: float = FS) -> list[BreathEvent]:
    """Zero-width EMG breaths at `peaks`, as `detect_breaths` gives them."""
    return [
        BreathEvent(
            modality="emg",
            start_time=p / fs,
            end_time=p / fs,
            extremum_time=p / fs,
            start_index=int(p),
            end_index=int(p),
            extremum_index=int(p),
            sample_frequency=fs,
        )
        for p in peaks
    ]


def _ecg_events(indices: np.ndarray) -> list[Event]:
    return [
        Event(modality="emg", time=i / FS, sample_index=int(i), name="ecg_peak")
        for i in indices
    ]


def _default_selection() -> dict[str, dict[str, bool]]:
    return _merge_selections(*ALL_SELECTIONS)


def _selected_names(selection: dict[str, dict[str, bool]]) -> set[str]:
    return {f"{c}.{n}" for c, fns in selection.items() for n, on in fns.items() if on}


def _computed_names(result: EMGPostprocessResult) -> set[str]:
    """`category.function` of every function whose result is in `result`."""
    names = {f"baseline.{n}" for n in result.baselines}
    names |= {f"event_detection.{n}" for n in result.breath_boundaries}
    names |= {f"features.{n}" for n in result.features}
    if result.respiratory_rate is not None:
        names.add("features.respiratory_rate")
    names |= {f"quality_assessment.{n}" for n in result.quality_flags}
    if result.snr is not None:
        names.add("quality_assessment.snr_pseudo")
    if result.ventilator_respiratory_rate is not None:
        names.add("quality_assessment.ventilator_respiratory_rate")
    detected = "event_detection.detect_ventilator_breath"
    if result.ventilator_breaths and detected not in result.skipped:
        names.add(detected)
    if result.occlusions:
        names.add("event_detection.find_occluded_breaths")
    return names


def _run(envelope: Signal, **kwargs) -> EMGPostprocessResult:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return postprocess_emg(envelope, **kwargs)


# --------------------------------------------------------------------------- #
# Fixtures
# --------------------------------------------------------------------------- #


@pytest.fixture
def peaks() -> np.ndarray:
    return _breath_peaks()


@pytest.fixture
def envelope(peaks: np.ndarray) -> Signal:
    return _envelope(peaks)


@pytest.fixture
def breaths(peaks: np.ndarray) -> list[BreathEvent]:
    return _point_breaths(peaks)


@pytest.fixture
def ecg_peaks(peaks: np.ndarray) -> list[Event]:
    return _ecg_events(peaks + 50)


@pytest.fixture
def ventilator() -> VentilatorRecording:
    """Synthetic ventilator traces.

    Volume peaks at the same times as the EMG breaths. Pressure sits at PEEP
    for half of each cycle, so its median equals PEEP and no occlusions exist.
    """
    n = int(DURATION_S * VENT_FS)
    t = np.arange(n) / VENT_FS
    cycle = 2 * np.pi * t / BREATH_PERIOD_S
    volume = 0.25 * (1 - np.cos(cycle))
    pressure = PEEP_CMH2O + 10.0 * np.clip(np.sin(cycle), 0.0, None)
    return VentilatorRecording(
        data=None,
        path=Path("synthetic_ventilator.txt"),
        fs=VENT_FS,
        volume=volume,
        airway_pressure=pressure,
        flow=np.gradient(volume) * VENT_FS,
    )


@pytest.fixture
def raw_emg() -> Signal:
    fs = 2048
    rng = np.random.default_rng(1)
    return _signal(rng.normal(0.0, 1.0, size=int(10 * fs)), fs, "EMGdi")


@pytest.fixture
def ecg_reference() -> Signal:
    fs = 2048
    rng = np.random.default_rng(2)
    return _signal(rng.normal(0.0, 1.0, size=int(10 * fs)), fs, "ECG", channel="ECG")


# --------------------------------------------------------------------------- #
# Small helpers
# --------------------------------------------------------------------------- #


@pytest.mark.emg
def test_default_low_pass_hz_caps_at_500():
    """The default low-pass is 500 Hz when Nyquist allows it."""
    assert _default_low_pass_hz(2048.0) == 500


@pytest.mark.emg
def test_default_low_pass_hz_stays_below_nyquist_for_low_rates():
    """At low sampling rates the default low-pass is 95% of Nyquist."""
    assert _default_low_pass_hz(500.0) == pytest.approx(237.5)


@pytest.mark.emg
@pytest.mark.parametrize("max_frequency", [None, 0])
def test_notch_max_frequency_defaults_to_nyquist(max_frequency):
    """An unset or zero notch maximum falls back to Nyquist."""
    assert _notch_max_frequency_hz(1000.0, max_frequency) == 500.0


@pytest.mark.emg
def test_notch_max_frequency_keeps_valid_value():
    """A notch maximum below Nyquist is kept."""
    assert _notch_max_frequency_hz(1000.0, 300.0) == 300.0


@pytest.mark.emg
def test_notch_max_frequency_above_nyquist_warns_and_clips():
    """A notch maximum above Nyquist warns and is clipped to Nyquist."""
    with pytest.warns(UserWarning, match="Nyquist"):
        assert _notch_max_frequency_hz(1000.0, 800.0) == 500.0


# --------------------------------------------------------------------------- #
# Selections
# --------------------------------------------------------------------------- #


@pytest.mark.emg
@pytest.mark.eit
@pytest.mark.ventilator
@pytest.mark.multimodal
def test_merge_selections_keeps_functions_from_every_dict():
    """The merged default selection includes EMG, ventilator and multimodal QA."""
    quality = _default_selection()["quality_assessment"]
    for name in (
        "detect_non_consecutive_manoeuvres",  # ventilator QA
        "evaluate_event_timing",  # multimodal QA
        "snr_pseudo",  # EMG QA
        "ventilator_respiratory_rate",
    ):
        assert name in quality


@pytest.mark.emg
@pytest.mark.eit
@pytest.mark.ventilator
@pytest.mark.multimodal
def test_merge_selections_does_not_mutate_inputs():
    """Editing the merged selection leaves the source selections unchanged."""
    before = copy.deepcopy(ALL_SELECTIONS)
    merged = _default_selection()
    merged["quality_assessment"]["snr_pseudo"] = False
    assert before == ALL_SELECTIONS


@pytest.mark.emg
@pytest.mark.ventilator
def test_ventilator_event_selection_has_only_ventilator_functions():
    """The ventilator selection does not list the EMG on/offset detectors."""
    assert set(VENTILATOR_EVENT_DETECTION_FUNCTIONS["event_detection"]) == {
        "detect_ventilator_breath",
        "find_occluded_breaths",
    }


# --------------------------------------------------------------------------- #
# Breath detection
# --------------------------------------------------------------------------- #


@pytest.mark.emg
def test_detect_breaths_returns_point_events_near_true_peaks(envelope, peaks):
    """Detected breaths are point events within 0.2 s of the true peaks."""
    events = detect_breaths(envelope, baseline=_flat_baseline(envelope))

    assert events, "no breaths detected on a clean synthetic envelope"
    tolerance = int(0.2 * FS)
    for event in events:
        index = event.extremum_index
        assert index is not None
        assert event.start_index == event.end_index == index
        assert event.extremum_time == pytest.approx(index / FS)
        assert event.sample_frequency == FS
        assert np.min(np.abs(peaks - index)) <= tolerance


@pytest.mark.emg
def test_detect_breaths_passes_baseline_and_distance(monkeypatch, envelope):
    """The baseline and the minimum distance reach the peak finder."""
    seen: dict = {}

    def spy(array, **kwargs):
        seen.update(kwargs)
        return np.asarray([], dtype=int)

    monkeypatch.setattr(breath_detection, "detect_emg_breath_peaks", spy)
    baseline = _flat_baseline(envelope)
    detect_breaths(envelope, baseline=baseline, distance_seconds=0.5)
    np.testing.assert_array_equal(seen["baseline"], baseline.values)
    assert seen["distance_samples"] == pytest.approx(0.5 * FS)


# --------------------------------------------------------------------------- #
# Preprocessing
# --------------------------------------------------------------------------- #


@pytest.mark.emg
def test_preprocess_returns_expected_fields(raw_emg):
    """Default preprocessing returns every documented field at full length."""
    result = preprocess_emg(raw_emg, remove_ecg=False)
    assert set(result) == {
        "raw",
        "filtered",
        "ecg_cleaned",
        "envelope",
        "ecg_peaks",
        "captures",
    }
    n = len(raw_emg.values)
    assert result["raw"] is raw_emg
    assert len(result["filtered"].values) == len(result["envelope"].values) == n
    assert result["ecg_cleaned"] is None
    assert result["ecg_peaks"] is None


@pytest.mark.emg
def test_preprocess_names_each_trace(raw_emg):
    """Each trace is named after the channel and the step that made it."""
    result = preprocess_emg(raw_emg)
    assert result["raw"].name == "EMGdi"
    assert result["filtered"].name == "EMGdi_bandpass_filtered"
    assert result["ecg_cleaned"].name == "EMGdi_ecg_gated"
    assert result["envelope"].name == "EMGdi_envelope"


@pytest.mark.emg
def test_preprocess_names_the_notch_filtered_trace(raw_emg):
    """With the notch filter after the band-pass, the trace is named for the notch."""
    result = preprocess_emg(raw_emg, remove_ecg=False, notch_base_frequency=50.0)
    assert result["filtered"].name == "EMGdi_notch_filtered"


@pytest.mark.emg
def test_preprocess_names_the_wavelet_denoised_trace(raw_emg):
    """Wavelet ECG removal gives an ``_ecg_wavelet_denoised`` trace."""
    pytest.importorskip("pywt")
    result = preprocess_emg(raw_emg, ecg_removal_method="wavelet")
    assert result["ecg_cleaned"].name == "EMGdi_ecg_wavelet_denoised"


@pytest.mark.emg
def test_preprocess_returns_the_ecg_peaks_used_for_removal(raw_emg, ecg_reference):
    """The ECG peaks found in the reference channel are in the result."""
    result = preprocess_emg(raw_emg, ecg_reference=ecg_reference)
    expected = detect_ecg_peaks(ecg_reference)
    assert [p.sample_index for p in result["ecg_peaks"]] == [
        p.sample_index for p in expected
    ]


@pytest.mark.emg
def test_preprocess_can_skip_envelope(raw_emg):
    """With `compute_envelope=False` no envelope is returned."""
    result = preprocess_emg(raw_emg, remove_ecg=False, compute_envelope=False)
    assert result["envelope"] is None


@pytest.mark.emg
def test_preprocess_rejects_unknown_ecg_method(raw_emg):
    """An unknown ECG removal method raises ValueError."""
    with pytest.raises(ValueError, match="Unknown ECG removal method"):
        preprocess_emg(raw_emg, ecg_removal_method=cast(Any, "nope"))


@pytest.mark.emg
def test_preprocess_records_the_filter_settings_in_captures(raw_emg):
    """The band-pass settings used are captured."""
    captures: dict = {}
    preprocess_emg(
        raw_emg,
        remove_ecg=False,
        high_pass_hz=10.0,
        low_pass_hz=400.0,
        captures=captures,
    )
    assert captures["bandpass"]


@pytest.mark.emg
def test_preprocess_does_not_mutate_input(raw_emg):
    """Preprocessing leaves the input signal unchanged."""
    before = raw_emg.values.copy()
    name = raw_emg.name
    preprocess_emg(raw_emg)
    np.testing.assert_array_equal(raw_emg.values, before)
    assert raw_emg.name == name


# --------------------------------------------------------------------------- #
# Postprocessing: end to end
# --------------------------------------------------------------------------- #


@pytest.mark.emg
@pytest.mark.eit
@pytest.mark.ventilator
@pytest.mark.multimodal
@pytest.mark.parametrize("with_ventilator", [False, True])
def test_every_selected_function_is_either_computed_or_skipped(
    request, envelope, breaths, ecg_peaks, with_ventilator
):
    """Core contract: no selected function silently disappears or appears twice."""
    kwargs = {"ecg_peak_indices": ecg_peaks, "emg_breaths": breaths}
    if with_ventilator:
        kwargs["ventilator_recording"] = request.getfixturevalue("ventilator")

    result = _run(envelope, **kwargs)

    computed = _computed_names(result)
    skipped = set(result.skipped)
    selected = _selected_names(_default_selection())

    assert not (computed & skipped), f"both computed and skipped: {computed & skipped}"
    assert selected <= computed | skipped, f"missing: {selected - computed - skipped}"
    assert skipped <= selected, f"skip reasons for unselected: {skipped - selected}"


@pytest.mark.emg
def test_postprocess_computes_emg_features_with_breaths_and_baseline(
    envelope, breaths, ecg_peaks
):
    """Baselines, features and the EMG checks run with breaths and a baseline."""
    result = _run(envelope, ecg_peak_indices=ecg_peaks, emg_breaths=breaths)
    assert set(result.baselines) == {"moving_baseline", "slopesum_baseline"}
    assert EMG_FEATURES <= set(result.features)
    assert "respiratory_rate" not in result.features
    assert isinstance(result.respiratory_rate, ParameterResult)
    assert result.respiratory_rate.unit == "Hz"
    assert result.respiratory_rate in result.parameters()
    assert result.snr is not None
    assert "percentage_under_baseline" in result.quality_flags
    assert all(isinstance(f, QualityFlag) for f in result.flags())


@pytest.mark.emg
@pytest.mark.ventilator
def test_postprocess_returns_breaths_and_settings(envelope, breaths, ecg_peaks):
    """Postprocessing returns the breaths (now bounded) and the settings used."""
    result = _run(
        envelope,
        ecg_peak_indices=ecg_peaks,
        emg_breaths=breaths,
        baseline_window_seconds=5.0,
    )
    assert [b.extremum_index for b in result.emg_breaths] == [
        b.extremum_index for b in breaths
    ]
    assert result.settings["baseline_window_seconds"] == 5.0
    assert np.isnan(result.settings["peep"])


@pytest.mark.emg
@pytest.mark.eit
@pytest.mark.ventilator
@pytest.mark.multimodal
def test_postprocess_does_not_mutate_caller_selection(envelope, breaths):
    """Postprocessing leaves the caller's function selection unchanged."""
    selection = _default_selection()
    before = copy.deepcopy(selection)
    _run(envelope, emg_breaths=breaths, selected_functions=selection)
    assert selection == before


@pytest.mark.emg
def test_postprocess_without_ecg_peaks_skips_interpeak_distance(envelope, breaths):
    """Without ECG peaks, interpeak_distance is skipped, not called with None."""
    result = _run(envelope, emg_breaths=breaths)
    assert "quality_assessment.interpeak_distance" in result.skipped
    assert "interpeak_distance" not in result.quality_flags


@pytest.mark.emg
@pytest.mark.parametrize("n_breaths", [0, 1])
def test_postprocess_without_enough_breaths_skips_instead_of_raising(
    envelope, breaths, ecg_peaks, n_breaths
):
    """Too few breaths skip features and on/offset detection but keep the baseline."""
    result = _run(envelope, ecg_peak_indices=ecg_peaks, emg_breaths=breaths[:n_breaths])

    assert result.features == {}
    for name in EMG_FEATURES:
        assert f"features.{name}" in result.skipped
    for name in ("onoffpeak_baseline_crossing", "onoffpeak_slope_extrapolation"):
        assert f"event_detection.{name}" in result.skipped
    # The baseline does not need breaths.
    assert result.baselines


@pytest.mark.emg
@pytest.mark.ventilator
def test_postprocess_without_ventilator_reports_ventilator_skips(
    envelope, breaths, ecg_peaks
):
    """Without ventilator data, ventilator-only functions are reported as skipped."""
    result = _run(envelope, ecg_peak_indices=ecg_peaks, emg_breaths=breaths)
    assert VENTILATOR_ONLY <= set(result.skipped)
    assert result.ventilator_breaths == []


@pytest.mark.emg
@pytest.mark.ventilator
def test_postprocess_with_ventilator_computes_ventilator_results(
    envelope, breaths, ecg_peaks, ventilator
):
    """With ventilator data, ventilator breaths and rate checks are computed."""
    result = _run(
        envelope,
        ecg_peak_indices=ecg_peaks,
        emg_breaths=breaths,
        ventilator_recording=ventilator,
    )

    assert abs(len(result.ventilator_breaths) - len(breaths)) <= 1
    assert result.ventilator_respiratory_rate is not None
    assert "evaluate_respiratory_rates" in result.quality_flags
    assert "evaluate_event_timing" in result.quality_flags


@pytest.mark.emg
@pytest.mark.ventilator
def test_event_timing_pairs_breaths_by_nearest_peak(
    envelope, breaths, ecg_peaks, ventilator
):
    """A missed EMG breath leaves one ventilator breath unpaired; the rest pair up."""
    missing_one = breaths[:5] + breaths[6:]
    result = _run(
        envelope,
        ecg_peak_indices=ecg_peaks,
        emg_breaths=missing_one,
        ventilator_recording=ventilator,
    )
    flags = result.quality_flags["evaluate_event_timing"]
    timing = [f for f in flags if f.name == "evaluate_event_timing"]
    unpaired = [f for f in flags if f.name == "evaluate_event_timing_unpaired"]
    # Same-time peaks: every pair is within a fraction of a breath.
    assert all(abs(f.value or 0.0) < BREATH_PERIOD_S / 2 for f in timing)
    assert len(unpaired) == 1
    assert unpaired[0].severity == "warning"
    assert len(timing) + (unpaired[0].value or 0) == len(result.ventilator_breaths)


@pytest.mark.emg
@pytest.mark.ventilator
def test_ventilator_time_shift_puts_the_breaths_on_the_emg_clock(
    envelope, breaths, ecg_peaks, ventilator
):
    """An EMG on later times (a sliced EMG) pairs as before with the matching shift."""
    shift = 100.0
    later = replace(envelope, time=envelope.time + shift)
    later_breaths = [
        replace(
            breath,
            start_time=breath.start_time + shift,
            end_time=breath.end_time + shift,
            extremum_time=breath.extremum_time + shift,
        )
        for breath in breaths
    ]

    def timing(result: EMGPostprocessResult) -> list[tuple[str, bool]]:
        return [
            (flag.name, flag.passed)
            for flag in result.quality_flags["evaluate_event_timing"]
        ]

    common = {"ecg_peak_indices": ecg_peaks, "ventilator_recording": ventilator}
    reference = _run(envelope, emg_breaths=breaths, **common)
    shifted = _run(
        later, emg_breaths=later_breaths, ventilator_time_shift=shift, **common
    )
    unshifted = _run(later, emg_breaths=later_breaths, **common)

    assert timing(shifted) == timing(reference)
    assert timing(unshifted) != timing(reference)
    assert shifted.settings["ventilator_time_shift"] == shift
    # The returned ventilator breaths keep their own times.
    assert [b.extremum_time for b in shifted.ventilator_breaths] == [
        b.extremum_time for b in reference.ventilator_breaths
    ]


@pytest.mark.emg
@pytest.mark.ventilator
def test_ventilator_rate_follows_its_own_selection(envelope, breaths, ventilator):
    """The ventilator rate runs when selected, without 'evaluate_respiratory_rates'."""
    selection = {
        "event_detection": {"detect_ventilator_breath": True},
        "quality_assessment": {"ventilator_respiratory_rate": True},
    }
    result = _run(
        envelope,
        emg_breaths=breaths,
        selected_functions=selection,
        ventilator_recording=ventilator,
    )
    assert result.ventilator_respiratory_rate is not None


@pytest.mark.emg
@pytest.mark.eit
@pytest.mark.ventilator
@pytest.mark.multimodal
def test_unbounded_breaths_skip_window_functions_without_error(
    envelope, breaths, ecg_peaks
):
    """Without on/offset detection the breaths stay zero-width: the window
    features and the checks that need them are skipped, not run on empty
    windows."""
    selection = _default_selection()
    for name in ("onoffpeak_baseline_crossing", "onoffpeak_slope_extrapolation"):
        selection["event_detection"][name] = False
    result = _run(
        envelope,
        ecg_peak_indices=ecg_peaks,
        emg_breaths=breaths,
        selected_functions=selection,
    )

    for name in ("time_to_peak", "pseudo_slope", "time_product", "area_under_baseline"):
        assert result.skipped[f"features.{name}"] == _BOUNDS_REASON
    for name in (
        "percentage_under_baseline",
        "detect_local_high_aub",
        "detect_extreme_time_products",
        "evaluate_bell_curve_error",
    ):
        assert f"quality_assessment.{name}" in result.skipped
    # Features that only need peaks are still computed.
    assert "amplitude" in result.features
    assert result.respiratory_rate is not None


@pytest.mark.emg
def test_postprocess_accepts_detect_breaths_output(envelope):
    """Contract between the detector and postprocessing, without patching."""
    events = detect_breaths(envelope, baseline=_flat_baseline(envelope))
    result = _run(envelope, emg_breaths=events)
    assert [b.extremum_index for b in result.emg_breaths] == [
        e.extremum_index for e in events
    ]


# --------------------------------------------------------------------------- #
# Invalid breath boundaries and raw ventilator recordings
# --------------------------------------------------------------------------- #


def _breaths_with_one_invalid(peaks: np.ndarray) -> list[BreathEvent]:
    """Point breaths with an extra peak right after the fourth one.

    The two neighbours overlap, so onset/offset detection marks one of them
    ``boundaries_valid=False``.
    """
    return _point_breaths(np.sort(np.r_[peaks, peaks[3] + 5]))


@pytest.mark.emg
def test_invalid_breaths_are_kept_by_default(envelope, peaks):
    result = _run(envelope, emg_breaths=_breaths_with_one_invalid(peaks))

    validity = [b.metadata["boundaries_valid"] for b in result.emg_breaths]
    assert validity.count(False) == 1
    assert result.settings["remove_invalid_breaths"] is False
    assert "removed_invalid_breaths" not in result.captures


@pytest.mark.emg
def test_remove_invalid_breaths_leaves_them_out_of_features(envelope, peaks):
    breaths = _breaths_with_one_invalid(peaks)
    kept = _run(envelope, emg_breaths=breaths)
    removed = _run(envelope, emg_breaths=breaths, remove_invalid_breaths=True)

    assert all(b.metadata["boundaries_valid"] for b in removed.emg_breaths)
    assert len(removed.emg_breaths) == len(kept.emg_breaths) - 1
    assert len(removed.captures["removed_invalid_breaths"]) == 1
    assert len(removed.features["amplitude"].values) == len(removed.emg_breaths)
    # The onset/offset detection result still lists every breath.
    for name, boundaries in removed.breath_boundaries.items():
        assert len(boundaries) == len(kept.breath_boundaries[name])


def _raw_ventilator() -> VentilatorRecording:
    """The `ventilator` fixture's traces, as loaded: no channels split yet."""
    n = int(DURATION_S * VENT_FS)
    t = np.arange(n) / VENT_FS
    cycle = 2 * np.pi * t / BREATH_PERIOD_S
    volume = 0.25 * (1 - np.cos(cycle))
    pressure = PEEP_CMH2O + 10.0 * np.clip(np.sin(cycle), 0.0, None)
    payload = {
        "array": np.vstack([pressure, np.gradient(volume) * VENT_FS, volume]),
        "metadata": {
            "fs": VENT_FS,
            "labels": ["Paw", "Flow", "Volume"],
            "units": ["cmH2O", "L/s", "L"],
        },
    }
    return VentilatorRecording(data=payload, path=Path("synthetic_ventilator.txt"))


@pytest.mark.emg
@pytest.mark.ventilator
def test_raw_ventilator_is_preprocessed_into_a_copy(envelope, breaths, ventilator):
    raw = _raw_ventilator()
    from_raw = _run(envelope, emg_breaths=breaths, ventilator_recording=raw)
    from_split = _run(envelope, emg_breaths=breaths, ventilator_recording=ventilator)

    assert from_raw.settings["ventilator_preprocessed_here"] is True
    assert from_split.settings["ventilator_preprocessed_here"] is False
    assert raw.volume is None
    assert raw.fs is None
    assert [b.extremum_index for b in from_raw.ventilator_breaths] == [
        b.extremum_index for b in from_split.ventilator_breaths
    ]
    assert not VENTILATOR_ONLY & set(from_raw.skipped)


@pytest.mark.emg
def test_preprocessing_keeps_its_captures_as_eit_does():
    """`preprocess_emg` returns the in-between values of each step under "captures"."""
    fs = 2048.0
    time = np.arange(int(10 * fs)) / fs
    rng = np.random.default_rng(1)
    emg = Signal(
        values=rng.normal(0.0, 1.0, time.size),
        time=time,
        sample_frequency=fs,
        unit="uV",
        name="emg_1",
    )

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = preprocess_emg(emg)

    assert {"bandpass", "ecg_peaks", "ecg_gating"} <= set(result["captures"])
