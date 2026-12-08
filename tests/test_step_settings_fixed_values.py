"""Step settings for values that the processing code used as fixed numbers.

Each setting has the old value as its default, and the step gives the value to
the processing function.
"""

from __future__ import annotations

import inspect
from types import SimpleNamespace
from typing import Any

import pytest

from m3resp.workflows.engine._shared import _ensure_steps_registered
from m3resp.workflows.registry import STEP_REGISTRY

np = pytest.importorskip("numpy")

_ensure_steps_registered()

#: (step, setting, default)
NEW_SETTINGS = [
    ("emg.detect_breaths", "min_breath_width_seconds", 0.2),
    ("emg.detect_breaths", "distance_seconds", 0.5),
    ("emg.detect_breaths", "prominence_factor", 0.5),
    ("emg.preprocess", "bandpass_order", 3),
    ("emg.bandpass_filter", "order", 3),
    ("emg.ecg_detect_peaks", "bandpass_high_pass_hz", 1.0),
    ("emg.ecg_detect_peaks", "bandpass_low_pass_hz", None),
    ("emg.ecg_detect_peaks", "bandpass_order", 3),
    ("emg.evaluate_bell_curve_error", "bell_threshold", 40.0),
    ("emg.evaluate_event_timing", "min_delta_seconds", 0.0),
    ("emg.evaluate_event_timing", "max_delta_seconds", None),
    ("emg.respiratory_rate", "outlier_percentile", 33.0),
    ("emg.respiratory_rate", "outlier_factor", 3.0),
    ("ventilator.respiratory_rate", "outlier_percentile", 33.0),
    ("ventilator.respiratory_rate", "outlier_factor", 3.0),
    ("ventilator.detect_breaths", "threshold_fraction", 0.25),
    ("ventilator.detect_breaths", "prominence_fraction", 0.10),
    ("ventilator.detect_breaths", "threshold_refined_fraction", 0.5),
    ("ventilator.detect_breaths", "prominence_refined_fraction", 0.5),
    ("ventilator.find_occluded_breaths", "prominence_factor", 0.8),
    ("ventilator.find_occluded_breaths", "min_width_seconds", 0.1),
    ("ventilator.find_occluded_breaths", "distance_seconds", 0.5),
    ("eit.detect_rates", "welch_overlap", 0.5),
    ("eit.detect_breaths", "averaging_window_seconds", 15.0),
    ("eit.detect_breaths", "amplitude_cutoff_fraction", 0.25),
    ("eit.detect_breaths", "invalid_data_removal_window_seconds", 0.5),
    ("eit.detect_breaths", "invalid_data_removal_percentile", 5),
    ("eit.detect_breaths", "invalid_data_removal_multiplier", 4),
]


class _Spy:
    """Record the keyword arguments of a call and return a fixed value."""

    def __init__(self, result: Any = None) -> None:
        self.kwargs: dict[str, Any] = {}
        self.result = result

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        self.kwargs = kwargs
        return self.result


def _step(name: str):
    return STEP_REGISTRY[name].func


@pytest.mark.parametrize(("step", "setting", "default"), NEW_SETTINGS)
def test_setting_is_declared_with_the_old_value(step, setting, default):
    definition = STEP_REGISTRY[step]
    [parameter] = [p for p in definition.parameters if p.name == setting]

    assert parameter.default == default
    assert not parameter.required
    signature = inspect.signature(definition.func)
    assert signature.parameters[setting].default == default


def test_emg_detect_breaths_passes_the_peak_settings():
    seen = _Spy(result=["events"])
    session = SimpleNamespace(detect_emg_breaths=seen)

    out = _step("emg.detect_breaths")(
        session,
        min_breath_width_seconds=0.3,
        distance_seconds=0.8,
        prominence_factor=0.7,
    )

    assert out == {"emg_breath_events": ["events"]}
    assert seen.kwargs == {
        "baseline": None,
        "min_breath_width_seconds": 0.3,
        "distance_seconds": 0.8,
        "prominence_factor": 0.7,
        "variant": None,
    }


@pytest.mark.parametrize(
    ("step", "module", "data_key"),
    [
        (
            "emg.respiratory_rate",
            "m3resp.workflows.steps.emg.features",
            "respiratory_rate",
        ),
        (
            "ventilator.respiratory_rate",
            "m3resp.workflows.steps.ventilator.features",
            "ventilator_respiratory_rate",
        ),
    ],
)
def test_respiratory_rate_passes_the_outlier_settings(
    monkeypatch, step, module, data_key
):
    seen = _Spy(result=12.0)
    monkeypatch.setattr(f"{module}.respiratory_rate_from_indices", seen)

    out = _step(step)(
        [0, 100, 200], {"fs": 100.0}, outlier_percentile=50.0, outlier_factor=2.0
    )

    assert out == {data_key: 12.0}
    assert seen.kwargs == {"outlier_percentile": 50.0, "outlier_factor": 2.0}


def test_ventilator_detect_breaths_passes_the_fractions(monkeypatch):
    seen = _Spy(result=[10, 20])
    monkeypatch.setattr(
        "m3resp.workflows.steps.ventilator.detection.detect_ventilator_breath_peaks",
        seen,
    )

    _step("ventilator.detect_breaths")(
        {"volume": np.zeros(50), "fs": 100.0},
        threshold_fraction=0.3,
        prominence_fraction=0.2,
        threshold_refined_fraction=0.6,
        prominence_refined_fraction=0.7,
    )

    assert seen.kwargs["threshold_fraction"] == 0.3
    assert seen.kwargs["prominence_fraction"] == 0.2
    assert seen.kwargs["threshold_refined_fraction"] == 0.6
    assert seen.kwargs["prominence_refined_fraction"] == 0.7


def test_find_occluded_breaths_passes_the_peak_settings(monkeypatch):
    module = "m3resp.workflows.steps.ventilator.detection"
    seen = _Spy(result=[5])
    monkeypatch.setattr(f"{module}.detect_occluded_breath_peaks", seen)
    monkeypatch.setattr(
        f"{module}._airway_pressure", lambda signals, step: (np.zeros(50), "paw")
    )

    out = _step("ventilator.find_occluded_breaths")(
        {"fs": 100.0},
        peep=5.0,
        prominence_factor=0.6,
        min_width_seconds=0.2,
        distance_seconds=1.0,
    )

    np.testing.assert_array_equal(out["pocc_indices"], [5])
    assert seen.kwargs == {
        "sample_frequency": 100.0,
        "peep": 5.0,
        "prominence_factor": 0.6,
        "min_width_seconds": 0.2,
        "distance_seconds": 1.0,
    }


def test_eit_detect_breaths_passes_the_detection_settings(monkeypatch):
    module = "m3resp.workflows.steps.eit.signals"
    monkeypatch.setattr(f"{module}._as_signal", lambda signal, **_: signal)
    monkeypatch.setattr(f"{module}.find_breaths", lambda signal, settings: [])
    monkeypatch.setattr(
        f"{module}.breaths_to_interval_data", lambda breaths, **_: "intervals"
    )

    out = _step("eit.detect_breaths")(
        "signal",
        averaging_window_seconds=10.0,
        amplitude_cutoff_fraction=0.3,
        invalid_data_removal_window_seconds=1.0,
        invalid_data_removal_percentile=10,
        invalid_data_removal_multiplier=3,
    )

    settings = out["breath_detector"]
    assert out["breath_intervals"] == "intervals"
    assert settings.averaging_window_duration == 10.0
    assert settings.amplitude_cutoff_fraction == 0.3
    assert settings.invalid_data_removal_window_length == 1.0
    assert settings.invalid_data_removal_percentile == 10
    assert settings.invalid_data_removal_multiplier == 3


def _record_bandpass(monkeypatch, module) -> list[dict[str, Any]]:
    calls: list[dict[str, Any]] = []

    def spy(values, **kwargs):
        calls.append(kwargs)
        return values

    monkeypatch.setattr(module, "bandpass_filter", spy)
    return calls


def test_detect_ecg_peaks_uses_the_bandpass_settings(monkeypatch):
    from m3resp.emg.processing import ecg

    calls = _record_bandpass(monkeypatch, ecg)

    ecg.detect_ecg_peaks(
        np.random.default_rng(0).normal(size=2048),
        sample_frequency=2048.0,
        bandpass_high_pass_hz=5.0,
        bandpass_low_pass_hz=200.0,
        bandpass_order=4,
    )

    assert calls == [
        {"cutoff_frequency": (5.0, 200.0), "sample_frequency": 2048.0, "order": 4}
    ]


def test_detect_ecg_peaks_default_bandpass_is_unchanged(monkeypatch):
    from m3resp.emg.processing import ecg

    calls = _record_bandpass(monkeypatch, ecg)

    ecg.detect_ecg_peaks(
        np.random.default_rng(0).normal(size=4000), sample_frequency=4000.0
    )

    assert calls == [
        {"cutoff_frequency": (1.0, 500), "sample_frequency": 4000.0, "order": 3}
    ]


def test_bandpass_filter_emg_passes_the_order(monkeypatch):
    from m3resp.emg.processing import defaults

    calls = _record_bandpass(monkeypatch, defaults)

    defaults.bandpass_filter_emg(np.zeros(10), sample_frequency=2048.0, order=5)

    assert calls[0]["order"] == 5


def test_ventilator_peak_fractions_change_the_peaks():
    from m3resp.processing.peaks import detect_ventilator_breath_peaks

    fs = 100.0
    time = np.arange(0, 30, 1 / fs)
    small_and_large = np.where(np.sin(2 * np.pi * time / 6) > 0, 1.0, 0.3)
    volume = np.clip(np.sin(2 * np.pi * time / 3), 0, None) * small_and_large

    default = detect_ventilator_breath_peaks(volume, width_samples=10)
    explicit = detect_ventilator_breath_peaks(
        volume,
        width_samples=10,
        threshold_fraction=0.25,
        prominence_fraction=0.10,
        threshold_refined_fraction=0.5,
        prominence_refined_fraction=0.5,
    )
    lenient = detect_ventilator_breath_peaks(
        volume,
        width_samples=10,
        threshold_refined_fraction=0.1,
        prominence_refined_fraction=0.1,
    )

    np.testing.assert_array_equal(default, explicit)
    assert len(default) == 5
    assert len(lenient) == 10


def test_session_takes_the_changed_ventilator_fractions():
    from m3resp.workflows.defaults import session_method_defaults

    defaults = {
        "ventilator.detect_breaths": {
            "breath_width_seconds": 0.4,
            "threshold_refined_fraction": 0.6,
        }
    }

    assert session_method_defaults(defaults, "detect_ventilator_breaths") == {
        "breath_width_seconds": 0.4,
        "threshold_refined_fraction": 0.6,
    }
