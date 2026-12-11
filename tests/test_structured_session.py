"""Milestone 2.2 - structured M3Session (plan_stage2.md Sec 14).

Acceptance criterion under test: a session can store EIT and EMG data in the
same structure (``session.signals``/``parameter_results``/``quality``),
populated on the default preprocess/postprocess path. The EIT preprocessing
(``preprocess_eit_recording``) and the EMG adapter are given fixed, fake
outputs, so these tests check how the session stores them.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from m3resp import M3Session
from m3resp.core.exceptions import VariantAlreadyExistsError
from m3resp.data import (
    BreathEvent,
    IntervalData,
    QualityFlag,
    Signal,
)


def _waveform(values: list[float], name: str) -> Signal:
    return Signal(
        values=values,
        time=[0.0, 1.0, 2.0],
        sample_frequency=1.0,
        unit="a.u.",
        name=name,
        modality="eit",
        category="impedance",
        channel="global_impedance",
    )


REPO_ROOT = Path(__file__).resolve().parents[1]
EMG_PATH = REPO_ROOT / "tests" / "data" / "m3resp_multimodal_1_emg.Poly5"


def _fake_eit_preprocessed() -> dict[str, Any]:
    return {
        "raw_global_impedance": _waveform([1.0, 2.0, 3.0], "raw gi"),
        "filtered_global_impedance": _waveform([1.1, 2.1, 3.1], "filtered gi"),
        "respiratory_rate_hz": 0.3,
        "heart_rate_hz": 1.1,
        "breath_intervals": IntervalData(
            name="eit_breaths", modality="eit", intervals=[]
        ),
        "continuous_tiv": None,
        "eeli": None,
        "pixel_tiv": None,
    }


def _use_fake_eit_preprocessing(monkeypatch, make_result) -> None:
    """Make ``session.preprocess_eit()`` return a new ``make_result()``."""

    monkeypatch.setattr(
        "m3resp.core.session.preprocess_eit_recording",
        lambda *args, **kwargs: make_result(),
    )


def _emg_session() -> M3Session:
    """A session with one synthetic EMG channel of 100 Hz noise, loaded."""
    import numpy as np

    fs = 1000.0
    values = np.random.default_rng(0).normal(size=5000)
    session = M3Session(
        emg_loader=lambda *args, **kwargs: {
            "array": values[np.newaxis, :],
            "metadata": {"fs": fs, "labels": ["EMGdi"], "units": ["uV"]},
        }
    )
    session.load_emg("subject.Poly5")
    return session


@pytest.mark.eit
def test_preprocess_eit_populates_typed_collections_on_default_adapter_path(
    monkeypatch,
):
    _use_fake_eit_preprocessing(monkeypatch, _fake_eit_preprocessed)
    session = M3Session()
    session.raw["eit"] = SimpleNamespace(data=object(), path="subject.eit")

    session.preprocess_eit()

    assert len(session.signals) == 2
    assert all(isinstance(s, Signal) for s in session.signals)
    assert {s.modality for s in session.signals.for_modality("eit")} == {"eit"}
    parameter_names = {p.name for p in session.parameter_results}
    assert {"respiratory_rate", "heart_rate"} <= parameter_names
    assert len(session.quality) == 2
    assert all(isinstance(flag, QualityFlag) for flag in session.quality)


@pytest.mark.eit
def test_preprocess_eit_with_custom_callable_does_not_populate_collections():
    session = M3Session()
    session.raw["eit"] = SimpleNamespace(data=object(), path="subject.eit")

    session.preprocess_eit(preprocess=lambda data, **kwargs: {"custom": True})

    assert len(session.signals) == 0
    assert len(session.parameter_results) == 0
    assert len(session.quality) == 0


@pytest.mark.emg
def test_preprocess_emg_populates_signals_on_the_default_path():
    session = _emg_session()

    session.preprocess_emg(remove_ecg=False)

    names = {s.name for s in session.signals}
    assert names == {"EMGdi", "EMGdi_bandpass_filtered", "EMGdi_envelope"}
    processing_states = {s.processing_state for s in session.signals}
    assert "raw" in processing_states
    assert all(s.modality == "emg" for s in session.signals)


@pytest.mark.emg
@pytest.mark.ventilator
def test_postprocess_emg_populates_interval_data_and_quality():
    session = M3Session()
    session.load_emg(str(EMG_PATH), verbose=False)
    session.preprocess_emg(channel=1)
    baseline = session.emg_moving_baseline()
    assert session.detect_emg_breaths(baseline=baseline)

    result = session.postprocess_emg(ventilator=False)

    interval_data = list(session.interval_data.for_modality("emg"))
    assert interval_data
    assert all(isinstance(item, IntervalData) for item in interval_data)
    assert {"time_product", "amplitude"} <= {item.name for item in interval_data}
    emg_flags = [flag for flag in session.quality if flag.modality == "emg"]
    assert emg_flags
    assert all(isinstance(flag, QualityFlag) for flag in emg_flags)
    # Steps that need the ventilator are skipped, with the reason recorded.
    assert result.skipped
    assert session.parameters["emg_postprocessing"]["skipped"] == result.skipped


@pytest.mark.emg
@pytest.mark.eit
def test_session_stores_eit_and_emg_signals_in_the_same_collection(monkeypatch):
    """The Milestone 2.2 acceptance criterion, verbatim."""

    _use_fake_eit_preprocessing(monkeypatch, _fake_eit_preprocessed)
    session = _emg_session()
    session.raw["eit"] = SimpleNamespace(data=object(), path="subject.eit")

    session.preprocess_eit()
    session.preprocess_emg(remove_ecg=False)

    modalities = {s.modality for s in session.signals}
    assert modalities == {"eit", "emg"}


@pytest.mark.eit
def test_preprocess_eit_raises_on_duplicate_variant(monkeypatch):
    """Second write to an already-populated variant must not silently overwrite it.

    Reproduces the ambiguity flagged in PR #23 review: a reference stashed
    from an earlier `preprocess_eit()` call must not change meaning
    underneath the caller just because something else preprocessed again.
    """

    _use_fake_eit_preprocessing(monkeypatch, _fake_eit_preprocessed)
    session = M3Session()
    session.raw["eit"] = SimpleNamespace(data=object(), path="subject.eit")

    session.preprocess_eit()

    with pytest.raises(VariantAlreadyExistsError):
        session.preprocess_eit()

    with pytest.raises(VariantAlreadyExistsError):
        session.preprocess_eit(variant="default")


@pytest.mark.eit
def test_preprocess_eit_overwrite_true_replaces_existing_variant(monkeypatch):
    _use_fake_eit_preprocessing(monkeypatch, _fake_eit_preprocessed)
    session = M3Session()
    session.raw["eit"] = SimpleNamespace(data=object(), path="subject.eit")

    first = session.preprocess_eit()
    second = session.preprocess_eit(overwrite=True)

    assert first is not second
    assert session.processed["eit"] is second
    assert session.processed_variants["eit"]["default"] is second


@pytest.mark.eit
def test_session_allow_overwrite_lets_repeated_preprocess_calls_through(monkeypatch):
    """`allow_overwrite` lets notebook code opt in once instead of passing
    `overwrite=True` on every call, without weakening the default guard for
    code that doesn't set it (e.g. once copied into a reusable workflow)."""

    _use_fake_eit_preprocessing(monkeypatch, _fake_eit_preprocessed)
    session = M3Session(allow_overwrite=True)
    session.raw["eit"] = SimpleNamespace(data=object(), path="subject.eit")

    first = session.preprocess_eit()
    second = session.preprocess_eit()

    assert first is not second
    assert session.processed["eit"] is second


@pytest.mark.eit
def test_session_allow_overwrite_defaults_to_false(monkeypatch):
    _use_fake_eit_preprocessing(monkeypatch, _fake_eit_preprocessed)
    session = M3Session()
    session.raw["eit"] = SimpleNamespace(data=object(), path="subject.eit")

    session.preprocess_eit()

    with pytest.raises(VariantAlreadyExistsError):
        session.preprocess_eit()


@pytest.mark.eit
def test_preprocess_eit_distinct_variants_coexist_without_touching_default(monkeypatch):
    _use_fake_eit_preprocessing(monkeypatch, _fake_eit_preprocessed)
    session = M3Session()
    session.raw["eit"] = SimpleNamespace(data=object(), path="subject.eit")

    session.preprocess_eit(variant="mdn")
    session.preprocess_eit(variant="lowpass")

    assert set(session.processed_variants["eit"]) == {"mdn", "lowpass"}
    assert "eit" not in session.processed

    # A later unnamed call still targets "default" and doesn't collide with
    # either named variant.
    session.preprocess_eit()
    assert set(session.processed_variants["eit"]) == {"mdn", "lowpass", "default"}


@pytest.mark.emg
def test_preprocess_emg_raises_on_duplicate_variant():
    session = _emg_session()

    session.preprocess_emg(variant="mdn", remove_ecg=False)

    with pytest.raises(VariantAlreadyExistsError):
        session.preprocess_emg(variant="mdn", remove_ecg=False)


def _fake_eit_preprocessed_with_tiv() -> dict[str, Any]:
    preprocessed = _fake_eit_preprocessed()
    breaths = [
        BreathEvent("eit", 0.0, 1.0, extremum_time=0.5),
        BreathEvent("eit", 1.0, 2.0, extremum_time=1.5),
    ]
    preprocessed["breath_intervals"] = IntervalData(
        name="eit_breaths", modality="eit", intervals=list(breaths)
    )
    preprocessed["continuous_tiv"] = IntervalData(
        name="continuous_tivs",
        modality="eit",
        intervals=list(breaths),
        values=[1.0, 2.0],
        unit="a.u.",
    )
    return preprocessed


@pytest.mark.eit
def test_breaths_detected_after_preprocessing_are_the_breaths_of_the_tiv_values(
    monkeypatch,
):
    _use_fake_eit_preprocessing(monkeypatch, _fake_eit_preprocessed_with_tiv)
    session = M3Session()
    session.raw["eit"] = SimpleNamespace(data=object(), path="subject.eit")

    session.preprocess_eit()
    [tiv] = session.interval_data
    breaths = session.detect_eit_breaths()

    assert all(stored is used for stored, used in zip(breaths, tiv.intervals))


@pytest.mark.eit
def test_tiv_values_computed_after_breath_detection_use_the_stored_breaths(monkeypatch):
    _use_fake_eit_preprocessing(monkeypatch, _fake_eit_preprocessed_with_tiv)
    session = M3Session()
    session.raw["eit"] = SimpleNamespace(data=object(), path="subject.eit")
    stored = BreathEvent("eit", 0.0, 1.0, extremum_time=0.5)
    session.add_events("eit_breaths", [stored])

    session.preprocess_eit()
    [tiv] = session.interval_data

    assert tiv.intervals[0] is stored
