"""The separate EMG preprocessing steps: channel, notch filter, band-pass filter, envelope."""

from __future__ import annotations

from pathlib import Path

import pytest
from emg_array_api import signal

from m3resp.core.session import M3Session
from m3resp.data import Signal
from m3resp.processing.windows import rolling_envelope
from m3resp.workflows import run_workflow
from m3resp.workflows.steps.emg import (
    bandpass_filter,
    envelope,
    notch_filter,
    preprocess,
    select_channel,
)

pytestmark = pytest.mark.emg

np = pytest.importorskip("numpy")

REPO_ROOT = Path(__file__).resolve().parents[1]
EMG_PATH = REPO_ROOT / "tests" / "data" / "emg_data_synth_quiet_breathing.Poly5"
FS = 2048.0


@pytest.fixture
def loaded_session() -> M3Session:
    session = M3Session()
    session.load_emg(str(EMG_PATH), verbose=False)
    return session


def _trace(values: np.ndarray, name: str = "EMGdi_bandpass_filtered") -> Signal:
    return signal(values, FS, name=name, channel="EMGdi")


@pytest.mark.parametrize("notch_before_bandpass", [True, False])
def test_separate_steps_give_the_same_trace_as_emg_preprocess(
    loaded_session, notch_before_bandpass
):
    """Channel, band-pass and notch steps in sequence match `emg.preprocess`."""
    settings = {"high_pass_hz": 20.0, "low_pass_hz": 500.0}
    notch = {"base_frequency": 50.0, "max_frequency": 950.0, "quality_factor": 30.0}

    combined = preprocess(
        loaded_session,
        channel=1,
        notch_base_frequency=50.0,
        notch_max_frequency=950.0,
        notch_quality_factor=30.0,
        notch_before_bandpass=notch_before_bandpass,
        **settings,
    )["filtered_emg"]

    trace = select_channel(loaded_session, channel=1)["raw_emg"]
    if notch_before_bandpass:
        trace = notch_filter(trace, session=loaded_session, **notch)["filtered_emg"]
    trace = bandpass_filter(trace, session=loaded_session, **settings)["filtered_emg"]
    if not notch_before_bandpass:
        trace = notch_filter(trace, session=loaded_session, **notch)["filtered_emg"]

    np.testing.assert_array_equal(trace.values, combined.values)
    processed = loaded_session.processed["emg"]
    assert processed["filtered"] is trace
    assert processed["envelope"] is None


def test_envelope_follows_the_chosen_window_and_method():
    """`emg.envelope` uses the requested window and method and records them."""
    rng = np.random.default_rng(3)
    values = rng.normal(size=4096)
    session = M3Session()

    result = envelope(
        session=session, filtered=_trace(values), window_seconds=0.3, method="median"
    )["emg_envelope"]

    expected = rolling_envelope(values, window_length=int(0.3 * FS), method="median")
    np.testing.assert_array_equal(result.values, expected)
    assert result.name == "EMGdi_envelope"
    parameters = result.metadata["parameters"]
    assert parameters["source"] == "EMGdi_bandpass_filtered"
    assert parameters["window_samples"] == int(0.3 * FS)
    assert session.processed["emg"]["envelope"] is result


def test_rms_envelope_of_a_constant_is_that_constant():
    """The RMS envelope of a constant signal is that constant."""
    result = envelope(
        session=M3Session(), filtered=_trace(np.full(2048, 3.0)), window_seconds=0.25
    )

    np.testing.assert_allclose(result["emg_envelope"].values, 3.0)


def test_envelope_uses_the_ecg_cleaned_trace_when_present():
    """The envelope is taken from `ecg_cleaned` when it exists."""
    result = envelope(
        session=M3Session(),
        filtered=_trace(np.ones(2048)),
        ecg_cleaned=_trace(np.full(2048, 2.0), name="EMGdi_ecg_gated"),
    )

    np.testing.assert_allclose(result["emg_envelope"].values, 2.0)
    assert result["emg_envelope"].metadata["parameters"]["source"] == "EMGdi_ecg_gated"


def test_envelope_needs_a_trace():
    """Without an ECG-cleaned or filtered trace the envelope step refuses."""
    with pytest.raises(ValueError, match="ECG-cleaned or the filtered"):
        envelope(session=M3Session())


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"window_seconds": 0.0}, "window_seconds"),
        ({"window_seconds": -1.0}, "window_seconds"),
        ({"method": "mean"}, "method must be one of"),
    ],
)
def test_envelope_refuses_bad_settings(kwargs, message):
    """Invalid envelope window or method raises ValueError."""
    with pytest.raises(ValueError, match=message):
        envelope(session=M3Session(), filtered=_trace(np.ones(100)), **kwargs)


def test_emg_preprocess_refuses_envelope_settings(loaded_session):
    """`emg.preprocess` rejects envelope settings and points to `emg.envelope`."""
    with pytest.raises(ValueError, match="emg.envelope"):
        preprocess(loaded_session, channel=1, envelope_window_seconds=0.5)


def test_steps_refuse_an_array_instead_of_a_signal():
    """The filter steps take a `Signal`, not a bare array."""
    with pytest.raises(TypeError, match="Signal"):
        bandpass_filter(np.ones(4096), session=M3Session())
    with pytest.raises(TypeError, match="Signal"):
        notch_filter(np.ones(4096), session=M3Session(), base_frequency=50.0)


def test_notch_max_frequency_above_nyquist_warns_and_records_nyquist():
    """A notch maximum above Nyquist warns and Nyquist is recorded."""
    with pytest.warns(UserWarning, match="above the Nyquist frequency"):
        after = notch_filter(
            _trace(np.ones(4096)),
            session=M3Session(),
            base_frequency=50.0,
            max_frequency=2000.0,
        )["filtered_emg"]

    assert after.metadata["parameters"]["max_frequency"] == FS / 2
    assert after.name == "EMGdi_notch_filtered"


def test_emg_preprocess_warns_for_a_notch_max_frequency_above_nyquist(
    loaded_session,
):
    """`emg.preprocess` clips a notch maximum above Nyquist, with a warning."""
    with pytest.warns(UserWarning, match="above the Nyquist frequency"):
        filtered = preprocess(
            loaded_session,
            channel=1,
            notch_base_frequency=50.0,
            notch_max_frequency=2000.0,
        )["filtered_emg"]

    assert filtered.name.endswith("_notch_filtered")


@pytest.mark.parametrize(
    "refilter",
    [
        lambda session, trace: notch_filter(
            trace, session=session, base_frequency=50.0
        ),
        lambda session, trace: bandpass_filter(trace, session=session),
    ],
    ids=["notch", "bandpass"],
)
def test_filtering_again_clears_the_envelope(refilter):
    """Re-filtering clears the session's envelope, which is now out of date."""
    session = M3Session()
    trace = _trace(np.random.default_rng(0).normal(size=4096))
    envelope(session=session, filtered=trace)
    assert session.processed["emg"]["envelope"] is not None

    refilter(session, trace)

    assert session.processed["emg"]["envelope"] is None


def test_bandpass_refuses_a_lower_cutoff_above_the_upper_one():
    """A high-pass cutoff above the low-pass cutoff raises ValueError."""
    with pytest.raises(ValueError, match="must be below"):
        bandpass_filter(
            _trace(np.ones(4096)),
            session=M3Session(),
            high_pass_hz=300.0,
            low_pass_hz=200.0,
        )


def test_bandpass_filters_the_raw_channel_with_defaults(loaded_session):
    """After `emg.select_channel`, band-pass filters the raw channel with defaults."""
    raw = select_channel(loaded_session, channel=1)["raw_emg"]
    assert raw.processing_state == "raw"

    after = bandpass_filter(raw, session=loaded_session)["filtered_emg"]

    parameters = after.metadata["parameters"]
    assert parameters["high_pass_hz"] == 20.0
    assert parameters["low_pass_hz"] == 500.0
    assert parameters["source"] == raw.name
    assert loaded_session.processed["emg"]["raw"] is raw


def test_workflow_runs_the_separate_steps_in_order():
    """A spec of the separate preprocessing steps runs end to end."""
    spec = {
        "name": "emg-separate-preprocessing",
        "inputs": {"emg_file": str(EMG_PATH)},
        "steps": [
            {"uses": "emg.load", "with": {"file_path": "@emg_file"}},
            {
                "uses": "emg.select_channel",
                "with": {"channel": 1},
                "out": {"raw_emg": "selected_emg"},
            },
            {"uses": "emg.bandpass_filter", "in": {"signal": "selected_emg"}},
            {"uses": "emg.envelope", "in": {"filtered": "filtered_emg"}},
            {"uses": "emg.moving_baseline"},
            {"uses": "emg.detect_breaths"},
        ],
    }

    result = run_workflow(spec)

    session = result.context.session
    assert session.processed["emg"]["envelope"] is not None
    assert len(result.value("emg_breath_events")) > 0
    recorded = [entry.action for entry in session.provenance]
    for step in ("emg.select_channel", "emg.bandpass_filter", "emg.envelope"):
        assert recorded.count(step) == 1
