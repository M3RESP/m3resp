"""EMG loading, the session's custom-callable hooks, breath detection,
channel choice and EMG plots."""

from __future__ import annotations

import os
import warnings
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from m3resp import BreathEvent, M3Session
from m3resp.core.exceptions import UnresolvedChannelError
from m3resp.data.signals import Signal
from m3resp.emg.processing import detect_breaths
from m3resp.io import load_emg
from m3resp.modalities.emg import load as load_emg_recording
from m3resp.visualization import (
    plot_session_overview,
    plot_synchronization_comparison,
)


def fake_emg_recording() -> dict[str, Any]:
    return {
        "array": [[0.0, 1.0, 0.0, -1.0]],
        "dataframe": {"kind": "fake-dataframe"},
        "metadata": {"fs": 1000.0, "labels": ["EMG"], "units": ["uV"]},
    }


def fake_loader(*args, **kwargs) -> dict[str, Any]:
    return fake_emg_recording()


def _signal(values, fs: float = 100.0, name: str = "EMGdi") -> Signal:
    np = pytest.importorskip("numpy")
    values = np.asarray(values, dtype=float)
    return Signal(
        values=values,
        time=np.arange(len(values)) / fs,
        sample_frequency=fs,
        modality="emg",
        name=name,
        channel=name,
    )


@pytest.mark.emg
def test_load_emg_sets_preferred_and_legacy_session_slots():
    """Loading EMG fills `session.emg` and `session.raw['emg']` with the same
    recording, one raw Signal per channel."""
    session = M3Session(emg_loader=fake_loader)

    returned = session.load_emg("subject.Poly5")

    assert returned is session.emg
    assert session.emg is session.raw["emg"]
    assert list(session.emg.signals) == ["EMG"]
    assert list(session.emg.signals["EMG"].values) == [0.0, 1.0, 0.0, -1.0]
    assert session.emg.dataframe == {"kind": "fake-dataframe"}
    assert session.emg.sample_frequency == 1000.0


@pytest.mark.emg
def test_top_level_and_modality_load_helpers_return_recordings():
    """`load_emg` and `load_emg_recording` both return an EMG recording."""
    top_level = load_emg("subject.Poly5", loader=fake_loader)
    modality_level = load_emg_recording("subject.Poly5", loader=fake_loader)

    assert list(top_level.signals["EMG"].values) == [0.0, 1.0, 0.0, -1.0]
    assert list(modality_level.signals) == ["EMG"]


@pytest.mark.emg
def test_custom_emg_detector_normalization_still_works():
    """A custom detector's (start, end, extremum) tuples become EMG `BreathEvent`s."""
    session = M3Session(emg_loader=fake_loader)
    session.load_emg("subject.Poly5")

    events = session.detect_emg_breaths(detector=lambda data: [(1.0, 2.0, 1.5)])

    assert len(events) == 1
    event = events[0]
    assert (event.modality, event.start_time, event.end_time, event.extremum_time) == (
        "emg",
        1.0,
        2.0,
        1.5,
    )
    assert event.source == "custom_detector"


@pytest.mark.emg
class TestDetectionBaseline:
    """A breath is a rise above the local quiet level, which drifts through a
    recording. The detection threshold is taken from the envelope above the
    baseline, so the baseline has to be computed first.
    """

    @staticmethod
    def _drifting_envelope() -> tuple[Signal, Signal]:
        np = pytest.importorskip("numpy")

        fs = 100.0
        time = np.arange(0, 60, 1 / fs)
        bursts = np.maximum(np.sin(2 * np.pi * 0.25 * time), 0.0)
        # Electrode drift: the quiet level climbs through the record, so later
        # bursts sit higher without being any larger.
        drift = np.linspace(0.0, 1.5, time.size)
        return _signal(bursts + drift, fs), _signal(drift, fs, name="baseline")

    def test_detection_without_a_baseline_warns(self):
        """Breath detection without a baseline warns that none was defined."""
        envelope, _ = self._drifting_envelope()

        with pytest.warns(UserWarning, match="baseline not defined"):
            detect_breaths(envelope, min_breath_width_seconds=0.5)

    def test_a_baseline_recovers_breaths_the_drift_would_hide(self):
        """A baseline that follows the drift finds more breaths than none."""
        envelope, drift = self._drifting_envelope()

        with pytest.warns(UserWarning, match="baseline not defined"):
            without = detect_breaths(envelope, min_breath_width_seconds=0.5)
        with_baseline = detect_breaths(
            envelope, min_breath_width_seconds=0.5, baseline=drift
        )

        assert len(with_baseline) > len(without)

    def test_passing_a_baseline_does_not_warn(self):
        """Breath detection with a baseline raises no UserWarning."""
        envelope, drift = self._drifting_envelope()

        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            detect_breaths(envelope, min_breath_width_seconds=0.5, baseline=drift)


@pytest.mark.emg
def test_default_detection_finds_fast_breathing():
    """At 22 breaths/min each burst is under a second wide. The default
    minimum breath width must still find every breath; the old 1.0 s default
    found none.
    """
    np = pytest.importorskip("numpy")

    fs = 100.0
    time = np.arange(0, 60, 1 / fs)
    breath_period_seconds = 60 / 22
    phase = (time % breath_period_seconds) / breath_period_seconds
    # Each burst takes the first 35 % of the breath: about 0.95 s.
    envelope = np.where(phase < 0.35, np.sin(np.pi * phase / 0.35), 0.0)

    events = detect_breaths(
        _signal(envelope, fs), baseline=_signal(np.zeros_like(envelope), fs)
    )

    assert len(events) == 22


@pytest.mark.emg
class TestDetectedBreathBoundaries:
    """ReSurfEMG detects breath peaks only; onset and offset are a separate
    measurement (baseline crossing or slope extrapolation), never a window
    around the peak. Detection must not invent them.
    """

    @staticmethod
    def _detect() -> list[BreathEvent]:
        np = pytest.importorskip("numpy")

        fs = 100.0
        time = np.arange(0, 20, 1 / fs)
        envelope = np.maximum(np.sin(2 * np.pi * 0.25 * time), 0.0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return detect_breaths(_signal(envelope, fs), min_breath_width_seconds=0.5)

    def test_detection_reports_the_peak_and_no_breath_extent(self):
        """Detected breaths are zero-length events placed at the peak."""
        events = self._detect()

        assert len(events) > 0
        for event in events:
            assert event.extremum_time is not None
            assert event.start_time == event.extremum_time
            assert event.end_time == event.extremum_time
            assert event.duration == 0.0

    def test_unmeasured_boundaries_are_marked_as_such(self):
        """Detected breaths flag `boundaries_measured=False` in their metadata."""
        for event in self._detect():
            assert event.metadata["boundaries_measured"] is False


@pytest.mark.emg
def test_custom_emg_preprocess_callable_still_works():
    """`preprocess=` replaces default preprocessing and receives the extra kwargs."""
    session = M3Session(emg_loader=fake_loader)
    session.load_emg("subject.Poly5")

    processed = session.preprocess_emg(
        preprocess=lambda recording, *, gain: {"recording": recording, "gain": gain},
        gain=2.0,
    )

    assert processed == {"recording": session.emg, "gain": 2.0}
    assert session.processed["emg"] is processed


def _session_from_arrays(arrays, labels, fs: float = 1000.0) -> M3Session:
    np = pytest.importorskip("numpy")
    return M3Session(
        emg_loader=lambda *args, **kwargs: {
            "array": np.asarray(arrays),
            "dataframe": {"kind": "fake-dataframe"},
            "metadata": {"fs": fs, "labels": labels, "units": ["uV"] * len(labels)},
        }
    )


@pytest.mark.emg
def test_default_preprocess_updates_emg_recording_with_fake_signal():
    """Default preprocessing keeps the signal length and stores each trace."""
    np = pytest.importorskip("numpy")

    fs = 1000.0
    time = np.arange(5000, dtype=float) / fs
    fake_signal = np.sin(2 * np.pi * 100 * time)
    session = _session_from_arrays([fake_signal], ["EMG"], fs)

    session.load_emg("subject.Poly5")
    processed = session.preprocess_emg()

    for key in ("raw", "filtered", "ecg_cleaned", "envelope"):
        assert len(processed[key].values) == len(fake_signal)
    assert session.processed["emg"] is processed
    names = {signal.name for signal in session.signals.for_modality("emg")}
    assert {"EMG_bandpass_filtered", "EMG_ecg_gated", "EMG_envelope"} <= names


def _session_with_ecg_channel() -> M3Session:
    """A session whose recording has an EMG channel and an ECG channel with
    an R peak every 0.8 s."""
    np = pytest.importorskip("numpy")

    n_samples = 10_000
    rng = np.random.default_rng(0)
    emg = rng.normal(0.0, 1.0, n_samples)
    ecg = rng.normal(0.0, 0.05, n_samples)
    ecg[400::800] += 20.0
    return _session_from_arrays([emg, ecg], ["EMG", "ECG"])


@pytest.mark.emg
def test_preprocess_emg_stores_ecg_peaks_as_events():
    """The ECG peaks found during preprocessing are stored as events."""
    session = _session_with_ecg_channel()
    session.load_emg("subject.Poly5")
    processed = session.preprocess_emg(channel=0)

    peaks = session.events["ecg_peaks"]
    assert len(peaks) == len(processed["ecg_peaks"]) > 0
    assert [p.sample_index for p in peaks] == [
        p.sample_index for p in processed["ecg_peaks"]
    ]
    assert all(peak.name == "ecg_peak" and peak.modality == "emg" for peak in peaks)
    assert peaks[0].time == pytest.approx(peaks[0].sample_index / 1000.0)


@pytest.mark.emg
def test_preprocess_emg_variant_stores_ecg_peaks_under_variant_name():
    """A named variant keeps its ECG peaks apart; without ECG removal there
    are none."""
    session = _session_with_ecg_channel()
    session.load_emg("subject.Poly5")
    session.preprocess_emg(channel=0, variant="gated")
    session.preprocess_emg(channel=0, remove_ecg=False)

    assert session.events["ecg_peaks:gated"]
    assert "ecg_peaks" not in session.events


@pytest.mark.emg
class TestEMGChannelChoice:
    """When no channel is given, the EMG channel is picked from the channel
    names. A channel named ECG is never analysed as breathing EMG, and when
    the names do not tell which channel is the breathing muscle, the user is
    asked instead of channel 0 being used silently.
    """

    @staticmethod
    def _session(labels) -> M3Session:
        np = pytest.importorskip("numpy")

        fs = 1000.0
        time = np.arange(5000, dtype=float) / fs
        arrays = [np.sin(2 * np.pi * 100 * time) * (i + 1) for i in range(2)]
        session = _session_from_arrays(arrays, labels, fs)
        session.load_emg("subject.Poly5")
        return session

    def test_the_ecg_channel_is_skipped(self):
        """With an ECG and an EMG channel, the EMG channel is preprocessed."""
        session = self._session(["ECG", "EMGdi"])

        processed = session.preprocess_emg()

        assert processed["raw"] is session.emg.signals["EMGdi"]

    def test_unclear_channel_names_ask_for_a_channel(self):
        """Ambiguous channel names raise `UnresolvedChannelError` listing them."""
        session = self._session(["emg_0", "emg_1"])

        with pytest.raises(
            UnresolvedChannelError, match=r"0 \('emg_0'\), 1 \('emg_1'\)"
        ):
            session.preprocess_emg()

    def test_a_given_channel_is_always_used(self):
        """An explicit `channel=` is used even when names are ambiguous."""
        session = self._session(["emg_0", "emg_1"])

        processed = session.preprocess_emg(channel=0)

        assert processed["raw"] is session.emg.signals["emg_0"]


@pytest.mark.emg
def test_emg_overview_y_axis_labels_include_amplitude_and_units():
    """Overview plot y-labels show 'EMG amplitude' with the channel unit."""
    plt = pytest.importorskip("matplotlib.pyplot")
    session = M3Session()
    session.processed["emg"] = {
        "channel": 0,
        "fs": 1000.0,
        "metadata": {"labels": ["EMG"], "units": ["uV"]},
        "raw_channel": [0.0, 1.0, 0.0],
        "filtered": [0.0, 0.5, 0.0],
        "envelope": [0.0, 0.25, 0.0],
    }

    fig = plot_session_overview(session, max_seconds=None)

    try:
        assert [ax.get_ylabel() for ax in fig.axes] == [
            "EMG amplitude (uV)",
            "EMG amplitude (uV)",
            "EMG amplitude (uV)",
        ]
    finally:
        plt.close(fig)


@pytest.mark.emg
def test_emg_overview_only_marks_breaths_within_the_shown_time():
    """With max_seconds, breaths after the shown signal are not drawn."""
    plt = pytest.importorskip("matplotlib.pyplot")
    session = M3Session()
    session.processed["emg"] = {
        "channel": 0,
        "fs": 1000.0,
        "metadata": {"labels": ["EMG"], "units": ["uV"]},
        "raw_channel": [0.0, 1.0, 0.0, -1.0, 0.0],
        "envelope": [0.0, 0.25, 0.5, 0.25, 0.0],
    }
    session.add_events(
        "emg_breaths",
        [
            BreathEvent("emg", 0.001, 0.003, extremum_time=0.002),
            BreathEvent("emg", 10.0, 10.5, extremum_time=10.2),
        ],
    )

    fig = plot_session_overview(session, max_seconds=0.004)

    try:
        for ax in fig.axes:
            breath_lines = [line.get_xdata()[0] for line in ax.get_lines()[1:]]
            assert breath_lines == [0.002]
            assert ax.get_xlim()[1] < 1.0
    finally:
        plt.close(fig)


@pytest.mark.emg
def test_emg_overview_uses_the_preprocessed_channel_label_and_unit():
    """The overview plot uses the label and unit of the preprocessed channel."""
    plt = pytest.importorskip("matplotlib.pyplot")
    session = M3Session()
    session.processed["emg"] = {
        "channel": 1,
        "fs": 1000.0,
        "metadata": {
            "labels": ["unused", "diaphragm"],
            "units": ["mV", "uV"],
        },
        "envelope": [0.0, 0.25, 0.0],
    }

    fig = plot_session_overview(session, max_seconds=None)

    try:
        assert fig.axes[0].get_title() == "EMG envelope (diaphragm)"
        assert fig.axes[0].get_ylabel() == "EMG amplitude (uV)"
    finally:
        plt.close(fig)


@pytest.mark.emg
def test_emg_overview_plots_the_signals_of_preprocess_emg():
    """The overview plots the `Signal`s that `preprocess_emg` stores."""
    plt = pytest.importorskip("matplotlib.pyplot")
    fs = 1000.0
    values = np.sin(np.linspace(0, 20 * np.pi, 5000))
    session = M3Session()
    session.processed["emg"] = {
        key: Signal(
            values=values,
            time=np.arange(values.size) / fs,
            sample_frequency=fs,
            unit="uV",
            name=f"emg_1_{key}",
            metadata={"index": 1, "label": "diaphragm"},
        )
        for key in ("raw", "filtered", "ecg_cleaned", "envelope")
    }
    session.processed["emg"]["ecg_peaks"] = []

    fig = plot_session_overview(session, max_seconds=None)

    try:
        assert [ax.get_title() for ax in fig.axes] == [
            "EMG raw (diaphragm)",
            "EMG filtered (diaphragm)",
            "EMG ECG-removed (diaphragm)",
            "EMG envelope (diaphragm)",
        ]
        unit = session.processed["emg"]["raw"].unit  # "uV" is stored as "\u00b5V"
        assert fig.axes[0].get_ylabel() == f"EMG amplitude ({unit})"
    finally:
        plt.close(fig)

    with pytest.raises(ValueError, match="available processed data is for channel 1"):
        plot_session_overview(session, emg_channel=0)


@pytest.mark.emg
def test_emg_overview_rejects_a_channel_that_was_not_preprocessed():
    """Asking the overview for a channel that was not preprocessed raises ValueError."""
    pytest.importorskip("matplotlib.pyplot")
    session = M3Session()
    session.processed["emg"] = {
        "channel": 0,
        "fs": 1000.0,
        "metadata": {"labels": ["diaphragm", "intercostal"], "units": ["uV"]},
        "envelope": [0.0, 0.25, 0.0],
    }

    with pytest.raises(ValueError, match="available processed data is for channel 0"):
        plot_session_overview(session, emg_channel=1)


@pytest.mark.emg
@pytest.mark.eit
@pytest.mark.ventilator
@pytest.mark.multimodal
def test_synchronization_comparison_shifts_signal_time_by_alignment_offset():
    """The 'after' panel shifts the EMG time axis by the alignment offset."""
    plt = pytest.importorskip("matplotlib.pyplot")
    session = M3Session()
    session.processed["emg"] = {
        "channel": 0,
        "fs": 1000.0,
        "metadata": {"labels": ["EMG"], "units": ["uV"]},
        "envelope": [0.0, 0.0, 1.0, 2.0, 3.0],
    }
    session.add_events(
        "emg_breaths",
        [BreathEvent("emg", 0.002, 0.004, extremum_time=0.003)],
    )
    session.synchronize_multimodal_breaths(offset_seconds={"emg": -0.002})

    fig = plot_synchronization_comparison(session, max_seconds=None)

    try:
        before_ax, after_ax = fig.axes[:2]
        assert list(before_ax.lines[0].get_xdata()) == [
            0.0,
            0.001,
            0.002,
            0.003,
            0.004,
        ]
        assert list(after_ax.lines[0].get_xdata()) == [0.0, 0.001, 0.002]
        assert list(after_ax.lines[0].get_ydata()) == [1.0, 2.0, 3.0]
        assert before_ax.get_title() == "EMG envelope (EMG) before synchronization"
        assert after_ax.get_title() == "EMG envelope (EMG) after synchronization"
    finally:
        plt.close(fig)


@pytest.mark.eit
def test_synchronization_comparison_uses_raw_eit_signal_when_filtered_exists():
    """The sync comparison plots raw EIT impedance even when a filtered one exists."""
    plt = pytest.importorskip("matplotlib.pyplot")
    session = M3Session()
    session.raw["eit"] = SimpleNamespace(
        raw_global_impedance=SimpleNamespace(
            time=[0.0, 1.0], values=[10.0, 11.0], name="raw impedance"
        ),
        signals={},
    )
    session.processed["eit"] = {
        "filtered_global_impedance": SimpleNamespace(
            time=[0.0, 1.0],
            values=[100.0, 101.0],
            label="filtered impedance",
        )
    }
    session.add_events(
        "eit_breaths",
        [BreathEvent("eit", 0.0, 1.0, extremum_time=0.5)],
    )
    session.align_modalities(offset_seconds={"eit": 0.0})

    fig = plot_synchronization_comparison(session, max_seconds=None)

    try:
        before_ax, after_ax = fig.axes[:2]
        assert before_ax.get_title() == (
            "EIT raw global impedance before synchronization"
        )
        assert after_ax.get_title() == "EIT raw global impedance after synchronization"
        assert list(before_ax.lines[0].get_ydata()) == [10.0, 11.0]
        assert list(after_ax.lines[0].get_ydata()) == [10.0, 11.0]
    finally:
        plt.close(fig)


@pytest.mark.emg
@pytest.mark.eit
@pytest.mark.ventilator
@pytest.mark.multimodal
def test_synchronization_comparison_uses_raw_sync_snapshots_when_available():
    """The sync comparison plots the stored raw-synchronization snapshots."""
    plt = pytest.importorskip("matplotlib.pyplot")
    session = M3Session()
    session.processed["raw_synchronization"] = {
        "emg": {
            "before": {
                "title": "EMG raw (EMG)",
                "time": [0.0, 0.001, 0.002, 0.003],
                "values": [0.0, 0.0, 1.0, 2.0],
                "ylabel": "EMG amplitude (uV)",
            },
            "after": {
                "title": "EMG raw (EMG)",
                "time": [-0.002, -0.001, 0.0, 0.001],
                "values": [0.0, 0.0, 1.0, 2.0],
                "ylabel": "EMG amplitude (uV)",
            },
        },
        "vent_pressure": {
            "before": {
                "title": "Ventilator pressure",
                "time": [0.0, 0.01, 0.02],
                "values": [8.0, 9.0, 10.0],
                "ylabel": "Pressure",
            },
            "after": {
                "title": "Ventilator pressure",
                "time": [0.0, 0.01, 0.02],
                "values": [8.0, 9.0, 10.0],
                "ylabel": "Pressure",
            },
        },
        "vent_flow": {
            "before": {
                "title": "Ventilator flow",
                "time": [0.0, 0.01, 0.02],
                "values": [0.0, 0.5, 0.0],
                "ylabel": "Flow",
            },
            "after": {
                "title": "Ventilator flow",
                "time": [0.0, 0.01, 0.02],
                "values": [0.0, 0.5, 0.0],
                "ylabel": "Flow",
            },
        },
        "vent_volume": {
            "before": {
                "title": "Ventilator volume",
                "time": [0.0, 0.01, 0.02],
                "values": [100.0, 125.0, 150.0],
                "ylabel": "Volume",
            },
            "after": {
                "title": "Ventilator volume",
                "time": [0.0, 0.01, 0.02],
                "values": [100.0, 125.0, 150.0],
                "ylabel": "Volume",
            },
        },
    }
    # EMG started 0.002 s before the other recordings: its trace and its
    # breaths move earlier, and nothing is cut off.
    session.start_times = {"eit": 0.0, "emg": -0.002, "ventilator": 0.0}
    session.add_events(
        "emg_breaths",
        [BreathEvent("emg", 0.002, 0.004, extremum_time=0.003)],
    )

    fig = plot_synchronization_comparison(session, max_seconds=None)

    try:
        (
            emg_before_ax,
            emg_after_ax,
            pressure_before_ax,
            pressure_after_ax,
            flow_before_ax,
            flow_after_ax,
            volume_before_ax,
            volume_after_ax,
        ) = fig.axes
        assert list(emg_before_ax.lines[0].get_ydata()) == [0.0, 0.0, 1.0, 2.0]
        assert list(emg_after_ax.lines[0].get_ydata()) == [0.0, 0.0, 1.0, 2.0]
        assert list(emg_after_ax.lines[1].get_xdata()) == [0.001, 0.001]
        assert emg_before_ax.get_title() == "EMG raw (EMG) before synchronization"
        assert emg_after_ax.get_title() == "EMG raw (EMG) after synchronization"
        assert list(pressure_before_ax.lines[0].get_ydata()) == [8.0, 9.0, 10.0]
        assert list(pressure_after_ax.lines[0].get_ydata()) == [8.0, 9.0, 10.0]
        assert pressure_before_ax.get_title() == (
            "Ventilator pressure before synchronization"
        )
        assert pressure_after_ax.get_title() == (
            "Ventilator pressure after synchronization"
        )
        assert list(flow_before_ax.lines[0].get_ydata()) == [0.0, 0.5, 0.0]
        assert list(flow_after_ax.lines[0].get_ydata()) == [0.0, 0.5, 0.0]
        assert flow_before_ax.get_title() == "Ventilator flow before synchronization"
        assert flow_after_ax.get_title() == "Ventilator flow after synchronization"
        assert list(volume_before_ax.lines[0].get_ydata()) == [100.0, 125.0, 150.0]
        assert list(volume_after_ax.lines[0].get_ydata()) == [100.0, 125.0, 150.0]
        assert volume_before_ax.get_title() == (
            "Ventilator volume before synchronization"
        )
        assert volume_after_ax.get_title() == (
            "Ventilator volume after synchronization"
        )
    finally:
        plt.close(fig)


@pytest.mark.emg
@pytest.mark.ventilator
def test_emg_real_data_workflow_uses_committed_poly5_sample():
    """Load, preprocess, detect and postprocess the committed synthetic Poly5 sample."""

    repo_root = Path(__file__).resolve().parents[1]
    emg_path = os.path.join(
        repo_root,
        "tests",
        "data",
        "emg_data_synth_quiet_breathing.Poly5",
    )
    vent_path = os.path.join(
        repo_root,
        "tests",
        "data",
        "vent_data_synth_quiet_breathing.Poly5",
    )
    assert os.path.isfile(emg_path), f"missing fixture: {emg_path}"
    assert os.path.isfile(vent_path), f"missing fixture: {vent_path}"
    session = M3Session()

    session.load_emg(emg_path, verbose=False)

    assert session.emg is not None
    assert session.emg.signals
    assert session.emg.dataframe is not None
    assert session.emg.sample_frequency > 0

    processed = session.preprocess_emg()

    n = len(processed["raw"].values)
    assert n > 0
    assert len(processed["filtered"].values) == len(processed["envelope"].values) == n
    # Channel 0 is named 'ECG' and channel 1 'EMGdi': the EMG channel is picked.
    assert processed["raw"].channel == "EMGdi"
    assert processed["envelope"].name == "EMGdi_envelope"

    session.detect_emg_breaths(baseline=session.emg_moving_baseline())
    events = session.events["emg_breaths"]
    assert events
    assert all(isinstance(event, BreathEvent) for event in events)

    session.load_ventilator(vent_path, verbose=False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = session.postprocess_emg()

    assert {"moving_baseline", "slopesum_baseline"} <= set(result.baselines)
    assert result.ventilator_breaths
    computed = session.parameters["emg_postprocessing"]["computed"]
    assert "find_occluded_breaths" in computed["event_detection"] or (
        "event_detection.find_occluded_breaths" in result.skipped
    )


@pytest.mark.emg
def test_emg_preset_runs_end_to_end_and_reports_respiratory_rate():
    """`session.run_pipeline("emg")` on a made-up recording breathing at
    12 breaths/min. This once crashed while saving the respiratory rate.
    """

    np = pytest.importorskip("numpy")

    fs = 2048.0
    duration_seconds = 60.0
    breath_period_seconds = 5.0  # 12 breaths/min
    burst_seconds = 1.5
    rng = np.random.default_rng(0)
    time = np.arange(int(fs * duration_seconds)) / fs
    breathing_in = (time % breath_period_seconds) < burst_seconds
    emg_uv = rng.normal(0.0, 2.0, time.size) + breathing_in * rng.normal(
        0.0, 50.0, time.size
    )
    session = _session_from_arrays([emg_uv], ["EMG"], fs)
    session.load_emg("synthetic.Poly5")

    session.run_preset("emg")

    # One rate in Hz, as the EIT respiratory rate.
    rates = [
        parameter
        for parameter in session.parameter_results
        if parameter.name == "respiratory_rate" and parameter.modality == "emg"
    ]
    assert len(rates) == 1
    assert rates[0].unit == "Hz"
    assert rates[0].value * 60 == pytest.approx(12.0, abs=1.0)
    assert not session.interval_data.for_name("respiratory_rate")
    flags = {
        flag.name: flag.passed for flag in session.quality if flag.modality == "emg"
    }
    assert flags["respiratory_rate_detected"] is True
    assert flags["breath_intervals_detected"] is True
