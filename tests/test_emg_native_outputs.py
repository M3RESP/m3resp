"""Stage 2 ReSurfEMG gap migration, Phase 2 (plan/stage2/
2_resurfemg_gap_migration_implementation_plan.md): native output contracts
for `emg.load`, `emg.moving_baseline`, and `emg.slopesum_baseline`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from m3resp.core.session import M3Session
from m3resp.data import Signal
from m3resp.data.units import normalize_unit
from m3resp.workflows import run_workflow
from m3resp.workflows.steps.emg import moving_baseline, slopesum_baseline

pytestmark = pytest.mark.emg

np = pytest.importorskip("numpy")

REPO_ROOT = Path(__file__).resolve().parents[1]
EMG_PATH = REPO_ROOT / "tests" / "data" / "emg_data_synth_quiet_breathing.Poly5"


class TestEmgLoad:
    """`emg.load`: native per-channel signals and loader options."""

    def test_writes_channel_major_native_signals_with_labels_units_and_fs(self):
        """Loading writes one `Signal` per channel with its label, unit and rate."""
        result = run_workflow(
            {
                "name": "emg-load",
                "inputs": {"emg_file": str(EMG_PATH)},
                "steps": [{"uses": "emg.load", "with": {"file_path": "@emg_file"}}],
            }
        )

        recording = result.value("emg_recording")
        signals = result.value("raw_emg_signals")

        assert recording is not None
        channels = list(recording.signals.values())
        assert isinstance(signals, list) and len(signals) == len(channels)
        for signal, channel in zip(signals, channels, strict=True):
            assert isinstance(signal, Signal)
            assert signal.modality == "emg"
            assert signal.processing_state == "raw"
            assert signal.sample_frequency == recording.sample_frequency
            assert signal.unit == channel.unit
            assert signal.channel == channel.channel
            np.testing.assert_array_equal(signal.values, channel.values)
            assert len(signal.time) == len(signal.values)

        # Every native signal is added to the session's typed collection once.
        assert len(result.session.signals) == len(signals)

    def test_loader_options_must_be_a_mapping(self):
        """Non-mapping `loader_options` fail spec validation before running."""
        # Caught by Phase 3.3 static parameter-type validation before
        # execution ever reaches emg.load's own runtime TypeError check.
        from m3resp.core.exceptions import WorkflowSpecError

        with pytest.raises(WorkflowSpecError, match="loader_options"):
            run_workflow(
                {
                    "name": "emg-load-bad-options",
                    "inputs": {"emg_file": str(EMG_PATH)},
                    "steps": [
                        {
                            "uses": "emg.load",
                            "with": {
                                "file_path": "@emg_file",
                                "loader_options": "nope",
                            },
                        }
                    ],
                }
            )

    def test_injected_loader_still_produces_native_signals(self):
        """A session's custom loader still yields native per-channel signals."""
        # from m3resp.emg import ReSurfEMG

        fake_array = np.asarray([[0.0, 1.0, 0.0, -1.0], [2.0, 2.0, 2.0, 2.0]])

        def fake_loader(path: str, **kwargs: Any) -> dict[str, Any]:
            return {
                "array": fake_array,
                "dataframe": None,
                "metadata": {
                    "fs": 1000.0,
                    "labels": ["a", "b"],
                    "units": ["uV", "uV"],
                },
            }

        session = M3Session(emg_loader=fake_loader)
        result = run_workflow(
            {
                "name": "emg-load-injected",
                "inputs": {"emg_file": "unused.Poly5"},
                "steps": [{"uses": "emg.load", "with": {"file_path": "@emg_file"}}],
            },
            session=session,
        )

        signals = result.value("raw_emg_signals")
        assert [s.channel for s in signals] == ["a", "b"]
        np.testing.assert_array_equal(signals[0].values, fake_array[0])


def _fake_envelope(*, fs: float = 1000.0, n_samples: int = 5000) -> Signal:
    rng = np.random.default_rng(0)
    values = np.abs(rng.normal(size=n_samples))
    return Signal(
        name="EMGdi_envelope",
        values=values,
        time=np.arange(n_samples) / fs,
        sample_frequency=fs,
        unit="uV",
        modality="emg",
        channel="EMGdi",
        processing_state="processed",
    )


class TestMovingBaselineNativeOutput:
    """`emg.moving_baseline`: baseline signal output and parameter checks."""

    def test_writes_a_derived_signal_matching_the_envelope_time_axis(self):
        """The baseline is a `Signal` on the envelope's time axis."""
        session = M3Session()
        envelope = _fake_envelope()

        result = moving_baseline(
            envelope,
            session=session,
            window_seconds=1.0,
            step_seconds=0.1,
            percentile=33.0,
        )

        signal = result["baseline"]
        assert isinstance(signal, Signal)
        assert signal.name == "EMGdi_envelope_moving_baseline"
        np.testing.assert_array_equal(signal.time, envelope.time)
        assert signal.sample_frequency == envelope.sample_frequency
        assert signal.channel == "EMGdi"
        assert signal.unit == normalize_unit("uV")
        assert signal.processing_state == "derived"
        assert signal.derived_from == "processed"
        assert signal.method == "m3resp.emg.processing.baseline.moving_baseline"
        parameters = signal.metadata["parameters"]
        assert parameters["window_samples"] == 1000
        assert parameters["step_samples"] == 100
        assert any(signal is item for item in session.signals)

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"window_seconds": 0},
            {"window_seconds": -1.0},
            {"step_seconds": 0},
            {"percentile": -1.0},
            {"percentile": 101.0},
        ],
    )
    def test_rejects_invalid_parameters(self, kwargs):
        """Invalid window, step or percentile values raise ValueError."""
        session = M3Session()
        with pytest.raises(ValueError):
            moving_baseline(_fake_envelope(), session=session, **kwargs)


class TestSlopesumBaselineNativeOutput:
    """`emg.slopesum_baseline`: baseline signals, default windows and checks."""

    def test_writes_baseline_and_running_mean_std_signals(self):
        """Baseline, running mean and running std are stored as `Signal`s."""
        session = M3Session()
        envelope = _fake_envelope()

        result = slopesum_baseline(
            envelope,
            session=session,
            window_seconds=1.0,
            step_seconds=0.1,
            percentile=33.0,
            augmented_percentile=25.0,
        )

        captures = result["baseline_captures"]
        signals = [
            result["baseline"],
            captures["running_mean"],
            captures["running_std"],
        ]
        for signal in signals:
            assert isinstance(signal, Signal)
            assert len(signal.time) == len(envelope.values)
            assert signal.processing_state == "derived"
            assert signal.method == "m3resp.emg.processing.baseline.slopesum_baseline"
            assert any(signal is item for item in session.signals)
        assert captures["running_mean"].name == (
            "EMGdi_envelope_slopesum_baseline_running_mean"
        )
        assert isinstance(captures["moving_baseline"], Signal)

    def test_default_moving_average_and_percentile_window_seconds_match_prior_defaults(
        self,
    ):
        """Default 0.5 s / 1.0 s windows match the old fs//2 and fs sample counts."""
        # Regression: before Phase 2, these were hardcoded as
        # `max(1, int(fs // 2))` / `max(1, int(fs))` samples. The
        # seconds-based defaults (0.5s / 1.0s) must reproduce the same
        # effective sample counts for an integer-valued fs.
        session = M3Session()

        result = slopesum_baseline(_fake_envelope(fs=2048.0), session=session)

        captures = result["baseline_captures"]
        assert captures["moving_average_samples"] == 2048 // 2
        assert captures["percentile_window_samples"] == 2048

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"moving_average_seconds": 0},
            {"percentile_window_seconds": -1.0},
            {"augmented_percentile": 200.0},
        ],
    )
    def test_rejects_invalid_parameters(self, kwargs):
        """Invalid slope-sum baseline parameters raise ValueError."""
        session = M3Session()
        with pytest.raises(ValueError):
            slopesum_baseline(_fake_envelope(), session=session, **kwargs)
