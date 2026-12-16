"""ECG peak detection, gating and wavelet denoising workflow steps.

The steps pass `Signal`s and `Event`s: `emg.ecg_detect_peaks` gives the
`ecg_peaks`, `emg.ecg_gating` and `emg.ecg_wavelet_denoising` give the
`ecg_cleaned_emg` trace and keep the filtered one, and `emg.envelope` uses
the cleaned trace when there is one.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from m3resp.core.exceptions import UnresolvedChannelError
from m3resp.core.session import M3Session
from m3resp.data import Signal
from m3resp.data.events import Event
from m3resp.emg.processing import emg_envelope
from m3resp.processing.windows import rolling_envelope
from m3resp.workflows import run_workflow
from m3resp.workflows.steps.emg import (
    ecg_detect_peaks,
    ecg_gating,
    ecg_wavelet_denoising,
    envelope,
)

pytestmark = pytest.mark.emg

np = pytest.importorskip("numpy")

REPO_ROOT = Path(__file__).resolve().parents[1]
EMG_PATH = REPO_ROOT / "tests" / "data" / "emg_data_synth_quiet_breathing.Poly5"
FS = 2048

# The synthetic recording has the ECG on channel 0 and the EMG on channel 1.
LOAD_AND_PREPROCESS = [
    {"uses": "emg.load", "with": {"file_path": "@emg_file"}},
    {"uses": "emg.preprocess", "with": {"channel": 1}},
]


def _build_gate_mask(n_samples, peaks, *, gate_width_samples):
    left = (gate_width_samples - 1) // 2
    right = gate_width_samples // 2
    starts = np.clip(np.asarray(peaks) - left, 0, n_samples)
    ends = np.clip(np.asarray(peaks) + right + 1, 0, n_samples)  # exclusive
    delta = np.zeros(n_samples + 1, dtype=np.int64)
    np.add.at(delta, starts, 1)
    np.add.at(delta, ends, -1)
    return np.cumsum(delta)[:n_samples] > 0


def _filtered(n_samples: int = 40965) -> Signal:
    """A filtered EMG trace with a heartbeat every 0.8 s."""
    rng = np.random.default_rng(0)
    values = rng.normal(size=n_samples)
    values[400::1638] += 25.0
    return Signal(
        values=values,
        time=np.arange(n_samples) / FS,
        sample_frequency=FS,
        modality="emg",
        name="EMGdi_bandpass_filtered",
        channel="EMGdi",
        unit="uV",
        processing_state="intermediate",
    )


def _peaks(session: M3Session, filtered: Signal) -> list[Event]:
    return ecg_detect_peaks(session=session, signal=filtered)["ecg_peaks"]


class TestEcgDetectPeaks:
    """`emg.ecg_detect_peaks`: peak events, channel choice and input checks."""

    def test_writes_events_from_real_data(self):
        """On real data the step gives one `Event` per peak and stores them."""
        result = run_workflow(
            {
                "name": "ecg-detect",
                "inputs": {"emg_file": str(EMG_PATH)},
                "steps": [*LOAD_AND_PREPROCESS, {"uses": "emg.ecg_detect_peaks"}],
            }
        )

        events = result.value("ecg_peaks")
        assert len(events) > 0
        assert all(isinstance(event, Event) for event in events)
        assert all(
            event.name == "ecg_peak" and event.modality == "emg" for event in events
        )
        assert events[0].time == pytest.approx(events[0].sample_index / FS)
        assert result.session.events["ecg_peaks"] == events
        assert result.session.processed["emg"]["ecg_peaks"] == events

    def test_ecg_channel_reads_the_raw_recording(self):
        """`ecg_channel` detects the peaks on that raw recording channel."""
        result = run_workflow(
            {
                "name": "ecg-detect-channel",
                "inputs": {"emg_file": str(EMG_PATH)},
                "steps": [
                    *LOAD_AND_PREPROCESS,
                    {"uses": "emg.ecg_detect_peaks", "with": {"ecg_channel": 0}},
                ],
            }
        )
        assert len(result.value("ecg_peaks")) == 449

    def test_needs_a_trace(self):
        """Without a signal or an ECG channel the step asks for one."""
        with pytest.raises(ValueError, match="needs a trace"):
            ecg_detect_peaks(session=M3Session())

    def test_rejects_out_of_range_ecg_channel(self):
        """An `ecg_channel` beyond the recording raises UnresolvedChannelError."""
        session = M3Session()
        session.load_emg(str(EMG_PATH), verbose=False)
        with pytest.raises(UnresolvedChannelError):
            ecg_detect_peaks(session=session, ecg_channel=99)


class TestSeparateFilteredAndCleanedSignals:
    """Band-pass filtering and ECG removal are separate processing steps, so
    their results are kept apart - as ReSurfEMG keeps 'filt' and 'clean'.
    """

    def test_gating_keeps_the_band_passed_signal_alongside_the_gated_one(self):
        """Gating gives a new `ecg_cleaned` trace and leaves the filtered one."""
        session = M3Session()
        filtered = _filtered()
        before = filtered.values.copy()

        cleaned = ecg_gating(filtered, _peaks(session, filtered), session=session)[
            "ecg_cleaned_emg"
        ]

        np.testing.assert_array_equal(filtered.values, before)
        assert not np.array_equal(cleaned.values, before)
        assert cleaned.name == "EMGdi_ecg_gated"
        assert session.processed["emg"]["ecg_cleaned"] is cleaned

    def test_a_second_removal_step_works_on_the_already_cleaned_signal(self):
        """A second gating pass on the first one's output gates that output."""
        session = M3Session()
        filtered = _filtered()
        peaks = _peaks(session, filtered)
        first = ecg_gating(filtered, peaks, session=session)["ecg_cleaned_emg"]
        shifted = [
            Event(
                name="ecg_peak",
                modality="emg",
                time=(p.sample_index + 50) / FS,
                sample_index=p.sample_index + 50,
            )
            for p in peaks
        ]

        second = ecg_gating(first, shifted, session=session)["ecg_cleaned_emg"]

        assert not np.array_equal(second.values, first.values)


class TestEnvelopeAfterEcgRemoval:
    """The envelope is computed after ECG removal by `emg.envelope`, so
    preprocessing can skip it, and ECG removal clears an older envelope."""

    def test_envelope_step_uses_the_gated_signal(self):
        """`emg.envelope` after gating uses the gated trace and the method asked."""
        session = M3Session()
        filtered = _filtered()
        gated = ecg_gating(filtered, _peaks(session, filtered), session=session)[
            "ecg_cleaned_emg"
        ]

        result = envelope(
            session=session,
            ecg_cleaned=gated,
            filtered=filtered,
            window_seconds=0.5,
            method="arv",
        )

        np.testing.assert_allclose(
            result["emg_envelope"].values,
            rolling_envelope(gated.values, window_length=int(0.5 * FS), method="arv"),
        )
        assert result["emg_envelope"].name == "EMGdi_envelope"

    def test_envelope_step_uses_the_filtered_signal_without_ecg_removal(self):
        """Without a cleaned trace, `emg.envelope` uses the filtered one."""
        filtered = _filtered()

        result = envelope(session=M3Session(), filtered=filtered)

        np.testing.assert_array_equal(
            result["emg_envelope"].values, emg_envelope(filtered).values
        )

    @pytest.mark.parametrize("remove_ecg", [ecg_gating, ecg_wavelet_denoising])
    def test_ecg_removal_clears_the_envelope(self, remove_ecg):
        """ECG removal clears the envelope of the uncleaned trace."""
        if remove_ecg is ecg_wavelet_denoising:
            pytest.importorskip("pywt")
        session = M3Session()
        filtered = _filtered()
        envelope(session=session, filtered=filtered)
        assert session.processed["emg"]["envelope"] is not None

        remove_ecg(filtered, _peaks(session, filtered), session=session)

        assert session.processed["emg"]["envelope"] is None
        assert session.processed["emg"]["ecg_cleaned"] is not None


class TestEcgGating:
    """`emg.ecg_gating`: gated signal, gate mask and gate-width options."""

    def test_gate_mask_is_clipped_at_the_start_of_the_record(self):
        """A gate at sample 0 is clipped to the start of the record."""
        mask = _build_gate_mask(10, [0], gate_width_samples=4)

        np.testing.assert_array_equal(np.flatnonzero(mask), [0, 1, 2])

    def test_gives_the_gated_signal_and_the_gate_mask(self):
        """The gated Signal has the input's shape; the mask is in the captures."""
        session = M3Session()
        filtered = _filtered()
        peaks = _peaks(session, filtered)

        result = ecg_gating(filtered, peaks, session=session)

        gated = result["ecg_cleaned_emg"]
        assert isinstance(gated, Signal)
        assert gated.values.shape == filtered.values.shape
        assert gated.processing_state == "intermediate"
        assert gated.method == "m3resp.emg.processing.ecg.gate_ecg"
        assert any(gated is item for item in session.signals)

        mask = result["ecg_gating_captures"]["gate_mask"]
        assert mask.dtype == bool
        assert mask.shape == gated.values.shape
        np.testing.assert_array_equal(
            mask,
            _build_gate_mask(
                len(filtered.values),
                [p.sample_index for p in peaks],
                gate_width_samples=205,
            ),
        )

    def test_default_fill_method_is_running_rms(self):
        """The default fill is method 3, as in `gate_ecg` and `preprocess_emg`."""
        session = M3Session()
        filtered = _filtered()
        peaks = _peaks(session, filtered)

        default = ecg_gating(filtered, peaks, session=session)["ecg_cleaned_emg"]
        rms = ecg_gating(filtered, peaks, session=session, fill_method=3)[
            "ecg_cleaned_emg"
        ]

        np.testing.assert_array_equal(default.values, rms.values)

    def test_rejects_both_gate_width_forms_at_once(self):
        """Giving gate width in both seconds and samples raises ValueError."""
        session = M3Session()
        filtered = _filtered()

        with pytest.raises(ValueError, match="only one of"):
            ecg_gating(
                filtered,
                _peaks(session, filtered),
                session=session,
                gate_width_seconds=0.1,
                gate_width_samples=100,
            )

    def test_zero_fill_zeroes_exactly_the_masked_samples(self):
        """With fill method 0 the masked samples, and only those, become 0."""
        session = M3Session()
        filtered = _filtered()

        result = ecg_gating(
            filtered, _peaks(session, filtered), session=session, fill_method=0
        )

        gated = result["ecg_cleaned_emg"].values
        mask = result["ecg_gating_captures"]["gate_mask"]
        assert np.all(gated[mask] == 0)
        np.testing.assert_array_equal(gated[~mask], filtered.values[~mask])


class TestEcgWaveletDenoising:
    """`emg.ecg_wavelet_denoising`: results and padding."""

    def test_keeps_the_upstream_results_with_padding(self):
        """The cleaned trace and the wavelet results are kept; only the
        decomposition stays at the padded length."""
        pytest.importorskip("pywt")
        session = M3Session()
        filtered = _filtered(n_samples=40965)

        result = ecg_wavelet_denoising(
            filtered, _peaks(session, filtered), session=session, levels=4
        )

        cleaned = result["ecg_cleaned_emg"]
        captures = result["ecg_wavelet_captures"]
        assert cleaned.values.shape == (40965,)
        assert cleaned.name == "EMGdi_ecg_wavelet_denoised"
        assert np.asarray(captures["decomposition"]).shape[-1] == 40976
        assert captures["thresholds"].shape[-1] == 40965
        assert captures["gate_bool_array"].shape == (40965,)
        assert session.processed["emg"]["ecg_cleaned"] is cleaned

    @pytest.mark.parametrize("n_samples", [6.0, 7.4, 7.5, 8.0, 10, 14.5])
    def test_wavelet_denoising_works_with_short_signals(self, n_samples):
        """The wavelet denoising step works with signals shorter than the standard
        15 s window length for noise estimation, and warns about it."""
        pytest.importorskip("pywt")
        session = M3Session()
        n_samples = int(n_samples * FS)
        filtered = _filtered(n_samples=n_samples)

        with pytest.warns(UserWarning, match="Signal length"):
            result = ecg_wavelet_denoising(
                filtered, _peaks(session, filtered), session=session, levels=4
            )

        cleaned = result["ecg_cleaned_emg"]
        assert cleaned.values.shape == (n_samples,)
        assert cleaned.name == "EMGdi_ecg_wavelet_denoised"
        assert session.processed["emg"]["ecg_cleaned"] is cleaned
