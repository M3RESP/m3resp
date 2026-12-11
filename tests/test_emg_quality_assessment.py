"""EMG and occlusion-pressure quality criteria (`m3resp.emg.processing.quality`).

Called through `EMGArrayAPI`, which wraps the arrays in Signals and breaths.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pytest
from emg_array_api import EMGArrayAPI
from scipy.integrate import trapezoid
from scipy.signal import find_peaks, square

from m3resp.processing.intervals import onoff_from_baseline_crossings
from m3resp.processing.metrics import area_under_baseline, window_integral
from m3resp.processing.windows import rolling_rms

#: The quality criteria with the array signatures these tests were written for.
quality = EMGArrayAPI()
moving_baseline = quality.moving_baseline

EMG_FS = 2048
VENT_FS = 100
RESPIRATORY_RATE = 30
BREATH_FREQUENCY = RESPIRATORY_RATE / 60
BREATH_PERIOD = 1 / BREATH_FREQUENCY

#: Peaks, starts and ends of three 2.5-second blocks, one every 5 seconds.
BLOCK_PEAK_INDICES = [(5 // 2 + x * 5) * EMG_FS for x in range(3)]
BLOCK_START_INDICES = [(5 + x * 5 * 4) * EMG_FS // 4 for x in range(3)]
BLOCK_END_INDICES = [(15 + x * 5 * 4) * EMG_FS // 4 - 1 for x in range(3)]


@dataclass(frozen=True)
class EmgBreaths:
    """A synthetic EMG envelope with its detected breaths and their areas."""

    time: np.ndarray
    envelope: np.ndarray
    baseline: np.ndarray
    peak_indices: np.ndarray
    start_indices: np.ndarray
    end_indices: np.ndarray
    time_products: np.ndarray
    areas_under_baseline: np.ndarray


@dataclass(frozen=True)
class Occlusions:
    """A synthetic airway-pressure signal with one occlusion per breath."""

    time: np.ndarray
    dips: np.ndarray
    pressure: np.ndarray
    peak_indices: np.ndarray
    end_indices: np.ndarray
    time_products: np.ndarray


@pytest.fixture(scope="module")
def emg_breaths() -> EmgBreaths:
    """Ten seconds of synthetic EMG breathing at 30 /min, with its breaths."""
    rng = np.random.default_rng(0)
    t = np.arange(10 * EMG_FS) / EMG_FS
    bursts = np.clip(np.cos((BREATH_FREQUENCY * t - 0.5) * 2 * np.pi), 0, None)
    emg = bursts * rng.normal(0, 1, t.size) + rng.normal(0, 0.1, t.size)

    envelope = rolling_rms(emg, window_length=EMG_FS // 5)
    baseline = moving_baseline(
        envelope, window_samples=5 * EMG_FS, step_samples=EMG_FS // 2
    )
    peaks, _ = find_peaks(envelope, prominence=0.1)
    starts, ends, *_ = onoff_from_baseline_crossings(envelope, baseline, peaks)
    time_products = window_integral(envelope, EMG_FS, starts, ends)
    areas, _ = area_under_baseline(
        envelope,
        EMG_FS,
        peaks,
        starts,
        ends,
        window=5 * EMG_FS,
        baseline=baseline,
    )
    return EmgBreaths(t, envelope, baseline, peaks, starts, ends, time_products, areas)


@pytest.fixture(scope="module")
def occlusions() -> Occlusions:
    """Ten seconds of half-sine pressure dips at 30 /min, sampled at 100 Hz."""
    samples = np.arange(10 * VENT_FS)
    t = (samples + 1) / VENT_FS
    dips = np.clip(np.sin(BREATH_FREQUENCY * t * 2 * np.pi), None, 0)
    pressure = 5 * dips

    peaks, _ = find_peaks(-pressure, prominence=0.1)
    starts = samples[np.isclose((t + BREATH_PERIOD / 2) % BREATH_PERIOD, 0)]
    ends = samples[np.isclose(t % BREATH_PERIOD, 0)]
    time_products = np.array(
        [
            trapezoid(-pressure[start:end], dx=1 / VENT_FS)
            for start, end in zip(starts, ends, strict=False)
        ]
    )[: len(peaks)]
    return Occlusions(t, dips, pressure, peaks, ends, time_products)


@pytest.fixture(scope="module")
def block_signal() -> np.ndarray:
    """Fifteen seconds of blocks of the given height: 2.5 s on, 2.5 s off."""
    t = np.arange(15 * EMG_FS) / EMG_FS
    return np.clip(square((t - 1.25) / 5 * 2 * np.pi, duty=0.5), 0, None)


@pytest.mark.emg
class TestSnrPseudo:
    """`quality.snr_pseudo`."""

    def test_gives_one_ratio_per_peak_equal_to_the_block_height(self, block_signal):
        """10-high blocks over a unit baseline have an SNR of 10."""
        signal = 10 * block_signal

        snr = quality.snr_pseudo(
            signal,
            BLOCK_PEAK_INDICES,
            np.ones(signal.shape),
            sample_frequency=EMG_FS,
        )

        assert len(snr) == len(BLOCK_PEAK_INDICES)
        assert np.median(snr) == pytest.approx(10.0, abs=5e-4)


@pytest.mark.emg
@pytest.mark.ventilator
class TestPoccQuality:
    """`quality.pocc_quality`."""

    def test_accepts_clean_occlusions(self, occlusions):
        """Smooth half-sine occlusions are all valid."""
        valid, _ = quality.pocc_quality(
            occlusions.pressure,
            occlusions.peak_indices,
            occlusions.end_indices,
            occlusions.time_products,
        )

        assert np.all(valid)

    def test_rejects_negative_upslope(self, occlusions):
        """A second dip during the last upslope makes that occlusion invalid."""
        t = occlusions.time
        shifted = np.clip(
            np.sin(((BREATH_FREQUENCY - 0.025) * t - 0.11) * 2 * np.pi), None, 0
        )
        shifted[t < 7.0] = 0
        pressure = 5 * occlusions.dips + 4 * shifted

        valid, _ = quality.pocc_quality(
            pressure,
            occlusions.peak_indices,
            occlusions.end_indices,
            occlusions.time_products,
        )

        assert not valid[-1]

    def test_rejects_steep_upslope(self, occlusions):
        """An occlusion released too quickly is invalid."""
        t = occlusions.time
        shifted = np.clip(np.sin((BREATH_FREQUENCY * t - 0.4) * 2 * np.pi), None, 0)
        pressure = 1000 * occlusions.dips * shifted**4

        peaks, _ = find_peaks(-pressure, prominence=0.1)
        baseline = moving_baseline(
            -pressure,
            window_samples=int(7.5 * VENT_FS),
            step_samples=VENT_FS // 5,
        )
        starts, ends, *_ = onoff_from_baseline_crossings(pressure, baseline, peaks)
        time_products = np.array(
            [
                trapezoid(-pressure[start:end], dx=1 / VENT_FS)
                for start, end in zip(starts, ends, strict=True)
            ]
        )

        valid, _ = quality.pocc_quality(pressure, peaks, ends, time_products)

        assert not valid[-1]


@pytest.mark.emg
@pytest.mark.ventilator
class TestDetectNonConsecutiveManoeuvres:
    """`quality.detect_non_consecutive_manoeuvres`."""

    def test_accepts_manoeuvres_separated_by_breaths(self):
        """Manoeuvres with ventilator breaths between them are all valid."""
        valid = quality.detect_non_consecutive_manoeuvres(
            ventilator_breath_indices=np.arange(1, 20, 2),
            manoeuvre_indices=np.arange(1, 20, 10),
        )

        assert np.all(valid)

    def test_rejects_back_to_back_manoeuvres(self):
        """Two manoeuvres with no breath between them are flagged."""
        valid = quality.detect_non_consecutive_manoeuvres(
            ventilator_breath_indices=np.arange(1, 20, 2),
            manoeuvre_indices=np.array([1, 7, 9]),
        )

        assert not np.all(valid)


@pytest.mark.emg
class TestPercentageUnderBaseline:
    """`quality.percentage_under_baseline` on 3-high blocks."""

    @pytest.mark.parametrize(
        ("baseline_level", "all_valid"),
        [(1.0, True), (2.0, False)],
        ids=["low-baseline", "high-baseline"],
    )
    def test_flags_breaths_with_a_large_area_under_the_baseline(
        self, block_signal, baseline_level, all_valid
    ):
        """A baseline of 2 puts too much of each block under it; 1 does not."""
        signal = 3 * block_signal

        valid, _, _ = quality.percentage_under_baseline(
            signal,
            BLOCK_PEAK_INDICES,
            BLOCK_START_INDICES,
            BLOCK_END_INDICES,
            np.full(signal.shape, baseline_level),
            sample_frequency=EMG_FS,
            aub_threshold=40,
        )

        assert bool(np.all(valid)) is all_valid


@pytest.mark.emg
class TestOutlierDetection:
    """Outlier checks on the synthetic EMG breaths."""

    def test_no_locally_high_area_under_baseline(self, emg_breaths):
        """No breath has an area under the baseline far above the others."""
        valid = quality.detect_local_high_aub(
            emg_breaths.areas_under_baseline,
            threshold_percentile=75,
            threshold_factor=4,
        )

        assert np.all(valid)

    def test_no_extreme_time_products(self, emg_breaths):
        """No breath has an extreme time product."""
        valid = quality.detect_extreme_time_products(
            emg_breaths.time_products,
            upper_percentile=95.0,
            upper_factor=10.0,
            lower_percentile=5.0,
            lower_factor=0.1,
        )

        assert np.all(valid)


@pytest.mark.emg
class TestEvaluateBellCurveError:
    """`quality.evaluate_bell_curve_error`."""

    def test_bell_shaped_breaths_are_valid(self, emg_breaths):
        """All five breaths fit a bell curve within 10 % error."""
        valid, _, percentage_error, *_ = quality.evaluate_bell_curve_error(
            emg_breaths.peak_indices,
            emg_breaths.start_indices,
            emg_breaths.end_indices,
            emg_breaths.envelope,
            emg_breaths.time_products,
            sample_frequency=EMG_FS,
            bell_threshold=40,
        )

        np.testing.assert_array_equal(valid, [True] * 5)
        np.testing.assert_array_less(np.abs(percentage_error - 5), 5)


@pytest.mark.emg
class TestInterpeakDistance:
    """`quality.interpeak_distance`."""

    def test_cardiac_rate_above_respiratory_rate_is_valid(self):
        """ECG peaks every sample and EMG peaks every 3 samples pass the check."""
        ecg_peaks = np.arange(1, 11)
        emg_peaks = np.array([1, 4, 7, 10])

        assert quality.interpeak_distance(ecg_peaks, emg_peaks, threshold=1.1)


@pytest.mark.emg
@pytest.mark.ventilator
class TestEvaluateEventTiming:
    """`quality.evaluate_event_timing`: EMG peaks must precede ventilator peaks."""

    @pytest.mark.parametrize(
        ("emg_phase", "vent_phase", "expected_delta", "expected_correct"),
        [
            (0.2, 0.25, 0.1, True),
            (0.55, 0.25, -0.6, False),
            (0.05, 0.6, 1.1, False),
        ],
        ids=["correct", "too-late", "too-early"],
    )
    def test_timing(self, emg_phase, vent_phase, expected_delta, expected_correct):
        """Delays within [-0.5 s, half a breath] are correct; others are not."""
        n_breaths = int(10 * BREATH_FREQUENCY)
        emg_times = [(i + emg_phase) * BREATH_PERIOD for i in range(n_breaths)]
        vent_times = [(i + vent_phase) * BREATH_PERIOD for i in range(n_breaths)]

        correct, delta = quality.evaluate_event_timing(
            emg_times,
            vent_times,
            min_delta=-0.5,
            max_delta=0.5 * BREATH_PERIOD,
        )

        np.testing.assert_array_almost_equal(delta, [expected_delta] * n_breaths, 6)
        np.testing.assert_array_equal(correct, [expected_correct] * n_breaths)


@pytest.mark.emg
@pytest.mark.ventilator
class TestEvaluateRespiratoryRates:
    """`quality.evaluate_respiratory_rates`."""

    def test_every_ventilator_breath_has_an_emg_breath(self, emg_breaths):
        """All breaths at the ventilator rate are detected in the EMG."""
        fraction, criterion_met = quality.evaluate_respiratory_rates(
            emg_breaths.peak_indices,
            emg_breaths.time.max(),
            RESPIRATORY_RATE,
        )

        assert fraction == pytest.approx(1.0, abs=5e-3)
        assert criterion_met
