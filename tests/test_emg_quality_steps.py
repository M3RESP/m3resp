"""The EMG quality steps: per-breath ``IntervalData`` values and ``QualityFlag``s.

The ventilator quality steps (`pocc_quality`, `detect_non_consecutive_manoeuvres`)
keep their array signatures until the ventilator steps are rewritten.
"""

from __future__ import annotations

from typing import Any

import pytest
from emg_array_api import breaths, events, signal, timed_breaths

from m3resp.core.session import M3Session
from m3resp.data import IntervalData, QualityFlag
from m3resp.workflows.steps.emg import (
    area_under_baseline,
    detect_extreme_time_products,
    detect_local_high_aub,
    evaluate_bell_curve_error,
    evaluate_event_timing,
    evaluate_respiratory_rates,
    interpeak_dist,
    percentage_under_baseline,
    snr_pseudo,
    time_product,
)
from m3resp.workflows.steps.ventilator import (
    detect_non_consecutive_manoeuvres,
    pocc_quality,
)

np = pytest.importorskip("numpy")

FS = 100.0


def _synthetic_breaths(
    *, fs: float = FS, n_breaths: int = 6, duration_seconds: float = 30.0
) -> dict[str, Any]:
    """A clean envelope with `n_breaths` bell-shaped bursts and a flat
    baseline, plus the matching breaths - enough structure for every quality
    step to produce real, non-degenerate output."""

    n_samples = int(duration_seconds * fs)
    values = np.full(n_samples, 0.5)
    peak_indices = []
    start_indices = []
    end_indices = []
    period = n_samples // (n_breaths + 1)
    for i in range(1, n_breaths + 1):
        center = i * period
        width = period // 3
        start = center - width
        end = center + width
        bump = 3.0 * np.exp(
            -0.5 * ((np.arange(start, end) - center) / (width / 3)) ** 2
        )
        values[start:end] += bump
        peak_indices.append(center)
        start_indices.append(start)
        end_indices.append(end)

    return {
        "envelope": signal(values, fs, name="EMGdi_envelope", channel="EMGdi"),
        "baseline": signal(
            np.full(n_samples, 0.5), fs, name="EMGdi_baseline", channel="EMGdi"
        ),
        "breaths": breaths(peak_indices, fs, starts=start_indices, ends=end_indices),
        "peak_indices": np.array(peak_indices),
    }


@pytest.mark.emg
class TestSnrPseudo:
    """`emg.snr_pseudo`: one SNR value per breath."""

    def test_writes_one_value_per_breath(self):
        """The SNR is an `IntervalData` with one value per breath."""
        session = M3Session()
        data = _synthetic_breaths()

        result = snr_pseudo(
            data["envelope"], data["breaths"], data["baseline"], session=session
        )["snr_pseudo"]

        assert isinstance(result, IntervalData)
        assert len(result.values) == len(data["breaths"])
        assert list(result.intervals) == data["breaths"]
        assert np.all(np.asarray(result.values) > 1.0)
        assert len(session.quality) == 0


@pytest.mark.emg
class TestPercentageUnderBaseline:
    """`emg.percentage_under_baseline`: one flag per breath."""

    def test_writes_one_flag_per_breath(self):
        """One flag per breath is written to the session."""
        session = M3Session()
        data = _synthetic_breaths()

        flags = percentage_under_baseline(
            data["envelope"], data["breaths"], data["baseline"], session=session
        )["percentage_under_baseline_flags"]

        assert len(flags) == len(data["breaths"])
        assert all(isinstance(flag, QualityFlag) for flag in flags)
        assert all(flag.passed for flag in flags)
        assert len(session.quality) == len(flags)


@pytest.mark.emg
class TestDetectLocalHighAub:
    """`emg.detect_local_high_aub`: one flag per breath."""

    def test_writes_one_flag_per_breath(self):
        """One flag per breath is written from the areas under the baseline."""
        session = M3Session()
        data = _synthetic_breaths()
        # A baseline above the quiet level, so every breath has some area
        # under it (all-zero areas fail upstream's strict `aub < threshold`).
        high_baseline = signal(np.full(len(data["envelope"].values), 0.6), FS)
        areas = area_under_baseline(
            data["envelope"], data["breaths"], high_baseline, session=session
        )["area_under_baseline"]
        assert isinstance(areas, IntervalData)
        assert np.all(np.asarray(areas.values) > 0)

        flags = detect_local_high_aub(areas, session=session)[
            "detect_local_high_aub_flags"
        ]

        assert len(flags) == len(data["breaths"])
        assert all(flag.passed for flag in flags)


@pytest.mark.emg
class TestDetectExtremeTimeProducts:
    """`emg.detect_extreme_time_products`: one flag per breath."""

    def test_writes_one_flag_per_breath(self):
        """One flag per breath is written from the time products."""
        session = M3Session()
        data = _synthetic_breaths()
        products = time_product(
            data["envelope"],
            data["breaths"],
            session=session,
            baseline=data["baseline"],
        )["time_product"]
        assert isinstance(products, IntervalData)
        assert np.all(np.asarray(products.values) > 0)

        flags = detect_extreme_time_products(products, session=session)[
            "detect_extreme_time_products_flags"
        ]

        assert len(flags) == len(data["breaths"])
        assert all(flag.passed for flag in flags)


@pytest.mark.ventilator
class TestDetectNonConsecutiveManoeuvres:
    """`ventilator.detect_non_consecutive_manoeuvres` flags."""

    def test_writes_one_airway_pressure_flag_per_manoeuvre(self):
        """One ventilator airway-pressure flag is written per manoeuvre."""
        session = M3Session()
        ventilator_breaths = breaths(
            [0, 1000, 2000, 3000, 4000], 100.0, modality="ventilator"
        )
        manoeuvres = breaths([500, 2500], 100.0, modality="ventilator")
        out = detect_non_consecutive_manoeuvres(
            ventilator_breaths, manoeuvres, session=session
        )

        flags = out["detect_non_consecutive_manoeuvres_flags"]
        assert len(flags) == len(manoeuvres)
        assert all(f.modality == "ventilator" for f in flags)
        assert all(f.category == "airway_pressure" for f in flags)
        assert list(session.quality) == flags


@pytest.mark.emg
class TestEvaluateBellCurveError:
    """`emg.evaluate_bell_curve_error`: one flag per breath."""

    def test_writes_one_flag_per_breath(self):
        """Bell-shaped breaths each get a passing flag."""
        session = M3Session()
        data = _synthetic_breaths()
        products = time_product(
            data["envelope"],
            data["breaths"],
            session=session,
            baseline=data["baseline"],
        )["time_product"]

        flags = evaluate_bell_curve_error(
            data["envelope"], data["breaths"], products, session=session
        )["evaluate_bell_curve_error_flags"]

        assert len(flags) == len(data["breaths"])
        assert all(isinstance(flag, QualityFlag) for flag in flags)
        assert all(flag.passed for flag in flags)


@pytest.mark.emg
@pytest.mark.ventilator
class TestEvaluateEventTiming:
    """`emg.evaluate_event_timing`: EMG/ventilator breath pairing."""

    def test_writes_one_flag_per_paired_breath(self):
        """Each EMG breath is paired with the ventilator breath nearest in time."""
        session = M3Session()
        emg_times = np.arange(6) * 4.0 + 2.0
        flags = evaluate_event_timing(
            timed_breaths(emg_times),
            timed_breaths(emg_times + 0.2, modality="ventilator"),
            session=session,
        )["evaluate_event_timing_flags"]

        assert len(flags) == len(emg_times)
        np.testing.assert_allclose([flag.value for flag in flags], 0.2)
        assert all(flag.passed for flag in flags)

    def test_reports_unpaired_breaths_instead_of_silently_dropping_them(self):
        """EMG breaths without a ventilator match are counted in one warning."""
        session = M3Session()
        emg_times = np.arange(6) * 4.0 + 2.0

        flags = evaluate_event_timing(
            timed_breaths(emg_times),
            timed_breaths(emg_times[:-1] + 0.2, modality="ventilator"),
            session=session,
        )["evaluate_event_timing_flags"]

        unpaired = [
            flag for flag in flags if flag.name == "evaluate_event_timing_unpaired"
        ]
        assert len(unpaired) == 1
        assert unpaired[0].severity == "warning"
        assert unpaired[0].value == 1
        assert len(flags) == len(emg_times)


@pytest.mark.emg
class TestEvaluateRespiratoryRates:
    """`emg.evaluate_respiratory_rates`: rate agreement check."""

    def test_writes_one_flag(self):
        """One overall flag is written for the recording."""
        session = M3Session()
        data = _synthetic_breaths()

        flag = evaluate_respiratory_rates(
            data["envelope"], data["breaths"], 12.0, session=session
        )["evaluate_respiratory_rates_flag"]

        assert isinstance(flag, QualityFlag)
        assert len(session.quality) == 1


class TestPoccQualityAndInterpeakDist:
    """`ventilator.pocc_quality` and `emg.interpeak_dist`."""

    @pytest.mark.ventilator
    def test_pocc_quality_labels_criteria_rows_explicitly(self):
        """Pocc quality results name each criterion they report."""
        session = M3Session()
        pressure = -np.abs(np.sin(np.linspace(0, 10, 2000))) * 5.0
        ventilator_signals = {
            "airway_pressure": signal(
                pressure, 100.0, name="airway_pressure", modality="ventilator"
            )
        }
        occlusions = breaths(
            [100, 800], 100.0, starts=[60, 760], ends=[150, 850], modality="ventilator"
        )
        time_products = IntervalData(
            name="pocc_time_product",
            modality="ventilator",
            intervals=occlusions,
            values=np.array([1.0, 1.5]),
        )

        out = pocc_quality(
            ventilator_signals, occlusions, time_products, session=session
        )

        flags = out["pocc_quality_flags"]
        assert len(flags) == len(occlusions)
        for flag in flags:
            assert {"dp_up_10", "dp_up_90", "dp_up_90_norm"} <= set(flag.metadata)

    @pytest.mark.emg
    def test_interpeak_dist_requires_at_least_two_peaks_each(self):
        """`interpeak_dist` needs at least two EMG and two ECG peaks."""
        with pytest.raises(ValueError, match="at least two peaks"):
            interpeak_dist(events([1], FS), breaths([1, 2], FS), session=M3Session())

    @pytest.mark.emg
    def test_interpeak_dist_passes_when_the_heart_beats_faster(self):
        """ECG peaks closer together than the breaths pass the check."""
        flag = interpeak_dist(
            events(np.arange(0, 3000, 80), FS),
            breaths(np.arange(200, 3000, 400), FS),
            session=M3Session(),
        )["interpeak_dist_flag"]

        assert isinstance(flag, QualityFlag)
        assert flag.passed
