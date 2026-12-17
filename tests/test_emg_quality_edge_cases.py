"""Stage 2 ReSurfEMG gap migration, Phase 8 (plan/stage2/
2_resurfemg_gap_migration_implementation_plan.md) - characterization tests
for empty, NaN, zero-denominator, and mismatched-input behavior in the
quality steps. Per the plan: "When upstream behavior appears unsafe or
incorrect, capture it as a named compatibility case ... do not hide a
correction inside an unrelated port" - the one real bug found here
(interpeak_dist crashing with ZeroDivisionError instead of matching
upstream's own inf/nan-with-warning behavior) was fixed as its own change,
documented by the test below rather than silently folded into something else.
"""

from __future__ import annotations

import pytest
from emg_array_api import breaths, events, interval_data, signal

from m3resp.core.session import M3Session
from m3resp.data import IntervalData
from m3resp.workflows.steps.emg import (
    detect_extreme_time_products,
    interpeak_dist,
    percentage_under_baseline,
    snr_pseudo,
)

pytestmark = pytest.mark.emg

np = pytest.importorskip("numpy")

FS = 100.0


class TestEmptyInputs:
    """Quality steps given no breaths."""

    def test_snr_pseudo_with_no_breaths_produces_no_values_not_a_crash(self):
        """`snr_pseudo` with no breaths returns an empty `IntervalData`."""
        out = snr_pseudo(
            signal(np.zeros(100), FS),
            [],
            signal(np.zeros(100), FS),
            session=M3Session(),
        )

        result = out["snr_pseudo"]
        assert isinstance(result, IntervalData)
        assert len(result.values) == 0
        assert result.intervals == []


class TestNaNPropagation:
    """Quality steps given NaN data."""

    def test_nan_envelope_produces_nan_values_not_silent_passing(self):
        """A NaN envelope gives NaN SNR values."""
        out = snr_pseudo(
            signal(np.full(100, np.nan), FS),
            breaths([10, 20], FS, starts=[5, 15], ends=[15, 25]),
            signal(np.full(100, np.nan), FS),
            session=M3Session(),
        )

        values = np.asarray(out["snr_pseudo"].values, dtype=float)
        assert len(values) == 2
        assert np.all(np.isnan(values))


class TestInvalidBreaths:
    """Quality steps given breaths without a start before their end."""

    def test_percentage_under_baseline_rejects_a_breath_ending_before_it_starts(self):
        """A breath whose end comes before its start raises ValueError."""
        with pytest.raises(ValueError, match="start"):
            percentage_under_baseline(
                signal(np.zeros(100), FS),
                breaths([10, 20], FS, starts=[5, 25], ends=[15, 22]),
                signal(np.zeros(100), FS),
                session=M3Session(),
            )


class TestZeroDenominator:
    """Quality steps whose ratio has a zero denominator."""

    def test_interpeak_dist_with_degenerate_ecg_peaks_returns_inf_not_a_crash(self):
        """Identical ECG peaks give an infinite ratio instead of ZeroDivisionError."""
        # Regression: this previously raised a raw ZeroDivisionError from
        # Python float division; it now matches upstream interpeak_dist (a
        # RuntimeWarning plus an inf ratio, not a raised exception) for a
        # degenerate peak set (three identical ECG "peaks" -> a zero median
        # interval).
        with np.errstate(divide="ignore"):
            flag = interpeak_dist(
                events([100, 100, 100], FS),
                breaths([50, 150, 250], FS),
                session=M3Session(),
            )["interpeak_dist_flag"]

        assert np.isinf(flag.value)
        # inf >= threshold is True, matching upstream's own comparison.
        assert flag.passed is True


class TestFailedFit:
    """Quality steps whose statistics cannot be estimated."""

    def test_extreme_time_products_with_a_single_value_does_not_crash(self):
        """A single time product still yields one flag."""
        # A single value degenerates the percentile-based bounds (both are a
        # multiple of the one value), a legitimate "cannot meaningfully
        # evaluate extremeness" case, not a crash.
        products = interval_data([5.0], breaths([42], FS), name="time_product")

        flags = detect_extreme_time_products(products, session=M3Session())[
            "detect_extreme_time_products_flags"
        ]

        assert len(flags) == 1
        assert flags[0].value == 5.0
