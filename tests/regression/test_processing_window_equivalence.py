"""Regression tests for shared window primitives against upstream packages."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pytest

from m3resp.processing.windows import (
    moving_average,
    naive_rolling_rms,
    rolling_arv,
    rolling_arv_ci,
    rolling_envelope,
    rolling_rms,
    rolling_rms_ci,
)

pytest.importorskip("resurfemg")


def _add_sibling_checkout_to_path(name: str) -> None:
    repo_root = Path(__file__).resolve().parents[2]
    sibling = repo_root.parent / name
    if sibling.exists() and str(sibling) not in sys.path:
        sys.path.insert(0, os.fspath(sibling))


def _synthetic_signal(fs: float = 1000.0, duration_seconds: float = 3.0):
    time = np.arange(int(fs * duration_seconds)) / fs
    return (
        np.sin(2 * np.pi * 0.3 * time)
        + 0.3 * np.sin(2 * np.pi * 85 * time)
        + 0.05 * np.sin(2 * np.pi * 180 * time)
    )


@pytest.mark.eit
def test_moving_average_reproduces_eitprocessing_exactly():
    pytest.importorskip("eitprocessing")
    from eitprocessing.features.moving_average import MovingAverage

    values = _synthetic_signal(fs=20.0, duration_seconds=20.0)

    expected = MovingAverage(
        window_size=30,
        window_function=np.blackman,
        padding_type="edge",
    ).apply(values)
    actual = moving_average(
        values,
        window_size=30,
        window_function=np.blackman,
        padding_type="edge",
    )

    np.testing.assert_array_equal(actual, expected)


@pytest.mark.eit
def test_moving_average_shortens_overlong_window_like_eitprocessing():
    pytest.importorskip("eitprocessing")
    from eitprocessing.features.moving_average import MovingAverage

    values = np.array([1.0, 2.0, 4.0, 8.0])

    expected = MovingAverage(window_size=99).apply(values)
    actual = moving_average(values, window_size=99)

    np.testing.assert_array_equal(actual, expected)


@pytest.mark.emg
def test_resurfemg_rms_and_arv_envelopes_match_shared_windows_exactly():
    _add_sibling_checkout_to_path("ReSurfEMG")

    from resurfemg.preprocessing.envelope import (
        full_rolling_arv,
        full_rolling_rms,
    )
    from resurfemg.preprocessing.envelope import (
        naive_rolling_rms as resurfemg_naive_rolling_rms,
    )

    values = _synthetic_signal()
    window_length = 250

    np.testing.assert_array_equal(
        rolling_rms(values, window_length=window_length),
        full_rolling_rms(values, window_length),
    )
    np.testing.assert_array_equal(
        naive_rolling_rms(values, window_length=window_length),
        resurfemg_naive_rolling_rms(values, window_length),
    )
    np.testing.assert_array_equal(
        rolling_arv(values, window_length=window_length),
        full_rolling_arv(values, window_length),
    )


@pytest.mark.emg
def test_resurfemg_rolling_rms_ci_matches_shared_windows_exactly():
    """Where ReSurfEMG's RMS interval is defined, the native one is identical."""
    _add_sibling_checkout_to_path("ReSurfEMG")

    pytest.importorskip("scipy")
    from resurfemg.preprocessing.envelope import rolling_rms_ci as resurfemg_rms_ci

    values = _synthetic_signal(duration_seconds=1.0)
    window_length = 100
    alpha = 0.1

    expected = resurfemg_rms_ci(values, window_length, alpha=alpha)
    actual = rolling_rms_ci(values, window_length=window_length, alpha=alpha)

    np.testing.assert_array_equal(actual[0], expected[0])
    np.testing.assert_array_equal(actual[1], expected[1])


@pytest.mark.emg
def test_rolling_rms_ci_is_defined_where_resurfemg_returns_nan():
    """Deliberate divergence: ReSurfEMG returns NaN where the native one does not.

    ReSurfEMG gives NaN (1) for windows of constant input, whose zero standard
    error makes `scipy.stats.t.interval` NaN, and (2) where the lower bound of
    the mean-square interval is negative, before the square root. The native
    function returns a zero-width interval for (1) and clips the bound to 0
    for (2). Elsewhere the two must still agree exactly.
    """
    _add_sibling_checkout_to_path("ReSurfEMG")

    pytest.importorskip("scipy")
    from resurfemg.preprocessing.envelope import rolling_rms_ci as resurfemg_rms_ci

    # A quiet, exactly-zero stretch, a spike in it, then the usual signal.
    values = np.concatenate(
        [np.zeros(300), [5.0], np.zeros(300), _synthetic_signal(duration_seconds=1.0)]
    )
    window_length = 50

    with np.errstate(invalid="ignore"):
        expected = resurfemg_rms_ci(values, window_length)
    actual = rolling_rms_ci(values, window_length=window_length)

    for expected_bound, actual_bound in zip(expected, actual, strict=True):
        upstream_nan = np.isnan(expected_bound)
        assert upstream_nan.any(), "the input no longer triggers ReSurfEMG's NaNs"
        assert not np.isnan(actual_bound).any()
        np.testing.assert_array_equal(
            actual_bound[~upstream_nan], expected_bound[~upstream_nan]
        )
    assert np.all(actual[0] >= 0)


@pytest.mark.emg
def test_rolling_arv_ci_is_centred_like_resurfemg_with_rectified_width():
    """Deliberate divergence: same centre as ReSurfEMG, different width.

    Both intervals are centred on the ARV (the rolling mean of |values|), but
    ReSurfEMG takes the standard error of the signed `values`, which does not
    match that centre. The native function takes it of |values|, so the
    widths differ wherever the signal changes sign.
    """
    _add_sibling_checkout_to_path("ReSurfEMG")

    pytest.importorskip("scipy")
    from resurfemg.preprocessing.envelope import rolling_arv_ci as resurfemg_arv_ci

    values = _synthetic_signal(duration_seconds=1.0)
    window_length = 100
    alpha = 0.1

    expected = resurfemg_arv_ci(values, window_length, alpha=alpha)
    actual = rolling_arv_ci(values, window_length=window_length, alpha=alpha)

    # The midpoint is recovered as (lower + upper) / 2, so it agrees to
    # rounding, not bit for bit.
    np.testing.assert_allclose(
        (actual[0] + actual[1]) / 2,
        (expected[0] + expected[1]) / 2,
        rtol=0,
        atol=1e-12,
    )
    assert not np.allclose(actual[1] - actual[0], expected[1] - expected[0])


def test_rolling_envelope_dispatches_to_the_named_primitive():
    """`rolling_envelope` is only a seam over the two primitives above, so it
    must be bit-identical to calling them directly - no separate code path
    that could drift from the upstream-equivalence tests in this module."""

    values = _synthetic_signal(duration_seconds=1.0)
    window_length = 100

    np.testing.assert_array_equal(
        rolling_envelope(values, window_length=window_length, method="rms"),
        rolling_rms(values, window_length=window_length),
    )
    np.testing.assert_array_equal(
        rolling_envelope(values, window_length=window_length, method="arv"),
        rolling_arv(values, window_length=window_length),
    )
    # RMS is the default: the method respiratory-sEMG literature specifies.
    np.testing.assert_array_equal(
        rolling_envelope(values, window_length=window_length),
        rolling_rms(values, window_length=window_length),
    )


def test_rolling_envelope_rejects_an_unknown_method():
    with pytest.raises(ValueError, match="method must be one of"):
        rolling_envelope(
            _synthetic_signal(duration_seconds=0.1),
            window_length=10,
            method="peak_to_peak",
        )
