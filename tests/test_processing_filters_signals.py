"""The filters of `m3resp.processing.filters` with a Signal or with missing values.

Each filter takes a numpy array or a Signal and gives the same type. A
series with NaN at every sample stays NaN; a series with NaN at some samples
only is refused.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from m3resp.core.exceptions import FilterSettingWarning
from m3resp.data import Signal, TimeSeries
from m3resp.processing import filters

pytest.importorskip("scipy")

FS = 20.0

# Each filter with settings that suit 20 samples per second.
FILTERS: dict[str, tuple[Any, dict[str, Any]]] = {
    "butterworth_filter": (
        filters.butterworth_filter,
        {"filter_type": "lowpass", "cutoff_frequency": 1.0, "order": 4},
    ),
    "lowpass_filter": (filters.lowpass_filter, {"cutoff_frequency": 1.0}),
    "highpass_filter": (filters.highpass_filter, {"cutoff_frequency": 0.05}),
    "bandpass_filter": (filters.bandpass_filter, {"cutoff_frequency": (0.05, 1.0)}),
    "bandstop_filter": (filters.bandstop_filter, {"cutoff_frequency": (0.8, 1.2)}),
    "notch_filter": (filters.notch_filter, {"frequency": 1.0, "quality_factor": 5.0}),
    "harmonic_notch_filter": (
        filters.harmonic_notch_filter,
        {"base_frequency": 1.0, "distance": 0.2},
    ),
}


def _pixels() -> Signal:
    rng = np.random.default_rng(7)
    time = np.arange(400) / FS
    values = (
        rng.normal(size=(400, 4, 3)) + np.sin(2 * np.pi * 0.3 * time)[:, None, None]
    )
    values[:, 0, 0] = np.nan  # a pixel that was never measured
    return Signal(
        time=time,
        values=values,
        sample_frequency=FS,
        name="pixel impedance",
        modality="eit",
        category="impedance",
        metadata={"source": "test"},
    )


@pytest.mark.parametrize("function", sorted(FILTERS))
def test_a_signal_gives_a_signal_with_the_values_of_the_array_filter(
    function: str,
) -> None:
    apply, settings = FILTERS[function]
    pixels = _pixels()

    filtered = apply(pixels, **settings)

    assert isinstance(filtered, Signal)
    method = function if "notch" in function else "butterworth_filter"
    assert filtered.method == f"m3resp.processing.filters.{method}"
    assert filtered.processing_state == "intermediate"
    assert filtered.name == "pixel impedance"
    assert filtered.metadata == pixels.metadata
    assert filtered.metadata is not pixels.metadata
    np.testing.assert_array_equal(filtered.time, pixels.time)
    assert filtered.time is not pixels.time
    assert np.isnan(filtered.values[:, 0, 0]).all()
    one_pixel = apply(
        np.asarray(pixels.values)[:, 1, 2], sample_frequency=FS, **settings
    )
    np.testing.assert_allclose(filtered.values[:, 1, 2], one_pixel, rtol=0, atol=1e-12)


def test_a_time_series_gives_a_time_series() -> None:
    series = TimeSeries(
        values=np.sin(np.arange(200) / FS),
        time=np.arange(200) / FS,
        sample_frequency=FS,
    )

    filtered = filters.lowpass_filter(series, cutoff_frequency=1.0, name="smooth")

    assert type(filtered) is TimeSeries
    assert filtered.name == "smooth"


def test_the_captures_hold_the_signal_before_and_after_the_filter() -> None:
    pixels = _pixels()
    captures: dict[str, Any] = {}

    filtered = filters.bandpass_filter(
        pixels, cutoff_frequency=(0.05, 1.0), order=4, captures=captures
    )

    assert captures["unfiltered_data"] is pixels
    assert captures["filtered_data"] is filtered
    assert captures["sample_frequency"] == FS
    assert captures["high_pass_frequency"] == 0.05
    assert captures["low_pass_frequency"] == 1.0


@pytest.mark.parametrize("axis", [0, 1])
def test_an_array_column_without_values_stays_without_values(axis: int) -> None:
    values = np.random.default_rng(3).normal(size=(300, 3))
    values[:, 0] = np.nan
    values = np.moveaxis(values, 0, axis)

    filtered = filters.lowpass_filter(
        values, cutoff_frequency=1.0, sample_frequency=FS, axis=axis
    )

    filtered = np.moveaxis(filtered, axis, 0)
    assert np.isnan(filtered[:, 0]).all()
    alone = filters.lowpass_filter(
        np.moveaxis(values, axis, 0)[:, 1], cutoff_frequency=1.0, sample_frequency=FS
    )
    np.testing.assert_array_equal(filtered[:, 1], alone)


def test_a_one_dimensional_array_without_values_stays_without_values() -> None:
    filtered = filters.lowpass_filter(
        np.full(100, np.nan), cutoff_frequency=1.0, sample_frequency=FS
    )

    assert np.isnan(filtered).all()


@pytest.mark.parametrize("function", sorted(FILTERS))
def test_a_series_with_a_gap_is_refused(function: str) -> None:
    apply, settings = FILTERS[function]
    pixels = _pixels()
    values = np.array(pixels.values)
    values[10:12, 2, 1] = np.nan
    gap = Signal(time=pixels.time, values=values, sample_frequency=FS)

    with pytest.raises(ValueError, match=r"1 series \(for example at \(2, 1\)\)"):
        apply(gap, **settings)
    with pytest.raises(ValueError, match="NaN or infinite values at some samples"):
        apply(values[:, 2, 1], sample_frequency=FS, **settings)


def test_an_array_needs_a_sample_frequency() -> None:
    with pytest.raises(ValueError, match="needs sample_frequency"):
        filters.lowpass_filter(np.zeros(100), cutoff_frequency=1.0)


def test_a_signal_gives_its_own_sample_frequency() -> None:
    pixels = _pixels()

    same = filters.lowpass_filter(pixels, cutoff_frequency=1.0, sample_frequency=FS)
    np.testing.assert_array_equal(
        same.values, filters.lowpass_filter(pixels, cutoff_frequency=1.0).values
    )
    with pytest.raises(ValueError, match="differs from the sample frequency"):
        filters.lowpass_filter(pixels, cutoff_frequency=1.0, sample_frequency=2 * FS)


def test_a_signal_without_a_sample_frequency_is_refused() -> None:
    signal = Signal(time=np.arange(100) / FS, values=np.zeros(100), name="trace")

    with pytest.raises(ValueError, match="needs the samples per second of 'trace'"):
        filters.lowpass_filter(signal, cutoff_frequency=1.0)


def test_a_signal_has_time_along_the_first_axis() -> None:
    with pytest.raises(ValueError, match="axis must be 0"):
        filters.lowpass_filter(_pixels(), cutoff_frequency=1.0, axis=1)


def test_an_order_above_10_gives_a_warning_and_filters() -> None:
    pixels = _pixels()

    with pytest.warns(
        FilterSettingWarning, match="Butterworth order of 11 is above 10"
    ):
        filtered = filters.lowpass_filter(pixels, cutoff_frequency=1.0, order=11)
    with pytest.warns(FilterSettingWarning):
        expected = filters.lowpass_filter(
            np.asarray(pixels.values)[:, 1, 1],
            cutoff_frequency=1.0,
            sample_frequency=FS,
            order=11,
        )
    np.testing.assert_array_equal(filtered.values[:, 1, 1], expected)


@pytest.mark.parametrize("order", [0, -1])
def test_an_order_below_1_is_refused(order: int) -> None:
    with pytest.raises(ValueError, match="must be 1 or more"):
        filters.lowpass_filter(_pixels(), cutoff_frequency=1.0, order=order)
