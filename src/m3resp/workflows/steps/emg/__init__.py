"""Registered EMG workflow steps."""

from __future__ import annotations

from .baseline import moving_baseline, slopesum_baseline
from .ecg_detection import ecg_detect_peaks
from .ecg_gating import ecg_gating
from .ecg_wavelet import ecg_wavelet_denoising
from .features import (
    amplitude,
    area_under_baseline,
    pseudo_slope,
    respiratory_rate,
    time_product,
    time_to_peak,
)
from .loading import (
    detect_breaths,
    load,
    peak_indices,
)
from .onoffpeak import (
    interpeak_dist,
    onoffpeak_baseline_crossing,
    onoffpeak_slope_extrapolation,
)
from .preprocessing import (
    bandpass_filter,
    envelope,
    notch_filter,
    preprocess,
    select_channel,
)
from .quality_events import (
    evaluate_bell_curve_error,
    evaluate_event_timing,
    evaluate_respiratory_rates,
)
from .quality_snr import (
    detect_extreme_time_products,
    detect_local_high_aub,
    percentage_under_baseline,
    snr_pseudo,
)
from .selection import remove_invalid_breaths
from .slicing import slice_recording

__all__ = [
    "amplitude",
    "area_under_baseline",
    "bandpass_filter",
    "detect_breaths",
    "detect_extreme_time_products",
    "detect_local_high_aub",
    "ecg_detect_peaks",
    "ecg_gating",
    "ecg_wavelet_denoising",
    "envelope",
    "evaluate_bell_curve_error",
    "evaluate_event_timing",
    "evaluate_respiratory_rates",
    "interpeak_dist",
    "load",
    "moving_baseline",
    "notch_filter",
    "onoffpeak_baseline_crossing",
    "onoffpeak_slope_extrapolation",
    "peak_indices",
    "percentage_under_baseline",
    "preprocess",
    "pseudo_slope",
    "remove_invalid_breaths",
    "respiratory_rate",
    "select_channel",
    "slice_recording",
    "slopesum_baseline",
    "snr_pseudo",
    "time_product",
    "time_to_peak",
]
