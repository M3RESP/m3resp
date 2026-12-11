"""Registered EMG workflow steps.

The steps pass m3resp data between each other, as the EIT steps do: a
``Signal`` for each trace (``raw_emg``, ``filtered_emg``,
``ecg_cleaned_emg``, ``emg_envelope``, ``baseline``), ``Event``s for the ECG
peaks, ``BreathEvent``s for the breaths, an ``IntervalData`` for each
per-breath value and ``QualityFlag``s for each check. The array math is done
by ``m3resp.emg.processing``. The usual order is::

    emg.load -> emg.select_channel -> emg.bandpass_filter [-> emg.notch_filter]
    -> emg.ecg_detect_peaks -> emg.ecg_gating | emg.ecg_wavelet_denoising
    -> emg.envelope -> emg.moving_baseline | emg.slopesum_baseline
    -> emg.detect_breaths -> emg.onoffpeak_baseline_crossing | ..._slope_extrapolation
    -> per-breath values and quality checks

``emg.preprocess`` runs channel selection and the filters in one step.

Ventilator-only steps live in ``m3resp.workflows.steps.ventilator``. Two
steps here read ventilator results (``emg.evaluate_event_timing``,
``emg.evaluate_respiratory_rates``): they judge the EMG breath detection,
with the ventilator as the reference.

Importing this package registers every step below, and every public step
function is re-exported here.
"""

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
from .loading import detect_breaths, load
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
