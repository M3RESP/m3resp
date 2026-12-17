"""M3resp-native EMG processing module."""

from __future__ import annotations

from .baseline import moving_baseline, slopesum_baseline
from .breath_detection import BOUNDARY_METHODS, detect_breath_boundaries, detect_breaths
from .ecg import detect_ecg_peaks, gate_ecg, wavelet_denoise_ecg
from .features import (
    amplitude,
    area_under_baseline,
    pseudo_slope,
    respiratory_rate,
    time_product,
    time_to_peak,
)
from .filters import bandpass_filter_emg, notch_filter_emg
from .postprocess import EMGPostprocessResult, postprocess_emg
from .preprocess import emg_envelope, preprocess_emg, preprocess_emg_recording
from .quality import (
    bell_curve,
    detect_extreme_time_products,
    detect_local_high_aub,
    detect_non_consecutive_manoeuvres,
    evaluate_bell_curve_error,
    evaluate_event_timing,
    evaluate_respiratory_rates,
    interpeak_distance,
    pair_breaths_by_time,
    percentage_under_baseline,
    pocc_quality,
    snr_pseudo,
    unpaired_breaths_flag,
)
from .shared import peak_indices_from_events

__all__ = [
    "BOUNDARY_METHODS",
    "EMGPostprocessResult",
    "amplitude",
    "area_under_baseline",
    "bandpass_filter_emg",
    "bell_curve",
    "detect_breath_boundaries",
    "detect_breaths",
    "detect_ecg_peaks",
    "detect_extreme_time_products",
    "detect_local_high_aub",
    "detect_non_consecutive_manoeuvres",
    "emg_envelope",
    "evaluate_bell_curve_error",
    "evaluate_event_timing",
    "evaluate_respiratory_rates",
    "gate_ecg",
    "interpeak_distance",
    "moving_baseline",
    "notch_filter_emg",
    "pair_breaths_by_time",
    "peak_indices_from_events",
    "percentage_under_baseline",
    "pocc_quality",
    "postprocess_emg",
    "preprocess_emg",
    "preprocess_emg_recording",
    "pseudo_slope",
    "respiratory_rate",
    "slopesum_baseline",
    "snr_pseudo",
    "time_product",
    "time_to_peak",
    "unpaired_breaths_flag",
    "wavelet_denoise_ecg",
]
