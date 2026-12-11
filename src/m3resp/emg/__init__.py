"""M3resp-native EMG module: file reading and processing.

Every public function of `m3resp.emg.io` and `m3resp.emg.processing` is
available here, e.g. ``from m3resp.emg import read_emg_file, detect_breaths``.

The names are loaded on first use (PEP 562): `m3resp.modalities.emg` imports
`m3resp.emg.io` while `m3resp.core.session` imports `m3resp.emg.processing`,
so importing both here eagerly would be circular.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

_IO_NAMES = frozenset({"EMGFileData", "load", "read_emg_file", "register_loader"})

if TYPE_CHECKING:
    from .io import EMGFileData, load, read_emg_file, register_loader
    from .processing import (
        BOUNDARY_METHODS,
        EMGPostprocessResult,
        amplitude,
        area_under_baseline,
        bandpass_filter_emg,
        bell_curve,
        detect_breath_boundaries,
        detect_breaths,
        detect_ecg_peaks,
        detect_extreme_time_products,
        detect_local_high_aub,
        detect_non_consecutive_manoeuvres,
        emg_envelope,
        evaluate_bell_curve_error,
        evaluate_event_timing,
        evaluate_respiratory_rates,
        gate_ecg,
        interpeak_distance,
        moving_baseline,
        notch_filter_emg,
        pair_breaths_by_time,
        peak_indices_from_events,
        percentage_under_baseline,
        pocc_quality,
        postprocess_emg,
        preprocess_emg,
        preprocess_emg_recording,
        pseudo_slope,
        respiratory_rate,
        slopesum_baseline,
        snr_pseudo,
        time_product,
        time_to_peak,
        unpaired_breaths_flag,
        wavelet_denoise_ecg,
    )

__all__ = [
    "BOUNDARY_METHODS",
    "EMGFileData",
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
    "load",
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
    "read_emg_file",
    "register_loader",
    "respiratory_rate",
    "slopesum_baseline",
    "snr_pseudo",
    "time_product",
    "time_to_peak",
    "unpaired_breaths_flag",
    "wavelet_denoise_ecg",
]


def __getattr__(name: str) -> Any:
    if name not in __all__:
        msg = f"module {__name__!r} has no attribute {name!r}"
        raise AttributeError(msg)
    module = importlib.import_module(
        ".io" if name in _IO_NAMES else ".processing", __name__
    )
    value = getattr(module, name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
