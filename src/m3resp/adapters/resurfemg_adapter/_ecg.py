"""`ReSurfEMGAdapter` methods that find heartbeats (ECG peaks) in an EMG
recording and remove them, by gating or by wavelet denoising (ReSurfEMG).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ._shared import (
    _emg_optional_dependency_error,
    _require_1d_array,
    _require_index_array,
    _require_integer_valued_sample_frequency,
)


class _EcgMixin:
    def detect_ecg_peaks(
        self,
        signal: Any,
        *,
        sample_frequency: float,
        peak_fraction: float = 0.4,
        peak_width_samples: int | None = None,
        peak_distance_samples: int | None = None,
        bandpass_filter: bool = True,
        apply_bandpass_filter: bool | None = None,
    ) -> np.ndarray:
        """Detect ECG peak sample indices in `signal` (ECG or an ECG-contaminated EMG channel).

        Args:
            signal: ECG signals to detect the ECG peaks in.
            sample_frequency (float): Sampling rate of the EMG signals.
            peak_fraction (float): ECG peaks amplitude threshold relative to the
                specified fraction of the min-max values in the ECG signal.
            peak_width_samples (int, optional): ECG peaks width threshold in samples.
            peak_distance_samples (int, optional): Minimum time between ECG peaks in samples.
            bandpass_filter (bool): Bandpass filter the ecg_raw between 1-500 Hz before
                peak detection.
            apply_bandpass_filter (bool, optional): Whether to apply the bandpass filter.
                If None, the value of `bandpass_filter` is used.

        Returns:
            numpy.ndarray: ECG peak indices.
        """
        try:
            from resurfemg.preprocessing.ecg_removal import detect_ecg_peaks
        except ImportError as exc:
            raise _emg_optional_dependency_error() from exc

        array = _require_1d_array("signal", signal)
        fs = _require_integer_valued_sample_frequency(sample_frequency)
        bp_filter = (
            bool(bandpass_filter)
            if apply_bandpass_filter is None
            else bool(apply_bandpass_filter)
        )
        return np.asarray(
            detect_ecg_peaks(
                array,
                fs,
                peak_fraction=peak_fraction,
                peak_width_s=peak_width_samples,
                peak_distance=peak_distance_samples,
                bp_filter=bp_filter,
            ),
            dtype=int,
        )

    def gate_ecg(
        self,
        signal: Any,
        peak_indices: Any,
        *,
        gate_width_samples: int = 205,
        fill_method: int = 3,
    ) -> np.ndarray:
        """Gate (remove) ECG peaks from `signal` around `peak_indices`.

        Eliminate peaks (e.g. QRS) from the signal using gates of width
        `gate_width_samples`. The gate is filled by one of the following
        methods, selected by `fill_method`:

        - 0: Filled with zeros
        - 1: Interpolation samples before and after (default)
        - 2: Fill with average of prior segment if exists, otherwise fill with post segment
        - 3: Fill with running average of RMS

        Args:
            signal: Signal to process.
            peak_indices: List of individual peak index places to be gated.
            gate_width_samples (int): Width of the gate.
            fill_method (int): Filling method of gate.

        Returns:
            numpy.ndarray: The gated result.
        """
        try:
            from resurfemg.preprocessing.ecg_removal import gating
        except ImportError as exc:
            raise _emg_optional_dependency_error() from exc

        array = _require_1d_array("signal", signal)
        peaks = _require_index_array("peak_indices", peak_indices)
        if fill_method not in (0, 1, 2, 3):
            msg = f"fill_method must be one of 0, 1, 2, 3; got {fill_method!r}."
            raise ValueError(
                msg
            )
        if gate_width_samples <= 0:
            msg = f"gate_width_samples must be positive; got {gate_width_samples!r}."
            raise ValueError(
                msg
            )
        return np.asarray(
            gating(
                array,
                peaks,
                gate_width=gate_width_samples,
                method=fill_method,
            )
        )

    def wavelet_denoise_ecg(
        self,
        signal: Any,
        peak_indices: Any,
        *,
        sample_frequency: float,
        hard_thresholding: bool = True,
        levels: int = 4,
        wavelet_type: str = "db2",
        fixed_threshold: float = 4.5,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Remove ECG artifacts from `signal` via a-trous wavelet shrinkage.

        Args:
            signal: 1D raw EMG data.
            peak_indices: List of R-peak indices.
            sample_frequency (int): Sampling rate of emg_raw.
            hard_thresholding (bool): True for hard thresholding (default), False for soft.
            levels (int): Decomposition level (default: 4).
            wavelet_type (str): Wavelet type (default: "db2", see pywt.swt help).
            fixed_threshold (float): Fixed threshold multiplier for wavelet coefficients.

        Returns:
            tuple:
                - cleaned_signal (numpy.ndarray): Cleaned EMG signal.
                - decomposition (numpy.ndarray): Wavelet decomposition.
                - thresholds (numpy.ndarray): Threshold values.
                - gate_mask (numpy.ndarray): Gated signal based on R-peaks, where gate == 1.
        """

        try:
            from resurfemg.preprocessing.ecg_removal import wavelet_denoising
        except ImportError as exc:
            raise _emg_optional_dependency_error() from exc

        array = _require_1d_array("signal", signal)
        peaks = _require_index_array("peak_indices", peak_indices)
        fs = _require_integer_valued_sample_frequency(sample_frequency)
        if levels <= 0:
            msg = f"levels must be positive; got {levels!r}."
            raise ValueError(msg)
        cleaned, decomposition, thresholds, gate_mask = wavelet_denoising(
            array,
            peaks,
            fs,
            hard_thresholding=hard_thresholding,
            n=levels,
            wavelet_type=wavelet_type,
            fixed_threshold=fixed_threshold,
        )
        return (
            np.asarray(cleaned),
            np.asarray(decomposition),
            np.asarray(thresholds),
            np.asarray(gate_mask),
        )
