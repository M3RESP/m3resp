"""Array-in, array-out view of `m3resp.emg.processing`, for tests.

The EMG functions take `Signal`s, `Event`s, `BreathEvent`s and `IntervalData`
and return the same kinds of objects or `QualityFlag`s. The regression tests
compare them with ReSurfEMG, which works on bare arrays. `EMGArrayAPI` wraps
each function in the array signature and return shape of the old
`ReSurfEMG` class (and of `reference.resurfemg.ReSurfEMGAdapter`):

- arrays become `Signal`s, sample indices become `Event`s or `BreathEvent`s,
  per-breath arrays become `IntervalData`;
- flags become a boolean array of `passed`, and the secondary outputs are
  read from `captures`.

The helpers `signal`, `events`, `breaths`, `interval_data` and
`emg_recording` are also handy on their own.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from m3resp.data.event_data import IntervalData
from m3resp.data.events import BreathEvent, Event
from m3resp.data.quality import QualityFlag
from m3resp.data.signals import Signal
from m3resp.emg import processing as emg
from m3resp.emg.io.loaders import _file_data_from_payload
from m3resp.modalities.emg import EMGRecording


def signal(
    values: Any, sample_frequency: float, *, name: str = "emg", **kwargs: Any
) -> Signal:
    """A 1D `Signal` with a time axis from `sample_frequency`."""
    array = np.asarray(values, dtype=float)
    return Signal(
        values=array,
        time=np.arange(len(array)) / sample_frequency,
        sample_frequency=sample_frequency,
        name=name,
        modality=kwargs.pop("modality", "emg"),
        channel=kwargs.pop("channel", name),
        **kwargs,
    )


def emg_recording(
    array: Any,
    sample_frequency: float | None,
    *,
    labels: Sequence[str] | None = None,
    units: Sequence[str] | None = None,
    path: str | Path = "synthetic.npy",
) -> EMGRecording:
    """An `EMGRecording` from a channel-major array, as a reader would give it."""
    metadata: dict[str, Any] = {}
    if sample_frequency is not None:
        metadata["fs"] = sample_frequency
    if labels is not None:
        metadata["labels"] = list(labels)
    if units is not None:
        metadata["units"] = list(units)
    file_data = _file_data_from_payload(
        {"array": np.asarray(array), "metadata": metadata},
        path=Path(path),
        file_format="custom",
    )
    return EMGRecording.from_file_data(file_data)


def emg_array(recording: EMGRecording) -> np.ndarray:
    """The channels of an `EMGRecording`, one row per channel."""
    return np.vstack([s.values for s in recording.signals.values()])


def events(
    indices: Any, sample_frequency: float, *, modality: str = "emg"
) -> list[Event]:
    """One `Event` per sample index."""
    return [
        Event(
            name="ecg_peak",
            modality=modality,
            time=int(i) / sample_frequency,
            sample_index=int(i),
            sample_frequency=sample_frequency,
        )
        for i in np.asarray(indices, dtype=int)
    ]


def breaths(
    peaks: Any,
    sample_frequency: float,
    *,
    starts: Any = None,
    ends: Any = None,
    modality: str = "emg",
) -> list[BreathEvent]:
    """One `BreathEvent` per peak; without starts/ends they sit at the peak."""
    peak_array = np.asarray(peaks, dtype=int)
    start_array = peak_array if starts is None else np.asarray(starts, dtype=int)
    end_array = peak_array if ends is None else np.asarray(ends, dtype=int)
    fs = sample_frequency
    return [
        BreathEvent(
            modality=modality,
            start_time=int(s) / fs,
            end_time=int(e) / fs,
            extremum_time=int(p) / fs,
            start_index=int(s),
            end_index=int(e),
            extremum_index=int(p),
            sample_frequency=fs,
        )
        for s, p, e in zip(start_array, peak_array, end_array, strict=True)
    ]


def timed_breaths(times: Any, *, modality: str = "emg") -> list[BreathEvent]:
    """Point breaths at the given extremum times (seconds)."""
    return [
        BreathEvent(modality=modality, start_time=t, end_time=t, extremum_time=t)
        for t in np.asarray(times, dtype=float)
    ]


def interval_data(
    values: Any, intervals: Sequence[BreathEvent], *, name: str = "values"
) -> IntervalData:
    """`IntervalData` with one value per breath."""
    return IntervalData(
        name=name,
        modality="emg",
        intervals=list(intervals),
        values=np.asarray(values, dtype=float),
    )


def passed(flags: Sequence[QualityFlag]) -> np.ndarray:
    """The `passed` of each flag, as a boolean array."""
    return np.asarray([flag.passed for flag in flags], dtype=bool)


class EMGArrayAPI:
    """`m3resp.emg.processing` with the array signatures of the old `ReSurfEMG`."""

    # -- ECG ----------------------------------------------------------------

    def detect_ecg_peaks(
        self, signal_array: np.ndarray, *, sample_frequency: float, **kwargs: Any
    ) -> np.ndarray:
        peaks = emg.detect_ecg_peaks(signal(signal_array, sample_frequency), **kwargs)
        return np.asarray([p.sample_index for p in peaks], dtype=np.int64)

    def gate_ecg(
        self,
        signal_array: np.ndarray,
        peak_indices: Any,
        *,
        capture_mask: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> np.ndarray:
        fs = 2048
        gated = emg.gate_ecg(
            signal(signal_array, fs),
            events(peak_indices, fs),
            captures=capture_mask,
            **kwargs,
        )
        return np.asarray(gated.values)

    def wavelet_denoise_ecg(
        self,
        signal_array: np.ndarray,
        peak_indices: Any,
        *,
        sample_frequency: float,
        **kwargs: Any,
    ) -> tuple[np.ndarray, Any, np.ndarray, np.ndarray]:
        captures: dict[str, Any] = {}
        denoised = emg.wavelet_denoise_ecg(
            signal(signal_array, sample_frequency),
            events(peak_indices, sample_frequency),
            captures=captures,
            **kwargs,
        )
        return (
            np.asarray(denoised.values),
            captures["decomposition"],
            captures["thresholds"],
            captures["gate_bool_array"],
        )

    # -- baseline -----------------------------------------------------------

    def moving_baseline(self, envelope: np.ndarray, **kwargs: Any) -> np.ndarray:
        result = emg.moving_baseline(signal(envelope, 2048), **kwargs)
        return np.asarray(result.values)

    def slopesum_baseline(
        self, envelope: np.ndarray, *, sample_frequency: float, **kwargs: Any
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, pd.Series]:
        captures: dict[str, Any] = {}
        result = emg.slopesum_baseline(
            signal(envelope, sample_frequency),
            captures=captures,
            **kwargs,
        )
        moving = captures["moving_baseline"]
        moving = moving.values if isinstance(moving, Signal) else moving
        return (
            np.asarray(result.values),
            np.asarray(captures["running_mean"]),
            np.asarray(captures["running_std"]),
            pd.Series(moving),
        )

    # -- quality --------------------------------------------------------------

    def snr_pseudo(
        self,
        envelope: np.ndarray,
        peak_indices: Any,
        baseline: np.ndarray,
        *,
        sample_frequency: float,
    ) -> np.ndarray:
        # ReSurfEMG takes the noise over the peak +- 1 s; m3resp over the
        # breath, so the breaths here span exactly that window.
        fs = int(sample_frequency)
        n = len(envelope)
        peaks = np.asarray(peak_indices, dtype=int)
        starts = np.maximum(0, peaks - fs)
        ends = np.minimum(n, peaks + fs)
        result = emg.snr_pseudo(
            signal(envelope, fs),
            breaths(peaks, fs, starts=starts, ends=ends),
            signal(baseline, fs),
        )
        return np.asarray(result.values)

    def pocc_quality(
        self,
        pressure: np.ndarray,
        pocc_peak_indices: Any,
        pocc_end_indices: Any,
        pocc_time_products: Any,
        **kwargs: Any,
    ) -> tuple[np.ndarray, np.ndarray]:
        fs = 100
        occlusions = breaths(
            pocc_peak_indices, fs, starts=pocc_peak_indices, ends=pocc_end_indices
        )
        captures: dict[str, Any] = {}
        flags = emg.pocc_quality(
            signal(pressure, fs, modality="ventilator"),
            occlusions,
            interval_data(pocc_time_products, occlusions),
            captures=captures,
            **kwargs,
        )
        return passed(flags), np.asarray(captures["criteria_matrix"])

    def interpeak_distance(
        self, ecg_peak_indices: Any, emg_peak_indices: Any, **kwargs: Any
    ) -> bool:
        fs = 2048
        flag = emg.interpeak_distance(
            events(ecg_peak_indices, fs), breaths(emg_peak_indices, fs), **kwargs
        )
        return bool(flag.passed)

    def percentage_under_baseline(
        self,
        signal_array: np.ndarray,
        peak_indices: Any,
        start_indices: Any,
        end_indices: Any,
        baseline: np.ndarray,
        *,
        sample_frequency: float,
        aub_window_samples: int | None = None,
        reference_signal: np.ndarray | None = None,
        aub_threshold: float = 40.0,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        fs = sample_frequency
        kwargs: dict[str, Any] = {"aub_threshold": aub_threshold}
        if aub_window_samples is not None:
            kwargs["aub_window_seconds"] = aub_window_samples / fs
        if reference_signal is not None:
            kwargs["reference_signal"] = signal(reference_signal, fs)
        captures: dict[str, Any] = {}
        flags = emg.percentage_under_baseline(
            signal(signal_array, fs),
            breaths(peak_indices, fs, starts=start_indices, ends=end_indices),
            signal(baseline, fs),
            captures=captures,
            **kwargs,
        )
        if aub_window_samples is not None:
            assert captures["aub_window_samples"] == aub_window_samples
        return (
            passed(flags),
            np.asarray(captures["percentages_aub"]),
            np.asarray(captures["reference_values"]),
        )

    def detect_local_high_aub(self, aub_values: Any, **kwargs: Any) -> np.ndarray:
        values = np.asarray(aub_values, dtype=float)
        intervals = timed_breaths(np.arange(len(values), dtype=float))
        return passed(
            emg.detect_local_high_aub(interval_data(values, intervals), **kwargs)
        )

    def detect_extreme_time_products(
        self, time_products: Any, **kwargs: Any
    ) -> np.ndarray:
        values = np.asarray(time_products, dtype=float)
        intervals = timed_breaths(np.arange(len(values), dtype=float))
        return passed(
            emg.detect_extreme_time_products(interval_data(values, intervals), **kwargs)
        )

    def detect_non_consecutive_manoeuvres(
        self, ventilator_breath_indices: Any, manoeuvre_indices: Any
    ) -> np.ndarray:
        fs = 100
        return passed(
            emg.detect_non_consecutive_manoeuvres(
                breaths(ventilator_breath_indices, fs, modality="ventilator"),
                breaths(manoeuvre_indices, fs, modality="ventilator"),
            )
        )

    def evaluate_bell_curve_error(
        self,
        peak_indices: Any,
        start_indices: Any,
        end_indices: Any,
        signal_array: np.ndarray,
        time_products: Any,
        *,
        sample_frequency: float,
        bell_window_samples: int | None = None,
        bell_threshold: float = 40.0,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        fs = sample_frequency
        breath_list = breaths(peak_indices, fs, starts=start_indices, ends=end_indices)
        kwargs: dict[str, Any] = {"bell_threshold": bell_threshold}
        if bell_window_samples is not None:
            kwargs["bell_window_seconds"] = bell_window_samples / fs
        captures: dict[str, Any] = {}
        flags = emg.evaluate_bell_curve_error(
            signal(signal_array, fs),
            breath_list,
            interval_data(time_products, breath_list),
            captures=captures,
            **kwargs,
        )
        if bell_window_samples is not None:
            assert captures["bell_window_samples"] == bell_window_samples
        return (
            passed(flags),
            np.asarray(captures["bell_error"]),
            np.asarray(captures["percentage_bell_error"]),
            np.asarray(captures["y_nadir"]),
            np.asarray(captures["fitted_parameters"]),
        )

    def evaluate_event_timing(
        self, first_event_times: Any, second_event_times: Any, **kwargs: Any
    ) -> tuple[np.ndarray, np.ndarray]:
        flags = emg.evaluate_event_timing(
            timed_breaths(first_event_times),
            timed_breaths(second_event_times, modality="ventilator"),
            **kwargs,
        )
        return passed(flags), np.asarray([flag.value for flag in flags], dtype=float)

    def evaluate_respiratory_rates(
        self,
        emg_breath_indices: Any,
        recording_duration_seconds: float,
        ventilator_respiratory_rate: float,
        **kwargs: Any,
    ) -> tuple[float, bool]:
        flag = emg.evaluate_respiratory_rates(
            breaths(emg_breath_indices, 2048),
            recording_duration_seconds,
            ventilator_respiratory_rate,
            **kwargs,
        )
        return float(flag.value), bool(flag.passed)  # type: ignore[arg-type]
