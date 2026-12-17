"""Default EMG preprocessing and postprocessing functions for the ReSurfEMG workflow.

The original copyright and license notices are retained per Apache-2.0 §4.
Full attribution notice: see top-level NOTICE.md.
---------------------------------------------------------------------------
"""

from __future__ import annotations

import warnings
from dataclasses import replace
from typing import Any, Literal, Protocol

from m3resp.data.events import Event
from m3resp.data.signals import Signal
from m3resp.emg.processing.filters import bandpass_filter_emg, notch_filter_emg
from m3resp.processing.captures import capture_value
from m3resp.processing.windows import rolling_envelope

from .ecg import detect_ecg_peaks, gate_ecg, wavelet_denoise_ecg
from .shared import (
    _choose_ecg_channel,
    _choose_emg_channel,
    _derived_name,
    _input_signal_array,
    _require_integer_valued_sample_frequency,
    _signal_by_channel,
)

DEFAULT_HIGH_PASS_HZ = 20.0
DEFAULT_ENVELOPE_WINDOW_SECONDS = 0.25
DEFAULT_ENVELOPE_METHOD: Literal["rms", "arv", "median"] = "rms"
DEFAULT_ECG_REMOVAL_METHOD: Literal["gating", "wavelet"] = "gating"
DEFAULT_ECG_GATE_FILL_METHOD = 3
DEFAULT_NOTCH_QUALITY_FACTOR = 30.0


class _Recording(Protocol):
    """The parts of a loaded EMG recording that preprocessing reads."""

    @property
    def signals(self) -> dict[str, Signal]: ...


def emg_envelope(
    signal: Signal,
    *,
    window_seconds: float = 0.25,
    method: Literal["rms", "arv", "median"] = "rms",
    name: str | None = None,
    captures: dict[str, Any] | None = None,
) -> Signal:
    """Compute the envelope of an EMG trace over a moving window.

    RMS is the envelope used in the literature. ARV gives different values
    from RMS on real sEMG. The median envelope (median of the absolute
    signal) ignores short spikes such as heartbeat leftovers.

    Args:
        signal: The EMG signal to process.
        window_seconds: Window length in seconds, converted to at least
            one sample (rounded down).
        method: ``"rms"``, ``"arv"`` or ``"median"``.
        name: The name of the resulting signal, or None to use the input signal's name.
        captures: A dictionary to store captured values.

    Returns:
        Signal: The envelope signal, one value per sample, in the units of
            the trace.
    """
    array = _input_signal_array(signal)
    sample_frequency = _require_integer_valued_sample_frequency(signal.sample_frequency)
    window_length = max(1, int(window_seconds * sample_frequency))
    envelope = rolling_envelope(
        array,
        window_length=window_length,
        method=method,
    )
    capture_value(captures, "envelope_window_seconds", window_seconds)
    return replace(
        signal,
        values=envelope,
        name=signal.name if name is None else name,
        processing_state="processed",
        method="m3resp.emg.processing.emg_envelope",
    )


def _notch_max_frequency_hz(
    sample_frequency: float, max_frequency: float | None
) -> float:
    """Highest harmonic the notch filter removes, in Hz.

    None or zero gives the Nyquist frequency (half the sampling rate). A value
    above the Nyquist frequency is lowered to it, with a warning, because the
    filter removes no harmonics above it.
    """
    nyquist = sample_frequency / 2
    if not max_frequency:
        return nyquist
    if max_frequency > nyquist:
        warnings.warn(
            f"Notch filter max_frequency ({max_frequency} Hz) is above the "
            f"Nyquist frequency ({nyquist} Hz for a sampling rate of "
            f"{sample_frequency} Hz); harmonics are removed up to {nyquist} Hz.",
            UserWarning,
            stacklevel=3,
        )
        return nyquist
    return max_frequency


def preprocess_emg_recording(
    recording: _Recording,
    *,
    channel: str | int | None = None,
    ecg_channel: str | int | None = None,
    **options: Any,
) -> dict[str, Any]:
    """Pick the EMG and ECG channels of a recording and preprocess the EMG one.

    ``channel``/``ecg_channel`` are a channel label or a position in file
    order. None picks them as before: the one non-ECG channel for the EMG,
    the first channel labelled ECG/EKG (if any) for the ECG reference.
    """
    signals = recording.signals
    # The labels as written in the file: the keys may carry "_2" suffixes.
    labels = [signal.metadata.get("label") or key for key, signal in signals.items()]

    if channel is None:
        channel = _choose_emg_channel(len(signals), labels)
    if ecg_channel is None:
        ecg_candidates = _choose_ecg_channel(labels)
        ecg_channel = ecg_candidates[0] if ecg_candidates else None

    emg = _signal_by_channel(signals, channel)
    ecg = _signal_by_channel(signals, ecg_channel) if ecg_channel is not None else None
    return preprocess_emg(emg, ecg_reference=ecg, **options)


def preprocess_emg(
    emg: Signal,
    *,
    ecg_reference: Signal | None = None,
    ecg_peaks: list[Event] | None = None,
    high_pass_hz: float = DEFAULT_HIGH_PASS_HZ,
    low_pass_hz: float | None = None,
    compute_envelope: bool = True,
    envelope_window_seconds: float = DEFAULT_ENVELOPE_WINDOW_SECONDS,
    envelope_method: Literal["rms", "arv", "median"] = DEFAULT_ENVELOPE_METHOD,
    remove_ecg: bool = True,
    ecg_removal_method: Literal["gating", "wavelet"] = DEFAULT_ECG_REMOVAL_METHOD,
    ecg_gate_fill_method: int = DEFAULT_ECG_GATE_FILL_METHOD,
    notch_before_bandpass: bool = False,
    notch_base_frequency: float | None = None,
    notch_quality_factor: float = DEFAULT_NOTCH_QUALITY_FACTOR,
    notch_max_frequency: float | None = None,
    captures: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run a default EMG preprocessing pipeline and return a dictionary of results.

    Args:
        emg: the EMG signal to process
        ecg_reference: the ECG signal to use as a reference for ECG removal
        ecg_peaks: ECG R peaks to remove; skips ECG peak detection
        high_pass_hz: the high-pass cutoff frequency in Hz
        low_pass_hz: the low-pass cutoff frequency in Hz
        compute_envelope: whether to compute the envelope of the EMG signal
        envelope_window_seconds: the window size for computing the envelope in seconds
        envelope_method: the method to use for computing the envelope
        remove_ecg: whether to remove ECG from the signal
        ecg_removal_method: the method to use for ECG removal
        ecg_gate_fill_method: the method to use for filling gaps in the ECG gate
        notch_before_bandpass: whether to apply the notch filter before the band-pass filter
        notch_base_frequency: base frequency of the notch filter in Hz
        notch_quality_factor: quality factor of the notch filter
        notch_max_frequency: maximum frequency of the notch filter in Hz
        captures: a dictionary to store captured values; None uses a new
            one. Either way it is returned under "captures".

    Returns:
        dict[str, Any]: The processed EMG. Each trace has its own name, made
            from the channel of `emg` as the workflow steps make it:
            - "raw": `emg` itself
            - "filtered": the band-pass (and notch) filtered EMG,
                ``<channel>_bandpass_filtered``, or
                ``<channel>_notch_filtered`` when the notch filter runs last
            - "ecg_cleaned": the ECG-cleaned EMG, ``<channel>_ecg_gated`` or
                ``<channel>_ecg_wavelet_denoised`` (None if ECG removal is
                disabled)
            - "envelope": the envelope, ``<channel>_envelope`` (None if
                envelope computation is disabled)
            - "ecg_peaks": the ECG R peaks used for ECG removal, as `Event`s
                (None if ECG removal is disabled)
            - "captures": the in-between values of each step, keyed by step
                (``"bandpass"``, ``"ecg_peaks"``, ``"ecg_gating"``, ...), as
                the EIT preprocessing keeps its ``filter_captures`` and
                ``rate_captures``

    Without any additional arguments, the function applies the ReSurfEMG default
    preprocessing pipeline:
    -- band-pass filter (20-500 Hz)
    -- ecg peak detection and removal via gating
    -- RMS envelope computation

    # Preprocessing pipeline customization
    ## Filtering
    filtering is performed via 3rd order Butterworth filtering with
    customizable pass band:
    - ``high_pass_hz``: high-pass cutoff frequency in Hz (default: 20.0)
    - ``low_pass_hz``: low-pass cutoff frequency in Hz
        (default: min(fs / 2 * 0.95, 500))

    An optional harmonic notch filter can be applied to the band-passed signal,
    with customizable parameters:
    - ``notch_base_frequency``: base frequency of the notch filter in Hz
        (default: None)
    - ``notch_max_frequency``: maximum frequency of the notch filter in Hz
        (default: fs / 2)
    - ``notch_quality_factor``: quality factor of the notch filter
        (default: 30.0 if notch_base_frequency is not None, else None)
    - ``notch_before_bandpass``: whether to apply the notch filter before the
        band-pass filter
        (default: False if notch_base_frequency is not None, else None)

    ## ECG removal
    ECG removal is an optional step that is applied by default.
    - ``remove_ecg``: whether to remove ECG from the signal
        (default: True)
    - ``ecg_removal_method``: method for ECG removal, either "gating" or "wavelet"
        (default: "gating")
    - ``ecg_channel``: index of the ECG reference channel (default: a channel
        labelled ECG/EKG, else the raw EMG itself)
    - ``ecg_peaks``: R peaks to remove; skips ECG peak detection
        (default: None)
    - ``ecg_gate_fill_method``: method for filling gated ECG segments:
        - 0: fill with zeros
        - 1: fill with linear interpolation
        - 2: fill with the average of the surrounding signal segments
        - 3: fill with the running average of the RMS (default)

    ## Envelope computation
    The envelope is computed by default, but can be disabled
    - ``compute_envelope``: whether to compute the envelope
        (default: True)
    - ``envelope_method``: method for envelope computation, either "rms" or "arv"
        (default: "rms")
    - ``envelope_window_seconds``: window length for envelope computation in seconds
        (default: 0.25)

    # Additional information
    The band-pass defaults to 20-500 Hz, the range respiratory-sEMG
    literature specifies. The high-pass is deliberately *not* set low
    enough to double as ECG suppression: removing ECG is the job of a
    dedicated gating step (``emg.ecg_gating``, which the ``"emg"`` preset
    runs by default), because a high-pass steep enough to attenuate the
    QRS complex still leaves its higher-frequency content inside the pass
    band.

    ``notch_base_frequency`` opts into harmonic notch filtering (e.g.
    ``50.0`` for mains hum, or a co-recorded EIT device's frame rate, which
    injects a harmonic comb into the sEMG whenever the EIT device is
    running simultaneously). It is applied to the band-passed signal, after
    ``emg_bandpass_butter`` and before the envelope is computed, so a
    narrow high-pass alone (which only removes the fundamental) doesn't
    leave higher harmonics inside the pass band untouched.

    ``envelope_method`` selects the envelope computed on the band-passed
    signal - ``"rms"`` (default) or ``"arv"``. RMS is what the literature
    specifies; ARV is kept as an explicit opt-in because it is not an RMS
    equivalent on real bursty sEMG. The choice is recorded in the returned
    ``"filter"`` mapping so a later envelope recomputation (e.g. after ECG
    gating) reuses the same method rather than silently switching.
    """

    def _step(captures: dict[str, Any] | None, name: str) -> dict[str, Any] | None:
        """The sub-dict for one step, or None when nothing is captured."""
        return None if captures is None else captures.setdefault(name, {})

    # Always kept, as the EIT preprocessing keeps its captures.
    captures = {} if captures is None else captures
    fs = _require_integer_valued_sample_frequency(emg.sample_frequency)
    if low_pass_hz is None:
        low_pass_hz = min(fs / 2 * 0.95, 500)
    notch_max_frequency = _notch_max_frequency_hz(fs, notch_max_frequency)

    def notch(signal: Signal) -> Signal:
        if notch_base_frequency is None:
            return signal
        return notch_filter_emg(
            signal,
            base_frequency=notch_base_frequency,
            max_frequency=notch_max_frequency,
            quality_factor=notch_quality_factor,
            name=_derived_name(emg, "notch_filtered"),
        )

    filtered = emg
    if notch_base_frequency is not None and notch_before_bandpass:
        filtered = notch(filtered)
    filtered = bandpass_filter_emg(
        filtered,
        high_pass_hz=high_pass_hz,
        low_pass_hz=low_pass_hz,
        name=_derived_name(emg, "bandpass_filtered"),
        captures=_step(captures, "bandpass"),
    )
    if notch_base_frequency is not None and not notch_before_bandpass:
        filtered = notch(filtered)

    ecg_cleaned: Signal | None = None
    peaks: list[Event] | None = None
    if remove_ecg:
        if ecg_peaks is not None:
            peaks = ecg_peaks
        else:
            # Without an ECG channel, find the heartbeats in the raw EMG, as
            # the example workflows do: the detector band-passes it at
            # 1-500 Hz itself. The 20 Hz high-passed EMG has lost the slow
            # part of the QRS, and its EMG bursts and T waves pass the peak
            # threshold too (about 4x as many peaks as heartbeats).
            reference = ecg_reference if ecg_reference is not None else emg
            peaks = detect_ecg_peaks(reference, captures=_step(captures, "ecg_peaks"))
        match ecg_removal_method:
            case "gating":
                ecg_cleaned = gate_ecg(
                    filtered,
                    peaks,
                    fill_method=ecg_gate_fill_method,
                    captures=_step(captures, "ecg_gating"),
                )
                ecg_cleaned = replace(ecg_cleaned, name=_derived_name(emg, "ecg_gated"))
            case "wavelet":
                ecg_cleaned = wavelet_denoise_ecg(
                    filtered, peaks, captures=_step(captures, "ecg_wavelet")
                )
                ecg_cleaned = replace(
                    ecg_cleaned, name=_derived_name(emg, "ecg_wavelet_denoised")
                )
            case _:
                msg = (
                    f"Unknown ECG removal method {ecg_removal_method!r}; "
                    "choose 'gating' or 'wavelet'."
                )
                raise ValueError(msg)

    envelope = None
    if compute_envelope:
        envelope = emg_envelope(
            ecg_cleaned if ecg_cleaned is not None else filtered,
            window_seconds=envelope_window_seconds,
            method=envelope_method,
            name=_derived_name(emg, "envelope"),
            captures=captures,
        )

    return {
        "raw": emg,
        "filtered": filtered,
        "ecg_cleaned": ecg_cleaned,
        "envelope": envelope,
        "ecg_peaks": peaks,
        "captures": captures,
    }
