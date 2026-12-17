"""Registered EMG preprocessing steps: channel, notch filter, band-pass filter, envelope.

Each step takes an EMG trace as a ``Signal`` and returns a new ``Signal``.
The usual order is

    emg.select_channel -> emg.bandpass_filter -> [emg.notch_filter]
    -> ECG removal (emg.ecg_detect_peaks + emg.ecg_gating or
       emg.ecg_wavelet_denoising) -> emg.envelope

``emg.preprocess`` runs channel selection and both filters in one step. The
notch filter reads and replaces ``filtered_emg``, so by default it runs after
the band-pass filter; to run it before, connect ``raw_emg`` to it and its
output to the band-pass filter with ``in:`` and ``out:``.

Each step also adds its trace to ``session.signals`` and keeps
``session.processed["emg"]`` up to date (the keys of
`M3Session.preprocess_emg`), so the session summary and the export see the
results.
"""

from __future__ import annotations

from typing import Any, cast

import m3resp.emg.processing as emg_processing
from m3resp.core.session import M3Session
from m3resp.data import Signal
from m3resp.emg.processing.preprocess import (
    DEFAULT_ENVELOPE_METHOD,
    DEFAULT_ENVELOPE_WINDOW_SECONDS,
    DEFAULT_HIGH_PASS_HZ,
    DEFAULT_NOTCH_QUALITY_FACTOR,
    _notch_max_frequency_hz,
)
from m3resp.emg.processing.shared import (
    _choose_emg_channel,
    _derived_name,
    _require_integer_valued_sample_frequency,
    _signal_by_channel,
)
from m3resp.processing.windows import ENVELOPE_METHODS, EnvelopeMethod
from m3resp.workflows.registry import StepArtifact, StepParameter, register_step

from ._shared import (
    _SESSION_ARTIFACT,
    EMG_SIGNAL,
    _as_optional_signal,
    _as_signal,
    _require_positive,
    _step_provenance,
    _store_signal,
    _update_processed_emg,
    _with_provenance,
)

_CHANNEL_PARAMETER = StepParameter(
    name="channel",
    value_type="integer",
    required=False,
    default=None,
    minimum=0,
    description=(
        "Zero-based channel index. Left unset, the channel is chosen "
        "from the channel labels, leaving out ECG/EKG channels."
    ),
)


def _select_channel_signal(session: M3Session, channel: int | str | None) -> Signal:
    """The raw Signal of one channel of the loaded EMG recording."""

    recording = session._require_raw("emg")
    signals = recording.signals
    if channel is None:
        labels = [
            signal.metadata.get("label") or key for key, signal in signals.items()
        ]
        channel = _choose_emg_channel(len(signals), labels)
    return _signal_by_channel(signals, channel)


@register_step(
    "emg.select_channel",
    reads={"session": "session"},
    writes=("raw_emg",),
    summary="Choose the EMG channel to analyse.",
    description="Take the raw Signal of one channel of the loaded EMG recording. The filter steps work on it.",
    category="preprocessing",
    modality="emg",
    session_reads=("session.raw.emg",),
    session_writes=("session.processed.emg",),
    alternatives=("emg.preprocess",),
    input_artifacts=(_SESSION_ARTIFACT,),
    parameters=(_CHANNEL_PARAMETER,),
    output_artifacts=(
        StepArtifact(
            name="raw_emg",
            artifact_type=EMG_SIGNAL,
            description="The raw Signal of the chosen channel.",
        ),
    ),
    record=True,
)
def select_channel(
    session: M3Session, *, channel: int | str | None = None
) -> dict[str, Any]:
    """Take the raw Signal of one channel of the loaded recording.

    Args:
        session (M3Session): Session holding the loaded EMG recording.
        channel (int | str | None): Zero-based channel index or channel name;
            None chooses it from the labels.

    Returns:
        dict[str, Any]: ``raw_emg``, the raw ``Signal`` of the channel.

    Raises:
        MissingModalityDataError: If no EMG recording is loaded.
        UnresolvedChannelError: If there is no such channel, or channel is
            None and the labels do not point to one EMG channel.
    """

    raw = _select_channel_signal(session, channel)
    _update_processed_emg(session, raw=raw)
    return {
        "raw_emg": raw,
        "_provenance": _step_provenance(
            source_function="m3resp.emg.processing.shared._choose_emg_channel",
            implementation="m3resp.emg.processing.shared",
            operation="emg.select_channel",
            parameters={"requested_channel": channel, "channel": raw.channel},
        ),
    }


@register_step(
    "emg.notch_filter",
    reads={"signal": "filtered_emg", "session": "session"},
    writes=("filtered_emg",),
    replaces=("filtered_emg",),
    summary="Remove a frequency and its harmonics from the EMG.",
    description=(
        "Notch-filter the EMG at a base frequency and its harmonics "
        "(m3resp.emg.processing.notch_filter_emg), for mains hum (e.g. 50 Hz) "
        "or the comb an EIT device adds at its frame rate. Reads and replaces "
        "'filtered_emg', so it runs after the band-pass filter; connect "
        "'raw_emg' with 'in:' to run it before."
    ),
    category="preprocessing",
    modality="emg",
    session_writes=("session.processed.emg", "session.signals"),
    input_artifacts=(
        StepArtifact(
            name="signal",
            artifact_type=EMG_SIGNAL,
            default_context_key="filtered_emg",
            description="EMG trace to filter: the band-passed trace, or the raw channel.",
        ),
        _SESSION_ARTIFACT,
    ),
    parameters=(
        StepParameter(
            name="base_frequency",
            value_type="number",
            required=True,
            unit="Hz",
            minimum=0,
            description="Lowest frequency to remove, e.g. 50 for mains hum.",
        ),
        StepParameter(
            name="max_frequency",
            value_type="number",
            required=False,
            default=None,
            unit="Hz",
            minimum=0,
            description="Highest harmonic to remove. Left unset, harmonics up to the Nyquist frequency are removed. A value above the Nyquist frequency is lowered to it, with a warning.",
        ),
        StepParameter(
            name="quality_factor",
            value_type="number",
            required=False,
            default=DEFAULT_NOTCH_QUALITY_FACTOR,
            minimum=0,
            description="Quality factor of each notch; higher is narrower.",
            advanced=True,
        ),
    ),
    output_artifacts=(
        StepArtifact(
            name="filtered_emg",
            artifact_type=EMG_SIGNAL,
            description="The notch-filtered EMG as a Signal.",
        ),
    ),
    record=True,
)
def notch_filter(
    signal: Any,
    *,
    session: M3Session,
    base_frequency: float,
    max_frequency: float | None = None,
    quality_factor: float = DEFAULT_NOTCH_QUALITY_FACTOR,
) -> dict[str, Any]:
    """Notch-filter the EMG at a base frequency and its harmonics.

    Args:
        signal (Any): The EMG trace, a ``Signal``.
        session (M3Session): Session that receives the filtered Signal.
        base_frequency (float): Lowest frequency to remove, in Hz.
        max_frequency (float | None): Highest harmonic to remove, in Hz; None
            uses the Nyquist frequency. A value above it is lowered to it,
            with a warning.
        quality_factor (float): Quality factor of each notch.

    Returns:
        dict[str, Any]: ``filtered_emg``, the filtered ``Signal``, named
            ``"<channel>_notch_filtered"``.

    Raises:
        TypeError: If ``signal`` is not a ``Signal``.
        ValueError: If a frequency or the quality factor is not above 0.
    """

    step = "emg.notch_filter"
    trace = _as_signal(signal, name="signal", step=step)
    _require_positive("base_frequency", base_frequency, step=step)
    if max_frequency is not None:
        _require_positive("max_frequency", max_frequency, step=step)
    _require_positive("quality_factor", quality_factor, step=step)
    fs = _require_integer_valued_sample_frequency(trace.sample_frequency)
    effective_max_frequency = _notch_max_frequency_hz(fs, max_frequency)
    provenance = _step_provenance(
        source_function="m3resp.emg.processing.notch_filter_emg",
        implementation="m3resp.emg.processing.filters",
        operation=step,
        parameters={
            "source": trace.name,
            "base_frequency": base_frequency,
            "max_frequency": effective_max_frequency,
            "quality_factor": quality_factor,
        },
    )
    filtered = _with_provenance(
        emg_processing.notch_filter_emg(
            trace,
            base_frequency=base_frequency,
            max_frequency=effective_max_frequency,
            quality_factor=quality_factor,
            name=_derived_name(trace, "notch_filtered"),
        ),
        provenance,
    )
    _store_signal(session, filtered)
    _update_processed_emg(session, filtered=filtered)
    return {"filtered_emg": filtered, "_provenance": provenance}


@register_step(
    "emg.bandpass_filter",
    reads={"signal": "raw_emg", "session": "session"},
    writes=("filtered_emg",),
    summary="Band-pass filter the EMG.",
    description="Band-pass filter the EMG with a Butterworth filter (m3resp.emg.processing.bandpass_filter_emg; 20-500 Hz by default, the range used in respiratory-sEMG literature).",
    category="preprocessing",
    modality="emg",
    session_writes=("session.processed.emg", "session.signals"),
    input_artifacts=(
        StepArtifact(
            name="signal",
            artifact_type=EMG_SIGNAL,
            default_context_key="raw_emg",
            description="EMG trace to filter: the raw channel, or a notch-filtered one.",
        ),
        _SESSION_ARTIFACT,
    ),
    parameters=(
        StepParameter(
            name="high_pass_hz",
            value_type="number",
            required=False,
            default=DEFAULT_HIGH_PASS_HZ,
            unit="Hz",
            minimum=0,
            description="Lower cutoff frequency.",
        ),
        StepParameter(
            name="low_pass_hz",
            value_type="number",
            required=False,
            default=None,
            unit="Hz",
            minimum=0,
            description="Upper cutoff frequency. Left unset: 500 Hz, or 95 % of the Nyquist frequency if that is lower.",
        ),
    ),
    output_artifacts=(
        StepArtifact(
            name="filtered_emg",
            artifact_type=EMG_SIGNAL,
            description="The band-passed EMG as a Signal.",
        ),
    ),
    record=True,
)
def bandpass_filter(
    signal: Any,
    *,
    session: M3Session,
    high_pass_hz: float = DEFAULT_HIGH_PASS_HZ,
    low_pass_hz: float | None = None,
) -> dict[str, Any]:
    """Band-pass filter the EMG.

    Args:
        signal (Any): The EMG trace, a ``Signal``.
        session (M3Session): Session that receives the filtered Signal.
        high_pass_hz (float): Lower cutoff in Hz.
        low_pass_hz (float | None): Upper cutoff in Hz; None uses the smaller
            of 500 Hz and 95 % of the Nyquist frequency.

    Returns:
        dict[str, Any]: ``filtered_emg``, the filtered ``Signal``, named
            ``"<channel>_bandpass_filtered"``.

    Raises:
        TypeError: If ``signal`` is not a ``Signal``.
        ValueError: If a cutoff is not above 0, or the lower cutoff is not
            below the upper one.
    """

    step = "emg.bandpass_filter"
    trace = _as_signal(signal, name="signal", step=step)
    captures: dict[str, Any] = {}
    _require_positive("high_pass_hz", high_pass_hz, step=step)
    if low_pass_hz is not None:
        _require_positive("low_pass_hz", low_pass_hz, step=step)
        if high_pass_hz >= low_pass_hz:
            msg = (
                f"{step}: high_pass_hz ({high_pass_hz}) must be below "
                f"low_pass_hz ({low_pass_hz})."
            )
            raise ValueError(msg)
    filtered = emg_processing.bandpass_filter_emg(
        trace,
        high_pass_hz=high_pass_hz,
        low_pass_hz=low_pass_hz,
        name=_derived_name(trace, "bandpass_filtered"),
        captures=captures,
    )
    provenance = _step_provenance(
        source_function="m3resp.emg.processing.bandpass_filter_emg",
        implementation="m3resp.emg.processing.filters",
        operation=step,
        parameters={
            "source": trace.name,
            "high_pass_hz": high_pass_hz,
            "low_pass_hz": captures.get("low_pass_hz", low_pass_hz),
        },
    )
    filtered = _with_provenance(filtered, provenance)
    _store_signal(session, filtered)
    _update_processed_emg(session, filtered=filtered)
    return {"filtered_emg": filtered, "_provenance": provenance}


@register_step(
    "emg.envelope",
    reads={
        "ecg_cleaned": "ecg_cleaned_emg",
        "filtered": "filtered_emg",
        "session": "session",
    },
    optional_reads=("ecg_cleaned", "filtered"),
    one_of_reads=(("ecg_cleaned", "filtered"),),
    writes=("emg_envelope",),
    summary="Compute the EMG envelope.",
    description="Compute the EMG envelope over a moving window (RMS, ARV or median of the absolute signal; m3resp.emg.processing.emg_envelope). Works on the ECG-cleaned trace when ECG removal has run, else on the filtered trace. Baselines, breath detection and per-breath values read this envelope.",
    category="preprocessing",
    modality="emg",
    session_writes=("session.processed.emg", "session.signals"),
    input_artifacts=(
        StepArtifact(
            name="ecg_cleaned",
            artifact_type=EMG_SIGNAL,
            required=False,
            default_context_key="ecg_cleaned_emg",
            description="ECG-cleaned EMG from 'emg.ecg_gating' or 'emg.ecg_wavelet_denoising'. Used when present.",
        ),
        StepArtifact(
            name="filtered",
            artifact_type=EMG_SIGNAL,
            required=False,
            default_context_key="filtered_emg",
            description="Filtered EMG, used when there is no ECG-cleaned trace.",
        ),
        _SESSION_ARTIFACT,
    ),
    parameters=(
        StepParameter(
            name="window_seconds",
            value_type="number",
            required=False,
            default=DEFAULT_ENVELOPE_WINDOW_SECONDS,
            unit="s",
            minimum=0,
            description="Window length, converted to at least one sample (rounded down).",
        ),
        StepParameter(
            name="method",
            value_type="choice",
            required=False,
            default=DEFAULT_ENVELOPE_METHOD,
            choices=ENVELOPE_METHODS,
            description=(
                "rms (root mean square, the usual sEMG envelope), arv (average "
                "rectified value) or median (median of the absolute signal, "
                "which ignores short spikes such as heartbeat leftovers)."
            ),
        ),
    ),
    output_artifacts=(
        StepArtifact(
            name="emg_envelope",
            artifact_type=EMG_SIGNAL,
            description="The envelope as a Signal, one value per sample, in the units of the trace.",
        ),
    ),
    record=True,
)
def envelope(
    session: M3Session,
    ecg_cleaned: Any = None,
    *,
    filtered: Any = None,
    window_seconds: float = DEFAULT_ENVELOPE_WINDOW_SECONDS,
    method: str = DEFAULT_ENVELOPE_METHOD,
) -> dict[str, Any]:
    """Compute the EMG envelope.

    Args:
        session (M3Session): Session that receives the envelope.
        ecg_cleaned (Any): The ECG-cleaned trace, a ``Signal``; used when
            given.
        filtered (Any): The filtered trace, a ``Signal``; used when there is
            no ECG-cleaned trace.
        window_seconds (float): Window length in seconds.
        method (str): ``"rms"``, ``"arv"`` or ``"median"``.

    Returns:
        dict[str, Any]: ``emg_envelope``, the envelope ``Signal``, named
            ``"<channel>_envelope"``.

    Raises:
        TypeError: If a trace is not a ``Signal``.
        ValueError: If neither trace is given, the window is not above 0, or
            the method is unknown.
    """

    step = "emg.envelope"
    trace = _as_optional_signal(ecg_cleaned, name="ecg_cleaned", step=step)
    if trace is None:
        trace = _as_optional_signal(filtered, name="filtered", step=step)
    if trace is None:
        msg = f"{step} needs the ECG-cleaned or the filtered EMG."
        raise ValueError(msg)
    _require_positive("window_seconds", window_seconds, step=step)
    if method not in ENVELOPE_METHODS:
        msg = f"{step}: method must be one of {ENVELOPE_METHODS}; got {method!r}."
        raise ValueError(msg)
    captures: dict[str, Any] = {}
    result = emg_processing.emg_envelope(
        trace,
        window_seconds=window_seconds,
        method=cast(EnvelopeMethod, method),  # checked above
        name=_derived_name(trace, "envelope"),
        captures=captures,
    )
    fs = _require_integer_valued_sample_frequency(trace.sample_frequency)
    provenance = _step_provenance(
        source_function="m3resp.emg.processing.emg_envelope",
        implementation="m3resp.emg.processing.preprocess",
        operation=step,
        parameters={
            "source": trace.name,
            "window_seconds": window_seconds,
            "method": method,
            "window_samples": max(1, int(window_seconds * fs)),
        },
    )
    result = _with_provenance(result, provenance)
    _store_signal(session, result)
    _update_processed_emg(session, envelope=result)
    return {"emg_envelope": result, "_provenance": provenance}


_ENVELOPE_SETTINGS = ("envelope_window_seconds", "envelope_method", "compute_envelope")


@register_step(
    "emg.preprocess",
    reads={"session": "session"},
    writes=("raw_emg", "filtered_emg"),
    summary="Choose the EMG channel and filter it.",
    description=(
        "Run emg.select_channel, emg.bandpass_filter and emg.notch_filter "
        "(when a notch frequency is set) in one step, through "
        "M3Session.preprocess_emg. ECG removal and the envelope are separate "
        "steps."
    ),
    category="preprocessing",
    modality="emg",
    session_reads=("session.raw.emg",),
    session_writes=("session.processed.emg", "session.signals"),
    alternatives=("emg.select_channel",),
    input_artifacts=(_SESSION_ARTIFACT,),
    parameters=(
        _CHANNEL_PARAMETER,
        StepParameter(
            name="high_pass_hz",
            value_type="number",
            required=False,
            default=DEFAULT_HIGH_PASS_HZ,
            unit="Hz",
            minimum=0,
            description="Band-pass lower cutoff frequency.",
        ),
        StepParameter(
            name="low_pass_hz",
            value_type="number",
            required=False,
            default=None,
            unit="Hz",
            minimum=0,
            description="Band-pass upper cutoff frequency. Left unset: 500 Hz, or 95 % of the Nyquist frequency if that is lower.",
        ),
        StepParameter(
            name="notch_base_frequency",
            value_type="number",
            required=False,
            default=None,
            unit="Hz",
            minimum=0,
            description="Lowest frequency the notch filter removes, with its harmonics (e.g. 50 for mains hum). Left unset, no notch filter is applied.",
        ),
        StepParameter(
            name="notch_max_frequency",
            value_type="number",
            required=False,
            default=None,
            unit="Hz",
            minimum=0,
            description="Highest harmonic the notch filter removes. Left unset: the Nyquist frequency. A value above the Nyquist frequency is lowered to it, with a warning.",
            advanced=True,
        ),
        StepParameter(
            name="notch_quality_factor",
            value_type="number",
            required=False,
            default=DEFAULT_NOTCH_QUALITY_FACTOR,
            minimum=0,
            description="Quality factor of each notch; higher is narrower.",
            advanced=True,
        ),
        StepParameter(
            name="notch_before_bandpass",
            value_type="boolean",
            required=False,
            default=False,
            description="Apply the notch filter before the band-pass filter; otherwise after it.",
            advanced=True,
        ),
        StepParameter(
            name="variant",
            value_type="string",
            required=False,
            default=None,
            description="Store this preprocessing under a named variant instead of the default slot.",
            advanced=True,
        ),
    ),
    output_artifacts=(
        StepArtifact(
            name="raw_emg",
            artifact_type=EMG_SIGNAL,
            description="The raw Signal of the chosen channel.",
        ),
        StepArtifact(
            name="filtered_emg",
            artifact_type=EMG_SIGNAL,
            description="The filtered EMG as a Signal.",
        ),
    ),
)
def preprocess(
    session: M3Session,
    *,
    channel: int | str | None = None,
    high_pass_hz: float = DEFAULT_HIGH_PASS_HZ,
    low_pass_hz: float | None = None,
    notch_base_frequency: float | None = None,
    notch_max_frequency: float | None = None,
    notch_quality_factor: float = DEFAULT_NOTCH_QUALITY_FACTOR,
    notch_before_bandpass: bool = False,
    variant: str | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """Choose the EMG channel and filter it, through `M3Session.preprocess_emg`.

    Args:
        session (M3Session): Session holding the loaded EMG recording.
        channel (int | str | None): Zero-based channel index or channel
            name; None chooses it from the labels.
        high_pass_hz (float): Band-pass lower cutoff in Hz.
        low_pass_hz (float | None): Band-pass upper cutoff in Hz; None uses
            the smaller of 500 Hz and 95 % of the Nyquist frequency.
        notch_base_frequency (float | None): Notch frequency in Hz (with its
            harmonics); None applies no notch filter.
        notch_max_frequency (float | None): Highest harmonic notched, in Hz;
            None uses the Nyquist frequency.
        notch_quality_factor (float): Quality factor of each notch.
        notch_before_bandpass (bool): Notch before the band-pass filter when
            True.
        variant (str | None): Name to store the result under; None is the
            default slot.
        **kwargs (Any): Other keyword arguments for
            `M3Session.preprocess_emg`.

    Returns:
        dict[str, Any]: ``raw_emg`` and ``filtered_emg``, both ``Signal``s.

    Raises:
        ValueError: If envelope settings are given; they belong to
            ``emg.envelope``.
    """

    envelope_settings = sorted(set(_ENVELOPE_SETTINGS) & kwargs.keys())
    if envelope_settings:
        msg = (
            f"emg.preprocess: {', '.join(envelope_settings)} belong to the "
            "'emg.envelope' step, which computes the envelope after ECG "
            "removal. Set them there."
        )
        raise ValueError(msg)
    result = session.preprocess_emg(
        variant=variant,
        channel=channel,
        high_pass_hz=high_pass_hz,
        low_pass_hz=low_pass_hz,
        notch_base_frequency=notch_base_frequency,
        notch_max_frequency=notch_max_frequency,
        notch_quality_factor=notch_quality_factor,
        notch_before_bandpass=notch_before_bandpass,
        compute_envelope=False,
        remove_ecg=False,
        **kwargs,
    )
    return {"raw_emg": result["raw"], "filtered_emg": result["filtered"]}
