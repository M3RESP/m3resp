"""Registered ECG-peak-detection workflow step (for the ECG removal steps)."""

from __future__ import annotations

from typing import Any

import m3resp.emg.processing as emg_processing
from m3resp.core.session import M3Session
from m3resp.data import Signal
from m3resp.emg.processing.shared import (
    _require_integer_valued_sample_frequency,
    _signal_by_channel,
)
from m3resp.workflows.registry import StepArtifact, StepParameter, register_step

from ._shared import (
    _SESSION_ARTIFACT,
    EMG_SIGNAL,
    _as_optional_signal,
    _require_positive,
    _step_provenance,
    _update_processed_emg,
)


def _ecg_source(
    session: M3Session, signal: Any, ecg_channel: int | str | None
) -> Signal:
    """The trace to find the ECG peaks in: a channel of the recording, or ``signal``."""

    if ecg_channel is not None:
        return _signal_by_channel(session._require_raw("emg").signals, ecg_channel)
    trace = _as_optional_signal(signal, name="signal", step="emg.ecg_detect_peaks")
    if trace is None:
        msg = (
            "emg.ecg_detect_peaks needs a trace: set 'ecg_channel', or connect "
            "'signal' (the filtered EMG by default)."
        )
        raise ValueError(msg)
    return trace


@register_step(
    "emg.ecg_detect_peaks",
    reads={"signal": "filtered_emg", "session": "session"},
    optional_reads=("signal",),
    writes=("ecg_peaks",),
    summary="Detect the ECG R peaks for ECG removal.",
    description="Detect the ECG R peaks (m3resp.emg.processing.detect_ecg_peaks) in an ECG channel of the recording ('ecg_channel'), or else in an EMG trace (the filtered EMG by default). Needed by emg.ecg_gating and emg.ecg_wavelet_denoising.",
    category="preprocessing",
    modality="emg",
    session_reads=("session.raw.emg",),
    session_writes=("session.events.ecg_peaks", "session.processed.emg"),
    input_artifacts=(
        StepArtifact(
            name="signal",
            artifact_type=EMG_SIGNAL,
            required=False,
            default_context_key="filtered_emg",
            description="EMG trace to find the peaks in, when 'ecg_channel' is not set.",
        ),
        _SESSION_ARTIFACT,
    ),
    parameters=(
        StepParameter(
            name="ecg_channel",
            value_type="integer",
            required=False,
            default=None,
            minimum=0,
            description="Zero-based index of a channel of the recording that carries the ECG. When set, the peaks are found there instead of in 'signal'.",
        ),
        StepParameter(
            name="peak_fraction",
            value_type="number",
            default=0.4,
            minimum=0,
            maximum=1,
            description="Peak height threshold, as a fraction of the range of the RMS of the trace.",
        ),
        StepParameter(
            name="peak_width_seconds",
            value_type="number",
            required=False,
            default=None,
            unit="s",
            minimum=0,
            description="Minimum peak width. Left unset: 1 ms.",
        ),
        StepParameter(
            name="peak_distance_seconds",
            value_type="number",
            required=False,
            default=None,
            unit="s",
            minimum=0,
            description="Minimum time between peaks. Left unset: 1/3 s.",
        ),
        StepParameter(
            name="bandpass_filter",
            value_type="boolean",
            default=True,
            description="Band-pass filter the trace (1-500 Hz) before finding the peaks.",
        ),
    ),
    output_artifacts=(
        StepArtifact(
            name="ecg_peaks",
            artifact_type="event_list",
            description="One Event per ECG R peak, with its sample index in the trace.",
        ),
    ),
    record=True,
)
def ecg_detect_peaks(
    *,
    session: M3Session,
    signal: Any = None,
    ecg_channel: int | str | None = None,
    peak_fraction: float = 0.4,
    peak_width_seconds: float | None = None,
    peak_distance_seconds: float | None = None,
    bandpass_filter: bool = True,
) -> dict[str, Any]:
    """Detect the ECG R peaks.

    The peaks are stored under ``session.events["ecg_peaks"]``.

    Args:
        session (M3Session): Session that receives the peaks.
        signal (Any): EMG trace to find the peaks in, a ``Signal``; used when
            ``ecg_channel`` is None.
        ecg_channel (int | str | None): Index or name of a channel of the
            recording that carries the ECG.
        peak_fraction (float): Peak height threshold, as a fraction of the
            range of the RMS of the trace.
        peak_width_seconds (float | None): Minimum peak width in seconds;
            None uses 1 ms.
        peak_distance_seconds (float | None): Minimum time between peaks in
            seconds; None uses 1/3 s.
        bandpass_filter (bool): Band-pass filter the trace first.

    Returns:
        dict[str, Any]: ``ecg_peaks``, one ``Event`` per R peak.

    Raises:
        ValueError: If there is no trace, or a time setting is not above 0.
    """

    step = "emg.ecg_detect_peaks"
    trace = _ecg_source(session, signal, ecg_channel)
    fs = _require_integer_valued_sample_frequency(trace.sample_frequency)
    peak_width_samples = None
    if peak_width_seconds is not None:
        _require_positive("peak_width_seconds", peak_width_seconds, step=step)
        peak_width_samples = max(1, int(peak_width_seconds * fs))
    peak_distance_samples = None
    if peak_distance_seconds is not None:
        _require_positive("peak_distance_seconds", peak_distance_seconds, step=step)
        peak_distance_samples = max(1, int(peak_distance_seconds * fs))

    captures: dict[str, Any] = {}
    peaks = emg_processing.detect_ecg_peaks(
        trace,
        peak_fraction=peak_fraction,
        peak_width_samples=peak_width_samples,
        peak_distance_samples=peak_distance_samples,
        apply_bandpass_filter=bandpass_filter,
        captures=captures,
    )
    provenance = _step_provenance(
        source_function="m3resp.emg.processing.detect_ecg_peaks",
        implementation="m3resp.emg.processing.ecg",
        operation=step,
        parameters={
            "source": trace.name,
            "ecg_channel": ecg_channel,
            "peak_fraction": peak_fraction,
            "peak_width_seconds": peak_width_seconds,
            "peak_distance_seconds": peak_distance_seconds,
            "peak_width_samples": captures.get("ecg_peak_width_samples"),
            "peak_distance_samples": captures.get("peak_distance_samples"),
            "bandpass_filter": bandpass_filter,
        },
    )
    stored = session.add_events("ecg_peaks", peaks)
    _update_processed_emg(session, ecg_peaks=stored)
    return {"ecg_peaks": stored, "_provenance": provenance}
