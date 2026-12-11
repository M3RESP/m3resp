"""Registered ECG-removal workflow step: gating."""

from __future__ import annotations

from typing import Any

import m3resp.emg.processing as emg_processing
from m3resp.core.session import M3Session
from m3resp.emg.processing.preprocess import DEFAULT_ECG_GATE_FILL_METHOD
from m3resp.emg.processing.shared import (
    _derived_name,
    _require_integer_valued_sample_frequency,
)
from m3resp.workflows.registry import StepArtifact, StepParameter, register_step

from ._shared import (
    _SESSION_ARTIFACT,
    EMG_SIGNAL,
    _as_events,
    _as_signal,
    _require_positive,
    _step_provenance,
    _store_signal,
    _update_processed_emg,
    _with_provenance,
)

#: Gate width when neither width setting is given (ReSurfEMG's default).
DEFAULT_GATE_WIDTH_SAMPLES = 205


@register_step(
    "emg.ecg_gating",
    reads={"signal": "filtered_emg", "ecg_peaks": "ecg_peaks", "session": "session"},
    writes=("ecg_cleaned_emg", "ecg_gating_captures"),
    summary="Remove the ECG from the EMG by gating each R peak.",
    description="Remove the ECG from the EMG by cutting out a gate around each R peak and filling it (zeros, interpolation, mean of a neighbouring segment or running RMS; m3resp.emg.processing.gate_ecg).",
    category="preprocessing",
    modality="emg",
    session_writes=("session.processed.emg", "session.signals"),
    alternatives=("emg.ecg_wavelet_denoising",),
    mutually_exclusive_parameters=(("gate_width_seconds", "gate_width_samples"),),
    input_artifacts=(
        StepArtifact(
            name="signal",
            artifact_type=EMG_SIGNAL,
            default_context_key="filtered_emg",
            description="EMG trace to clean, the filtered EMG by default.",
        ),
        StepArtifact(
            name="ecg_peaks",
            artifact_type="event_list",
            default_context_key="ecg_peaks",
            description="ECG R peaks from 'emg.ecg_detect_peaks'.",
        ),
        _SESSION_ARTIFACT,
    ),
    parameters=(
        StepParameter(
            name="gate_width_seconds",
            value_type="number",
            required=False,
            default=None,
            unit="s",
            minimum=0,
            description="Gate width in seconds. Mutually exclusive with 'gate_width_samples'.",
        ),
        StepParameter(
            name="gate_width_samples",
            value_type="integer",
            required=False,
            default=None,
            minimum=1,
            description="Gate width in samples. Mutually exclusive with 'gate_width_seconds'. Defaults to 205 samples when both are unset.",
        ),
        StepParameter(
            name="fill_method",
            value_type="integer",
            default=DEFAULT_ECG_GATE_FILL_METHOD,
            choices=(0, 1, 2, 3),
            description="How the gate is filled: 0 zeros, 1 interpolation, 2 mean of a neighbouring segment, 3 running RMS.",
        ),
    ),
    output_artifacts=(
        StepArtifact(
            name="ecg_cleaned_emg",
            artifact_type=EMG_SIGNAL,
            description="The gated EMG as a Signal.",
        ),
        StepArtifact(
            name="ecg_gating_captures",
            artifact_type="diagnostic_summary",
            description="In-between results: gate_mask (True for gated samples), gate_start_indexes and gate_end_indexes.",
        ),
    ),
    record=True,
)
def ecg_gating(
    signal: Any,
    ecg_peaks: Any,
    *,
    session: M3Session,
    gate_width_seconds: float | None = None,
    gate_width_samples: int | None = None,
    fill_method: int = DEFAULT_ECG_GATE_FILL_METHOD,
) -> dict[str, Any]:
    """Remove the ECG from the EMG by gating each R peak.

    Args:
        signal (Any): The EMG trace, a ``Signal``.
        ecg_peaks (Any): The ECG R peaks, a list of ``Event``s with sample
            indices into ``signal``.
        session (M3Session): Session that receives the cleaned Signal.
        gate_width_seconds (float | None): Gate width in seconds.
        gate_width_samples (int | None): Gate width in samples; 205 when both
            widths are None.
        fill_method (int): 0 zeros, 1 interpolation, 2 mean of a neighbouring
            segment, 3 running RMS (the default, as in ``preprocess_emg``).

    Returns:
        dict[str, Any]: ``ecg_cleaned_emg``, the gated ``Signal`` named
            ``"<channel>_ecg_gated"``, and ``ecg_gating_captures``, the gate
            positions.

    Raises:
        TypeError: If ``signal`` is not a ``Signal`` or ``ecg_peaks`` not a
            list of ``Event``s.
        ValueError: If both widths are set, a width is not above 0, or the
            fill method is unknown.
    """

    step = "emg.ecg_gating"
    trace = _as_signal(signal, name="signal", step=step)
    peaks = _as_events(ecg_peaks, name="ecg_peaks", step=step)
    if gate_width_seconds is not None and gate_width_samples is not None:
        msg = f"{step}: set only one of gate_width_seconds or gate_width_samples."
        raise ValueError(msg)
    if gate_width_seconds is not None:
        _require_positive("gate_width_seconds", gate_width_seconds, step=step)
        fs = _require_integer_valued_sample_frequency(trace.sample_frequency)
        width_samples = max(1, int(gate_width_seconds * fs))
    elif gate_width_samples is not None:
        width_samples = int(gate_width_samples)
    else:
        width_samples = DEFAULT_GATE_WIDTH_SAMPLES

    captures: dict[str, Any] = {}
    gated = emg_processing.gate_ecg(
        trace,
        peaks,
        gate_width_samples=width_samples,
        fill_method=fill_method,
        captures=captures,
    )
    provenance = _step_provenance(
        source_function="m3resp.emg.processing.gate_ecg",
        implementation="m3resp.emg.processing.ecg",
        operation=step,
        parameters={
            "source": trace.name,
            "gate_width_seconds": gate_width_seconds,
            "gate_width_samples": width_samples,
            "fill_method": fill_method,
            "n_ecg_peaks": len(peaks),
        },
    )
    cleaned = _store_signal(
        session,
        _with_provenance(gated, provenance, name=_derived_name(trace, "ecg_gated")),
    )
    _update_processed_emg(session, ecg_cleaned=cleaned)
    return {
        "ecg_cleaned_emg": cleaned,
        "ecg_gating_captures": captures,
        "_provenance": provenance,
    }
