"""Registered ECG-removal workflow step: wavelet denoising."""

from __future__ import annotations

from typing import Any

import m3resp.emg.processing as emg_processing
from m3resp.core.session import M3Session
from m3resp.emg.processing.shared import _derived_name
from m3resp.workflows.registry import StepArtifact, StepParameter, register_step

from ._shared import (
    _SESSION_ARTIFACT,
    EMG_SIGNAL,
    _as_events,
    _as_signal,
    _step_provenance,
    _store_signal,
    _update_processed_emg,
    _with_provenance,
)


@register_step(
    "emg.ecg_wavelet_denoising",
    reads={"signal": "filtered_emg", "ecg_peaks": "ecg_peaks", "session": "session"},
    writes=("ecg_cleaned_emg", "ecg_wavelet_captures"),
    summary="Remove the ECG from the EMG by wavelet denoising.",
    description="Remove the ECG from the EMG with a-trous (stationary) wavelet shrinkage, with the noise level estimated outside a gate around each R peak (m3resp.emg.processing.wavelet_denoise_ecg).",
    category="preprocessing",
    modality="emg",
    session_writes=("session.processed.emg", "session.signals"),
    alternatives=("emg.ecg_gating",),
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
            name="hard_thresholding",
            value_type="boolean",
            default=True,
            description="Use hard (instead of soft) thresholding of the wavelet coefficients.",
        ),
        StepParameter(
            name="levels",
            value_type="integer",
            default=4,
            minimum=1,
            description="Number of wavelet decomposition levels.",
        ),
        StepParameter(
            name="wavelet_type",
            value_type="string",
            default="db2",
            description="Wavelet family (PyWavelets name, e.g. 'db2').",
        ),
        StepParameter(
            name="fixed_threshold",
            value_type="number",
            default=4.5,
            minimum=0,
            description="Threshold of the wavelet coefficients, as a multiple of the estimated noise level.",
        ),
    ),
    output_artifacts=(
        StepArtifact(
            name="ecg_cleaned_emg",
            artifact_type=EMG_SIGNAL,
            description="The denoised EMG as a Signal.",
        ),
        StepArtifact(
            name="ecg_wavelet_captures",
            artifact_type="diagnostic_summary",
            description="In-between results: decomposition (wavelet coefficients), thresholds (per level and sample) and gate_bool_array (the gates around the R peaks).",
        ),
    ),
    record=True,
)
def ecg_wavelet_denoising(
    signal: Any,
    ecg_peaks: Any,
    *,
    session: M3Session,
    hard_thresholding: bool = True,
    levels: int = 4,
    wavelet_type: str = "db2",
    fixed_threshold: float = 4.5,
) -> dict[str, Any]:
    """Remove the ECG from the EMG by wavelet denoising.

    Args:
        signal (Any): The EMG trace, a ``Signal``.
        ecg_peaks (Any): The ECG R peaks, a list of ``Event``s with sample
            indices into ``signal``.
        session (M3Session): Session that receives the cleaned Signal.
        hard_thresholding (bool): Hard (True) or soft thresholding.
        levels (int): Number of decomposition levels.
        wavelet_type (str): PyWavelets wavelet name.
        fixed_threshold (float): Threshold as a multiple of the noise level.

    Returns:
        dict[str, Any]: ``ecg_cleaned_emg``, the denoised ``Signal`` named
            ``"<channel>_ecg_wavelet_denoised"``, and ``ecg_wavelet_captures``.

    Raises:
        TypeError: If ``signal`` is not a ``Signal`` or ``ecg_peaks`` not a
            list of ``Event``s.
        ValueError: If ``levels`` is not above 0.
    """

    step = "emg.ecg_wavelet_denoising"
    trace = _as_signal(signal, name="signal", step=step)
    peaks = _as_events(ecg_peaks, name="ecg_peaks", step=step)
    captures: dict[str, Any] = {}
    denoised = emg_processing.wavelet_denoise_ecg(
        trace,
        peaks,
        hard_thresholding=hard_thresholding,
        levels=levels,
        wavelet_type=wavelet_type,
        fixed_threshold=fixed_threshold,
        captures=captures,
    )
    provenance = _step_provenance(
        source_function="m3resp.emg.processing.wavelet_denoise_ecg",
        implementation="m3resp.emg.processing.ecg",
        operation=step,
        parameters={
            "source": trace.name,
            "hard_thresholding": hard_thresholding,
            "levels": levels,
            "wavelet_type": wavelet_type,
            "fixed_threshold": fixed_threshold,
            "n_ecg_peaks": len(peaks),
        },
    )
    cleaned = _store_signal(
        session,
        _with_provenance(
            denoised, provenance, name=_derived_name(trace, "ecg_wavelet_denoised")
        ),
    )
    _update_processed_emg(session, ecg_cleaned=cleaned)
    return {
        "ecg_cleaned_emg": cleaned,
        "ecg_wavelet_captures": captures,
        "_provenance": provenance,
    }
