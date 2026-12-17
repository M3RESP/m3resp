"""Registered ventilator feature workflow steps."""

from __future__ import annotations

from typing import Any

from m3resp.core.session import M3Session
from m3resp.emg.processing.features import (
    DEFAULT_RR_OUTLIER_FACTOR,
    DEFAULT_RR_OUTLIER_PERCENTILE,
    _breath_to_breath_rate,
)
from m3resp.modalities.names import VENTILATOR
from m3resp.workflows.registry import StepArtifact, StepParameter, register_step

from ._shared import (
    _BREATHS_INPUT,
    _SESSION_ARTIFACT,
    _SIGNALS_INPUT,
    _as_breaths,
    _as_ventilator_signals,
    _channel,
    _extremum_indices,
    _provenance,
    _sample_frequency,
    _store_parameter,
)


@register_step(
    "ventilator.respiratory_rate",
    aliases=("emg.ventilator_respiratory_rate",),
    reads={
        "ventilator_breath_events": "ventilator_breath_events",
        "ventilator_signals": "ventilator_signals",
        "session": "session",
    },
    writes=("ventilator_respiratory_rate",),
    summary="Compute the respiratory rate of the ventilator breaths.",
    description="Compute the median breath-to-breath respiratory rate of the ventilator breaths, in Hz, leaving out gaps far longer than usual, as emg.respiratory_rate does for the EMG breaths. One ParameterResult, as the EIT respiratory rate.",
    category="parameters",
    modality="ventilator",
    parameters_reviewed=True,
    session_writes=("session.parameter_results",),
    input_artifacts=(_BREATHS_INPUT, _SIGNALS_INPUT, _SESSION_ARTIFACT),
    parameters=(
        StepParameter(
            name="outlier_percentile",
            value_type="number",
            default=DEFAULT_RR_OUTLIER_PERCENTILE,
            minimum=0,
            maximum=100,
            description="Percentile of the gaps used as the reference for outliers.",
            advanced=True,
        ),
        StepParameter(
            name="outlier_factor",
            value_type="number",
            default=DEFAULT_RR_OUTLIER_FACTOR,
            minimum=0,
            description="A gap longer than this factor times the reference is left out.",
            advanced=True,
        ),
    ),
    output_artifacts=(
        StepArtifact(
            name="ventilator_respiratory_rate",
            artifact_type="parameter_result",
            unit="Hz",
            description="The respiratory rate of the ventilator breaths, one ParameterResult in Hz.",
        ),
    ),
    record=True,
)
def respiratory_rate(
    ventilator_breath_events: Any,
    ventilator_signals: Any,
    *,
    session: M3Session,
    outlier_percentile: float = DEFAULT_RR_OUTLIER_PERCENTILE,
    outlier_factor: float = DEFAULT_RR_OUTLIER_FACTOR,
) -> dict[str, Any]:
    """Compute the respiratory rate of the ventilator breaths, in Hz.

    Args:
        ventilator_breath_events (Any): Ventilator breaths with an
            ``extremum_index``.
        ventilator_signals (Any): Channels from ``ventilator.channels``, for
            the sample frequency (of the volume channel, or the airway
            pressure without one).
        session (M3Session): Session that receives the result.
        outlier_percentile (float): Percentile of the gaps used as the
            outlier reference.
        outlier_factor (float): Gaps longer than this factor times the
            reference are left out.

    Returns:
        dict[str, Any]: ``ventilator_respiratory_rate``, a ``ParameterResult``
            in Hz.

    Raises:
        TypeError: If an input has the wrong type.
        ValueError: If a breath has no ``extremum_index``.
    """

    step = "ventilator.respiratory_rate"
    signals = _as_ventilator_signals(ventilator_signals, step=step)
    quantity = "volume" if "volume" in signals else "airway_pressure"
    signal = _channel(signals, quantity, step=step)
    breaths = _as_breaths(
        ventilator_breath_events, name="ventilator_breath_events", step=step
    )
    _extremum_indices(breaths, step=step)
    data = _breath_to_breath_rate(
        breaths,
        sample_frequency=int(_sample_frequency(signal)),
        modality=VENTILATOR,
        category=signal.category,
        signal_name=signal.name,
        outlier_percentile=outlier_percentile,
        outlier_factor=outlier_factor,
    )
    parameters = {
        "outlier_percentile": outlier_percentile,
        "outlier_factor": outlier_factor,
    }
    return _store_parameter(
        session,
        data,
        output="ventilator_respiratory_rate",
        provenance=_provenance(
            step,
            "respiratory_rate",
            parameters,
            module="m3resp.emg.processing.features",
        ),
    )
