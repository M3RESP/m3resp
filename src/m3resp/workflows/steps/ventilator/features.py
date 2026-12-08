"""Registered ventilator per-breath feature workflow steps."""

from __future__ import annotations

from typing import Annotated, Any

from m3resp.processing.metrics import respiratory_rate_from_indices
from m3resp.workflows.registry import StepArtifact, register_step
from m3resp.workflows.step_settings import Setting


@register_step(
    "ventilator.respiratory_rate",
    aliases=("emg.ventilator_respiratory_rate",),
    reads={
        "ventilator_breath_indices": "ventilator_breath_indices",
        "ventilator_signals": "ventilator_signals",
    },
    summary="Compute respiratory rate from detected ventilator breaths.",
    description="Compute respiratory rate from the detected ventilator breath peak indices.",
    category="parameters",
    modality="ventilator",
    input_artifacts=(
        StepArtifact(
            name="ventilator_breath_indices",
            artifact_type="index_array",
            description="Ventilator breath peak indices from 'ventilator.detect_breaths'.",
        ),
        StepArtifact(
            name="ventilator_signals",
            artifact_type="ventilator_channel_bundle",
            description="Ventilator channel bundle supplying 'fs'.",
        ),
    ),
    output_artifacts=(
        StepArtifact(
            name="ventilator_respiratory_rate",
            artifact_type="scalar_metric",
            quantity="respiratory_rate",
            unit="breaths/min",
            description="Ventilator-derived respiratory rate.",
        ),
    ),
)
def respiratory_rate(
    ventilator_breath_indices: Any,
    ventilator_signals: Any,
    *,
    outlier_percentile: Annotated[
        float, Setting(minimum=0, maximum=100, advanced=True)
    ] = 33.0,
    outlier_factor: Annotated[float, Setting(minimum=0, advanced=True)] = 3.0,
) -> dict[str, Any]:
    """Compute respiratory rate from detected ventilator breaths.

    Args:
        ventilator_breath_indices (Any): Ventilator breath peak indices from
            'ventilator.detect_breaths'.
        ventilator_signals (Any): Ventilator channel bundle supplying 'fs'.
        outlier_percentile (float): Percentile of the breath-to-breath rates that sets
            the outlier limit.
        outlier_factor (float): A breath-to-breath rate above this factor times the
            percentile is an outlier and is left out of the median.

    Returns:
        dict[str, Any]: The output ``ventilator_respiratory_rate``.
    """

    fs = float(ventilator_signals["fs"])
    return {
        "ventilator_respiratory_rate": respiratory_rate_from_indices(
            ventilator_breath_indices,
            fs,
            outlier_percentile=outlier_percentile,
            outlier_factor=outlier_factor,
        )
    }
