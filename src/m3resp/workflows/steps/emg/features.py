"""Registered EMG per-breath feature workflow steps."""

from __future__ import annotations

from typing import Annotated, Any

from m3resp.processing.metrics import (
    amplitude_at_peaks,
    respiratory_rate_from_indices,
    window_integral,
)
from m3resp.processing.metrics import (
    area_under_baseline as _area_under_baseline,
)
from m3resp.processing.metrics import (
    pseudo_slope as _pseudo_slope,
)
from m3resp.processing.metrics import (
    time_to_peak as _time_to_peak,
)
from m3resp.workflows.registry import StepArtifact, register_step
from m3resp.workflows.step_settings import Setting

from ._shared import require_envelope


@register_step(
    "emg.time_to_peak",
    reads={
        "processed_emg": "processed_emg",
        "start_indices": "start_indices",
        "end_indices": "end_indices",
    },
    summary="Compute EMG breath time-to-peak.",
    description="Compute the time from breath onset to peak for each detected breath.",
    category="features",
    modality="emg",
    input_artifacts=(
        StepArtifact(
            name="processed_emg",
            artifact_type="emg_processed_bundle",
            description="Processed EMG bundle supplying the envelope and 'fs'.",
        ),
        StepArtifact(
            name="start_indices",
            artifact_type="index_array",
            description="Breath onset indices.",
        ),
        StepArtifact(
            name="end_indices",
            artifact_type="index_array",
            description="Breath offset indices.",
        ),
    ),
    output_artifacts=(
        StepArtifact(
            name="time_to_peak",
            artifact_type="array",
            unit="s",
            description="Time-to-peak per breath, including breaths marked invalid in 'start_end_validity' (their window may overlap a neighbouring breath).",
        ),
    ),
)
def time_to_peak(
    processed_emg: Any,
    start_indices: Any,
    end_indices: Any,
) -> dict[str, Any]:
    """Compute EMG breath time-to-peak.

    Args:
        processed_emg (Any): Processed EMG bundle supplying the envelope and 'fs'.
        start_indices (Any): Breath onset indices.
        end_indices (Any): Breath offset indices.

    Returns:
        dict[str, Any]: The output ``time_to_peak``.
    """

    envelope = require_envelope(processed_emg, "emg.time_to_peak")
    absolute_times, percent_times = _time_to_peak(envelope, start_indices, end_indices)
    return {"time_to_peak": (absolute_times, percent_times)}


@register_step(
    "emg.pseudo_slope",
    reads={
        "processed_emg": "processed_emg",
        "start_indices": "start_indices",
        "end_indices": "end_indices",
    },
    summary="Compute EMG breath pseudo-slope.",
    description="Compute the pseudo-slope (rise rate) of the envelope for each detected breath.",
    category="features",
    modality="emg",
    input_artifacts=(
        StepArtifact(
            name="processed_emg",
            artifact_type="emg_processed_bundle",
            description="Processed EMG bundle supplying the envelope.",
        ),
        StepArtifact(
            name="start_indices",
            artifact_type="index_array",
            description="Breath onset indices.",
        ),
        StepArtifact(
            name="end_indices",
            artifact_type="index_array",
            description="Breath offset indices.",
        ),
    ),
    output_artifacts=(
        StepArtifact(
            name="pseudo_slope",
            artifact_type="array",
            description="Pseudo-slope per breath, including breaths marked invalid in 'start_end_validity' (their window may overlap a neighbouring breath).",
        ),
    ),
)
def pseudo_slope(
    processed_emg: Any,
    start_indices: Any,
    end_indices: Any,
) -> dict[str, Any]:
    """Compute EMG breath pseudo-slope.

    Args:
        processed_emg (Any): Processed EMG bundle supplying the envelope.
        start_indices (Any): Breath onset indices.
        end_indices (Any): Breath offset indices.

    Returns:
        dict[str, Any]: The output ``pseudo_slope``.
    """

    envelope = require_envelope(processed_emg, "emg.pseudo_slope")
    result = _pseudo_slope(envelope, start_indices, end_indices)
    return {"pseudo_slope": result}


@register_step(
    "emg.amplitude",
    reads={
        "processed_emg": "processed_emg",
        "peak_indices": "peak_indices",
        "baseline": "baseline",
    },
    summary="Compute EMG breath amplitude above baseline.",
    description="Compute the envelope amplitude above baseline at each breath peak.",
    category="features",
    modality="emg",
    input_artifacts=(
        StepArtifact(
            name="processed_emg",
            artifact_type="emg_processed_bundle",
            description="Processed EMG bundle supplying the envelope.",
        ),
        StepArtifact(
            name="peak_indices",
            artifact_type="index_array",
            description="Breath peak indices.",
        ),
        StepArtifact(
            name="baseline",
            artifact_type="signal_array",
            quantity="electrical_potential",
            description="Baseline from 'emg.moving_baseline' or 'emg.slopesum_baseline'.",
        ),
    ),
    output_artifacts=(
        StepArtifact(
            name="amplitude",
            artifact_type="array",
            description="Amplitude above baseline per breath.",
        ),
    ),
)
def amplitude(processed_emg: Any, peak_indices: Any, baseline: Any) -> dict[str, Any]:
    """Compute EMG breath amplitude above baseline.

    Args:
        processed_emg (Any): Processed EMG bundle supplying the envelope.
        peak_indices (Any): Breath peak indices.
        baseline (Any): Baseline from 'emg.moving_baseline' or 'emg.slopesum_baseline'.

    Returns:
        dict[str, Any]: The output ``amplitude``.
    """

    envelope = require_envelope(processed_emg, "emg.amplitude")
    return {"amplitude": amplitude_at_peaks(envelope, peak_indices, baseline)}


@register_step(
    "emg.time_product",
    reads={
        "processed_emg": "processed_emg",
        "start_indices": "start_indices",
        "end_indices": "end_indices",
        "baseline": "baseline",
    },
    summary="Compute EMG breath time-product (area above baseline).",
    description="Integrate the envelope above baseline over each breath's onset/offset window.",
    category="features",
    modality="emg",
    input_artifacts=(
        StepArtifact(
            name="processed_emg",
            artifact_type="emg_processed_bundle",
            description="Processed EMG bundle supplying the envelope and 'fs'.",
        ),
        StepArtifact(
            name="start_indices",
            artifact_type="index_array",
            description="Breath onset indices.",
        ),
        StepArtifact(
            name="end_indices",
            artifact_type="index_array",
            description="Breath offset indices.",
        ),
        StepArtifact(
            name="baseline",
            artifact_type="signal_array",
            quantity="electrical_potential",
            description="Baseline from 'emg.moving_baseline' or 'emg.slopesum_baseline'.",
        ),
    ),
    output_artifacts=(
        StepArtifact(
            name="time_product",
            artifact_type="array",
            description="Time-product per breath, including breaths marked invalid in 'start_end_validity' (their window may overlap a neighbouring breath).",
        ),
    ),
)
def time_product(
    processed_emg: Any,
    start_indices: Any,
    end_indices: Any,
    baseline: Any,
) -> dict[str, Any]:
    """Compute EMG breath time-product (area above baseline).

    Args:
        processed_emg (Any): Processed EMG bundle supplying the envelope and 'fs'.
        start_indices (Any): Breath onset indices.
        end_indices (Any): Breath offset indices.
        baseline (Any): Baseline from 'emg.moving_baseline' or 'emg.slopesum_baseline'.

    Returns:
        dict[str, Any]: The output ``time_product``.
    """

    envelope = require_envelope(processed_emg, "emg.time_product")
    fs = float(processed_emg["fs"])
    result = window_integral(envelope, fs, start_indices, end_indices, baseline)
    return {"time_product": result}


@register_step(
    "emg.area_under_baseline",
    reads={
        "processed_emg": "processed_emg",
        "peak_indices": "peak_indices",
        "start_indices": "start_indices",
        "end_indices": "end_indices",
        "baseline": "baseline",
    },
    summary="Compute EMG area under baseline around each breath peak.",
    description="Compute the area of the envelope that dips under baseline within a window around each breath peak.",
    category="features",
    modality="emg",
    input_artifacts=(
        StepArtifact(
            name="processed_emg",
            artifact_type="emg_processed_bundle",
            description="Processed EMG bundle supplying the envelope and 'fs'.",
        ),
        StepArtifact(
            name="peak_indices",
            artifact_type="index_array",
            description="Breath peak indices.",
        ),
        StepArtifact(
            name="start_indices",
            artifact_type="index_array",
            description="Breath onset indices.",
        ),
        StepArtifact(
            name="end_indices",
            artifact_type="index_array",
            description="Breath offset indices.",
        ),
        StepArtifact(
            name="baseline",
            artifact_type="signal_array",
            quantity="electrical_potential",
            description="Baseline from 'emg.moving_baseline' or 'emg.slopesum_baseline'.",
        ),
    ),
    output_artifacts=(
        StepArtifact(
            name="area_under_baseline",
            artifact_type="array",
            description="Area-under-baseline result per breath, and supporting arrays, including breaths marked invalid in 'start_end_validity' (their window may overlap a neighbouring breath).",
        ),
    ),
)
def area_under_baseline(
    processed_emg: Any,
    peak_indices: Any,
    start_indices: Any,
    end_indices: Any,
    baseline: Any,
    *,
    window_seconds: Annotated[float, Setting(unit="s", minimum=0)] = 5.0,
) -> dict[str, Any]:
    """Compute EMG area under baseline around each breath peak.

    Args:
        processed_emg (Any): Processed EMG bundle supplying the envelope and 'fs'.
        peak_indices (Any): Breath peak indices.
        start_indices (Any): Breath onset indices.
        end_indices (Any): Breath offset indices.
        baseline (Any): Baseline from 'emg.moving_baseline' or 'emg.slopesum_baseline'.
        window_seconds (float): Window around each peak searched for under-baseline
            area.

    Returns:
        dict[str, Any]: The output ``area_under_baseline``.
    """

    envelope = require_envelope(processed_emg, "emg.area_under_baseline")
    fs = float(processed_emg["fs"])
    window_samples = max(1, int(window_seconds * fs))
    areas, references = _area_under_baseline(
        envelope,
        fs,
        peak_indices,
        start_indices,
        end_indices,
        window_samples,
        baseline,
    )
    return {"area_under_baseline": (areas, references)}


@register_step(
    "emg.respiratory_rate",
    reads={"peak_indices": "peak_indices", "processed_emg": "processed_emg"},
    summary="Compute respiratory rate from detected EMG breath peaks.",
    description="Compute respiratory rate from the detected EMG breath peak indices.",
    category="parameters",
    modality="emg",
    input_artifacts=(
        StepArtifact(
            name="peak_indices",
            artifact_type="index_array",
            description="Breath peak indices.",
        ),
        StepArtifact(
            name="processed_emg",
            artifact_type="emg_processed_bundle",
            description="Processed EMG bundle supplying 'fs'.",
        ),
    ),
    output_artifacts=(
        StepArtifact(
            name="respiratory_rate",
            artifact_type="scalar_metric",
            quantity="respiratory_rate",
            unit="breaths/min",
            description="EMG-derived respiratory rate.",
        ),
    ),
)
def respiratory_rate(
    peak_indices: Any,
    processed_emg: Any,
    *,
    outlier_percentile: Annotated[
        float, Setting(minimum=0, maximum=100, advanced=True)
    ] = 33.0,
    outlier_factor: Annotated[float, Setting(minimum=0, advanced=True)] = 3.0,
) -> dict[str, Any]:
    """Compute respiratory rate from detected EMG breath peaks.

    Args:
        peak_indices (Any): Breath peak indices.
        processed_emg (Any): Processed EMG bundle supplying 'fs'.
        outlier_percentile (float): Percentile of the breath-to-breath rates that sets
            the outlier limit.
        outlier_factor (float): A breath-to-breath rate above this factor times the
            percentile is an outlier and is left out of the median.

    Returns:
        dict[str, Any]: The output ``respiratory_rate``.
    """

    fs = float(processed_emg["fs"])
    return {
        "respiratory_rate": respiratory_rate_from_indices(
            peak_indices,
            fs,
            outlier_percentile=outlier_percentile,
            outlier_factor=outlier_factor,
        )
    }
