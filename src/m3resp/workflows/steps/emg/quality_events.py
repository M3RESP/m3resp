"""Registered EMG event-quality workflow steps (manoeuvre/timing/rate checks)."""

from __future__ import annotations

from typing import Annotated, Any

import numpy as np

from m3resp.adapters.ventilator_adapter import ventilator_recording_name
from m3resp.core.session import M3Session
from m3resp.data import ParameterResult, QualityFlag
from m3resp.modalities.emg import first_sample_time
from m3resp.modalities.names import VENTILATOR
from m3resp.modalities.ventilator import ventilator_recordings
from m3resp.workflows.registry import StepArtifact, register_step
from m3resp.workflows.step_settings import Setting
from m3resp.workflows.steps._per_breath import _per_breath_flags, _per_breath_results

from ._shared import (
    _RESURFEMG,
    _SESSION_ARTIFACT,
    _upstream_metadata,
    require_envelope,
)


@register_step(
    "emg.evaluate_bell_curve_error",
    reads={
        "session": "session",
        "peak_indices": "peak_indices",
        "start_indices": "start_indices",
        "end_indices": "end_indices",
        "processed_emg": "processed_emg",
        "time_product": "time_product",
    },
    summary="Score how well each EMG breath matches a bell-curve shape.",
    description="Fit a bell curve to each breath's envelope window and score the fit error as a percentage of the time-product.",
    category="quality",
    modality="emg",
    optional_packages=_RESURFEMG,
    session_writes=("session.quality", "session.parameter_results"),
    input_artifacts=(
        _SESSION_ARTIFACT,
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
            name="processed_emg",
            artifact_type="emg_processed_bundle",
            description="Processed EMG bundle supplying the envelope and 'fs'.",
        ),
        StepArtifact(
            name="time_product",
            artifact_type="array",
            description="Time-products from 'emg.time_product', used to normalize the fit error.",
        ),
    ),
    output_artifacts=(
        StepArtifact(
            name="evaluate_bell_curve_error",
            artifact_type="array",
            description="Raw upstream (valid, percentage_error, error, y_min, fitted_parameters) tuple.",
            compatibility_only=True,
        ),
        StepArtifact(
            name="evaluate_bell_curve_error_results",
            artifact_type="parameter_result_list",
            unit="%",
            description="Native ParameterResult per breath (percentage error) plus one array-valued ParameterResult per breath for the fitted bell-curve parameters.",
        ),
        StepArtifact(
            name="evaluate_bell_curve_error_flags",
            artifact_type="quality_flag_list",
            description="Native QualityFlag per breath.",
        ),
    ),
    record=True,
)
def evaluate_bell_curve_error(
    session: M3Session,
    peak_indices: Any,
    start_indices: Any,
    end_indices: Any,
    processed_emg: Any,
    time_product: Any,
    *,
    bell_threshold: Annotated[float, Setting(unit="%", minimum=0)] = 40.0,
) -> dict[str, Any]:
    """Score how well each EMG breath matches a bell-curve shape.

    Args:
        session (M3Session): The session of the workflow.
        peak_indices (Any): Breath peak indices.
        start_indices (Any): Breath onset indices.
        end_indices (Any): Breath offset indices.
        processed_emg (Any): Processed EMG bundle supplying the envelope and 'fs'.
        time_product (Any): Time-products from 'emg.time_product', used to normalize the
            fit error.
        bell_threshold (float): Largest bell-curve error of a valid breath, as a
            percentage of its time-product.

    Returns:
        dict[str, Any]: The outputs ``evaluate_bell_curve_error``,
            ``evaluate_bell_curve_error_results`` and
            ``evaluate_bell_curve_error_flags``.
    """

    envelope = require_envelope(processed_emg, "emg.evaluate_bell_curve_error")
    fs = float(processed_emg["fs"])
    result = session.emg_adapter.evaluate_bell_curve_error(
        peak_indices,
        start_indices,
        end_indices,
        envelope,
        time_product,
        sample_frequency=fs,
        bell_threshold=bell_threshold,
    )
    valid_peak, percentage_bell_error, bell_error, y_min, fitted_parameters = result

    results = _per_breath_results(
        "evaluate_bell_curve_error",
        percentage_bell_error,
        modality="emg",
        extremum_indices=peak_indices,
        unit="%",
        method="resurfemg.evaluate_bell_curve_error",
        fs=fs,
        first_time=first_sample_time(processed_emg),
        extra_metadata_per_item=[
            {"bell_error": float(bell_error[index]), "y_min": float(y_min[index])}
            for index in range(len(percentage_bell_error))
        ],
    )
    # Array-valued (one fitted bell-curve parameter vector per breath), so
    # this is its own ParameterResult, which session.export_summary() writes
    # to the shared parameter_result_arrays.npz file.
    results.extend(
        _per_breath_results(
            "evaluate_bell_curve_error_fitted_parameters",
            list(np.asarray(fitted_parameters)),
            modality="emg",
            extremum_indices=peak_indices,
            method="resurfemg.evaluate_bell_curve_error",
            fs=fs,
            first_time=first_sample_time(processed_emg),
        )
    )
    flags = _per_breath_flags(
        "evaluate_bell_curve_error",
        valid_peak,
        modality="emg",
        extremum_indices=peak_indices,
        fs=fs,
        first_time=first_sample_time(processed_emg),
    )

    for parameter_result in results:
        session.parameter_results.add(parameter_result)
    for flag in flags:
        session.quality.add(flag)

    return {
        "evaluate_bell_curve_error": result,
        "evaluate_bell_curve_error_results": results,
        "evaluate_bell_curve_error_flags": flags,
        "_provenance": _upstream_metadata(
            source_function="resurfemg.postprocessing.quality_assessment.evaluate_bell_curve_error",
            operation="emg.evaluate_bell_curve_error",
            parameters={"bell_threshold": bell_threshold},
        ),
    }


@register_step(
    "emg.evaluate_event_timing",
    reads={
        "session": "session",
        "peak_indices": "peak_indices",
        "processed_emg": "processed_emg",
        "ventilator_breath_indices": "ventilator_breath_indices",
        "ventilator_signals": "ventilator_signals",
    },
    summary="Score the timing agreement between EMG and ventilator breaths.",
    description="Pair EMG and ventilator breaths index-by-index and score their timing agreement, comparing their times on the shared clock (each recording's start time is added). Any unpaired breaths at the end (from unequal counts) are reported as a separate warning flag, not silently dropped. Warns when a standalone ventilator recording and the EMG were never synchronized.",
    category="quality",
    modality="emg",
    optional_packages=_RESURFEMG,
    session_reads=("session.clock",),
    session_writes=("session.quality", "session.parameter_results"),
    input_artifacts=(
        _SESSION_ARTIFACT,
        StepArtifact(
            name="peak_indices",
            artifact_type="index_array",
            description="EMG breath peak indices.",
        ),
        StepArtifact(
            name="processed_emg",
            artifact_type="emg_processed_bundle",
            description="Processed EMG bundle supplying 'fs'.",
        ),
        StepArtifact(
            name="ventilator_breath_indices",
            artifact_type="index_array",
            description="Ventilator breath peak indices.",
        ),
        StepArtifact(
            name="ventilator_signals",
            artifact_type="ventilator_channel_bundle",
            description="Ventilator channel bundle supplying 'fs'.",
        ),
    ),
    output_artifacts=(
        StepArtifact(
            name="evaluate_event_timing",
            artifact_type="array",
            description="Raw upstream (correct_timing, delta_time) tuple.",
            compatibility_only=True,
        ),
        StepArtifact(
            name="evaluate_event_timing_results",
            artifact_type="parameter_result_list",
            unit="s",
            description="Native ParameterResult (timing delta) per paired breath.",
        ),
        StepArtifact(
            name="evaluate_event_timing_flags",
            artifact_type="quality_flag_list",
            description="Native QualityFlag per paired breath, plus one warning flag when breaths were unpaired.",
        ),
        StepArtifact(
            name="evaluate_event_timing_unmatched_count",
            artifact_type="count",
            description="Number of unpaired breaths, from unequal EMG/ventilator breath counts.",
        ),
    ),
    record=True,
)
def evaluate_event_timing(
    session: M3Session,
    peak_indices: Any,
    processed_emg: Any,
    ventilator_breath_indices: Any,
    ventilator_signals: Any,
    *,
    min_delta_seconds: Annotated[float, Setting(unit="s")] = 0.0,
    max_delta_seconds: Annotated[float | None, Setting(unit="s")] = None,
) -> dict[str, Any]:
    """Score the timing agreement between EMG and ventilator breaths.

    Args:
        session (M3Session): The session of the workflow.
        peak_indices (Any): EMG breath peak indices.
        processed_emg (Any): Processed EMG bundle supplying 'fs'.
        ventilator_breath_indices (Any): Ventilator breath peak indices.
        ventilator_signals (Any): Ventilator channel bundle supplying 'fs'.
        min_delta_seconds (float): Shortest time by which the EMG peak must come before
            the ventilator peak. A negative value lets the EMG peak come after it.
        max_delta_seconds (float | None): Longest time by which the EMG peak may come
            before the ventilator peak. Left unset: no limit.

    Returns:
        dict[str, Any]: The outputs ``evaluate_event_timing``,
            ``evaluate_event_timing_results``, ``evaluate_event_timing_flags`` and
            ``evaluate_event_timing_unmatched_count``.
    """

    fs = float(processed_emg["fs"])
    vent_fs = float(ventilator_signals["fs"])
    # The raw output keeps only the paired events (the shorter list); the
    # number of unmatched events is reported.
    paired_count = min(len(peak_indices), len(ventilator_breath_indices))
    unmatched_count = abs(len(peak_indices) - len(ventilator_breath_indices))
    paired_emg_peaks = peak_indices[:paired_count]
    paired_vent_peaks = ventilator_breath_indices[:paired_count]
    # Each sample index counts from its own recording's first sample; adding
    # the recording's start time puts both on the shared clock. For airway
    # pressure recorded in the EMG file the two shifts are equal.
    if ventilator_recordings(session):
        session.clock.warn_if_not_synchronized(
            ["emg", VENTILATOR], action="emg.evaluate_event_timing"
        )
    emg_shift = session.clock.recording_start_time("emg")
    ventilator_shift = session.clock.recording_start_time(
        VENTILATOR, ventilator_recording_name(ventilator_signals)
    )
    result = session.emg_adapter.evaluate_event_timing(
        paired_emg_peaks / fs + emg_shift,
        paired_vent_peaks / vent_fs + ventilator_shift,
        min_delta=min_delta_seconds,
        max_delta=max_delta_seconds,
    )
    correct_timing, delta_time = result

    results = _per_breath_results(
        "evaluate_event_timing_delta",
        delta_time,
        modality="emg",
        extremum_indices=paired_emg_peaks,
        unit="s",
        method="resurfemg.evaluate_event_timing",
        fs=fs,
        first_time=first_sample_time(processed_emg),
        extra_metadata_per_item=[
            {
                "emg_sample_index": int(paired_emg_peaks[index]),
                "ventilator_sample_index": int(paired_vent_peaks[index]),
                "emg_sample_frequency": fs,
                "ventilator_sample_frequency": vent_fs,
            }
            for index in range(paired_count)
        ],
    )
    flags = _per_breath_flags(
        "evaluate_event_timing",
        correct_timing,
        modality="emg",
        extremum_indices=paired_emg_peaks,
        fs=fs,
        first_time=first_sample_time(processed_emg),
    )
    if unmatched_count:
        flags.append(
            QualityFlag(
                name="evaluate_event_timing_unmatched",
                passed=False,
                severity="warning",
                modality="emg",
                message=(
                    f"{unmatched_count} event(s) had no paired counterpart and "
                    "were not assessed."
                ),
                metadata={
                    "unmatched_count": unmatched_count,
                    "emg_event_count": len(peak_indices),
                    "ventilator_event_count": len(ventilator_breath_indices),
                },
            )
        )

    for parameter_result in results:
        session.parameter_results.add(parameter_result)
    for flag in flags:
        session.quality.add(flag)

    return {
        "evaluate_event_timing": result,
        "evaluate_event_timing_results": results,
        "evaluate_event_timing_flags": flags,
        "evaluate_event_timing_unmatched_count": unmatched_count,
        "_provenance": _upstream_metadata(
            source_function="resurfemg.postprocessing.quality_assessment.evaluate_event_timing",
            operation="emg.evaluate_event_timing",
            parameters={
                "unmatched_count": unmatched_count,
                "min_delta_seconds": min_delta_seconds,
                "max_delta_seconds": max_delta_seconds,
            },
        ),
    }


@register_step(
    "emg.evaluate_respiratory_rates",
    reads={
        "session": "session",
        "peak_indices": "peak_indices",
        "processed_emg": "processed_emg",
        "ventilator_respiratory_rate": "ventilator_respiratory_rate",
    },
    summary="Score agreement between EMG-derived and ventilator-derived respiratory rate.",
    description="Check that the fraction of EMG breaths detected relative to the ventilator-derived respiratory rate exceeds 'minimum_fraction'.",
    category="quality",
    modality="emg",
    optional_packages=_RESURFEMG,
    session_writes=("session.quality", "session.parameter_results"),
    input_artifacts=(
        _SESSION_ARTIFACT,
        StepArtifact(
            name="peak_indices",
            artifact_type="index_array",
            description="EMG breath peak indices.",
        ),
        StepArtifact(
            name="processed_emg",
            artifact_type="emg_processed_bundle",
            description="Processed EMG bundle supplying 'fs' and the envelope's duration.",
        ),
        StepArtifact(
            name="ventilator_respiratory_rate",
            artifact_type="scalar_metric",
            quantity="respiratory_rate",
            unit="breaths/min",
            description="Ventilator-derived respiratory rate from 'ventilator.respiratory_rate'.",
        ),
    ),
    output_artifacts=(
        StepArtifact(
            name="evaluate_respiratory_rates",
            artifact_type="array",
            description="Raw upstream (detected_fraction, criterion_met) tuple.",
            compatibility_only=True,
        ),
        StepArtifact(
            name="evaluate_respiratory_rates_result",
            artifact_type="parameter_result",
            description="Native ParameterResult: detected fraction.",
        ),
        StepArtifact(
            name="evaluate_respiratory_rates_flag",
            artifact_type="quality_flag",
            description="Native QualityFlag for the overall check.",
        ),
    ),
    record=True,
)
def evaluate_respiratory_rates(
    session: M3Session,
    peak_indices: Any,
    processed_emg: Any,
    ventilator_respiratory_rate: Any,
    *,
    minimum_fraction: Annotated[float, Setting(minimum=0, maximum=1)] = 0.1,
) -> dict[str, Any]:
    """Score agreement between EMG-derived and ventilator-derived respiratory rate.

    Args:
        session (M3Session): The session of the workflow.
        peak_indices (Any): EMG breath peak indices.
        processed_emg (Any): Processed EMG bundle supplying 'fs' and the envelope's
            duration.
        ventilator_respiratory_rate (Any): Ventilator-derived respiratory rate from
            'ventilator.respiratory_rate'.
        minimum_fraction (float): Minimum acceptable fraction of expected EMG breaths
            detected.

    Returns:
        dict[str, Any]: The outputs ``evaluate_respiratory_rates``,
            ``evaluate_respiratory_rates_result`` and
            ``evaluate_respiratory_rates_flag``.
    """

    fs = float(processed_emg["fs"])
    envelope = require_envelope(processed_emg, "emg.evaluate_respiratory_rates")
    rr_vent = ventilator_respiratory_rate[0]
    result = session.emg_adapter.evaluate_respiratory_rates(
        peak_indices, len(envelope) / fs, rr_vent, minimum_fraction=minimum_fraction
    )
    detected_fraction, criterion_met = result

    parameter_result = ParameterResult(
        name="evaluate_respiratory_rates_detected_fraction",
        value=detected_fraction,
        modality="emg",
        method="resurfemg.evaluate_respiratory_rates",
        metadata={
            "minimum_fraction": minimum_fraction,
            "ventilator_rr": float(rr_vent),
        },
    )
    flag = QualityFlag(
        name="evaluate_respiratory_rates",
        passed=bool(criterion_met),
        severity="info",
        modality="emg",
        value=detected_fraction,
        threshold=minimum_fraction,
        metadata={"ventilator_rr": float(rr_vent)},
    )

    session.parameter_results.add(parameter_result)
    session.quality.add(flag)

    return {
        "evaluate_respiratory_rates": result,
        "evaluate_respiratory_rates_result": parameter_result,
        "evaluate_respiratory_rates_flag": flag,
        "_provenance": _upstream_metadata(
            source_function="resurfemg.postprocessing.quality_assessment.evaluate_respiratory_rates",
            operation="emg.evaluate_respiratory_rates",
            parameters={"minimum_fraction": minimum_fraction},
        ),
    }
