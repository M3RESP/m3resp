"""Registered EMG quality workflow steps: breath shape, timing and rate checks.

``emg.evaluate_event_timing`` and ``emg.evaluate_respiratory_rates`` compare
the EMG breaths with the ventilator breaths. They stay in the EMG package
because they judge the EMG breath detection, with the ventilator as the
reference.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import m3resp.emg.processing as emg_processing
from m3resp.core.session import M3Session
from m3resp.data import ParameterResult
from m3resp.emg.processing.quality import (
    DEFAULT_BELL_THRESHOLD,
    DEFAULT_BELL_WINDOW_SECONDS,
    DEFAULT_MINIMUM_RESPIRATORY_FRACTION,
)
from m3resp.emg.processing.shared import _require_integer_valued_sample_frequency
from m3resp.modalities.names import normalize_modality
from m3resp.synchronization.start_times import on_clock_of
from m3resp.synchronization.sync_methods import warn_if_not_synchronized
from m3resp.workflows.registry import StepArtifact, StepParameter, register_step

from ._shared import (
    _SESSION_ARTIFACT,
    EMG_SIGNAL,
    _as_breaths,
    _as_interval_data,
    _as_signal,
    _require_bounded,
    _require_positive,
    _step_provenance,
    _store_check,
)

_ENVELOPE_INPUT = StepArtifact(
    name="envelope",
    artifact_type=EMG_SIGNAL,
    default_context_key="emg_envelope",
    description="EMG envelope from 'emg.envelope'.",
)

_BREATHS_INPUT = StepArtifact(
    name="breaths",
    artifact_type="breath_event_list",
    default_context_key="emg_breath_events",
    description="EMG breaths from 'emg.detect_breaths' or an 'emg.onoffpeak_*' step.",
)


def _provenance(step: str, function: str, parameters: dict[str, Any]) -> dict[str, Any]:
    """Provenance of a step computed by ``m3resp.emg.processing.<function>``."""

    return _step_provenance(
        source_function=f"m3resp.emg.processing.{function}",
        implementation="m3resp.emg.processing.quality",
        operation=step,
        parameters=parameters,
    )


@register_step(
    "emg.evaluate_bell_curve_error",
    reads={
        "envelope": "emg_envelope",
        "breaths": "emg_breath_events",
        "time_product": "time_product",
        "session": "session",
    },
    writes=("evaluate_bell_curve_error_flags",),
    summary="Check how well each EMG breath matches a bell curve.",
    description="Fit a bell curve to the envelope of each EMG breath and check the fit error as a percentage of the time-product (m3resp.emg.processing.evaluate_bell_curve_error; Warnaar et al. 2024). A breath fails above 'bell_threshold'.",
    category="quality",
    modality="emg",
    parameters_reviewed=True,
    session_writes=("session.quality",),
    input_artifacts=(
        _ENVELOPE_INPUT,
        StepArtifact(
            name="breaths",
            artifact_type="breath_event_list",
            default_context_key="emg_breath_events",
            description="EMG breaths with start and end, from an 'emg.onoffpeak_*' step.",
        ),
        StepArtifact(
            name="time_product",
            artifact_type="interval_data",
            default_context_key="time_product",
            description="Time-product per breath, from 'emg.time_product'.",
        ),
        _SESSION_ARTIFACT,
    ),
    parameters=(
        StepParameter(
            name="bell_window_seconds",
            value_type="number",
            default=DEFAULT_BELL_WINDOW_SECONDS,
            unit="s",
            minimum=0,
            description="Window around each breath in which the minimum of the envelope is found.",
            advanced=True,
        ),
        StepParameter(
            name="bell_threshold",
            value_type="number",
            default=DEFAULT_BELL_THRESHOLD,
            minimum=0,
            unit="%",
            description="Highest acceptable fit error, as a percentage of the time-product.",
        ),
    ),
    output_artifacts=(
        StepArtifact(
            name="evaluate_bell_curve_error_flags",
            artifact_type="quality_flag_list",
            description="One QualityFlag per breath, with the percentage error as its value and the fitted bell-curve parameters in the metadata.",
        ),
    ),
    record=True,
)
def evaluate_bell_curve_error(
    envelope: Any,
    breaths: Any,
    time_product: Any,
    *,
    session: M3Session,
    bell_window_seconds: float = DEFAULT_BELL_WINDOW_SECONDS,
    bell_threshold: float = DEFAULT_BELL_THRESHOLD,
) -> dict[str, Any]:
    """Check how well each breath matches a bell curve.

    Args:
        envelope (Any): The EMG envelope, a ``Signal``.
        breaths (Any): EMG breaths with start and end.
        time_product (Any): Time-product per breath, an ``IntervalData``.
        session (M3Session): Session that receives the flags.
        bell_window_seconds (float): Window around each breath for the
            envelope minimum, in seconds.
        bell_threshold (float): Highest acceptable fit error, in percent.

    Returns:
        dict[str, Any]: ``evaluate_bell_curve_error_flags``, one
            ``QualityFlag`` per breath.

    Raises:
        TypeError: If an input has the wrong type.
        ValueError: If a breath has no start before its end, or the window
            is not above 0.
    """

    step = "emg.evaluate_bell_curve_error"
    _require_positive("bell_window_seconds", bell_window_seconds, step=step)
    breath_list = _as_breaths(breaths, name="breaths", step=step)
    _require_bounded(breath_list, step=step)
    captures: dict[str, Any] = {}
    flags = emg_processing.evaluate_bell_curve_error(
        _as_signal(envelope, name="envelope", step=step),
        breath_list,
        _as_interval_data(time_product, name="time_product", step=step),
        bell_window_seconds=bell_window_seconds,
        bell_threshold=bell_threshold,
        captures=captures,
    )
    return _store_check(
        session,
        flags,
        output="evaluate_bell_curve_error_flags",
        provenance=_provenance(
            step,
            "evaluate_bell_curve_error",
            {
                "bell_window_seconds": bell_window_seconds,
                "bell_window_samples": captures.get("bell_window_samples"),
                "bell_threshold": bell_threshold,
            },
        ),
    )


@register_step(
    "emg.evaluate_event_timing",
    reads={
        "breaths": "emg_breath_events",
        "ventilator_breaths": "ventilator_breath_events",
        "session": "session",
    },
    writes=("evaluate_event_timing_flags",),
    summary="Check that each EMG breath peak comes before its ventilator breath peak.",
    description="Pair each EMG breath with the nearest ventilator breath whose peak is within 'pairing_tolerance_seconds', by default half the median ventilator breath period (m3resp.emg.processing.pair_breaths_by_time), and check that the EMG peak comes before the ventilator peak by 'min_delta' to 'max_delta' seconds (m3resp.emg.processing.evaluate_event_timing). The ventilator breaths are moved to the EMG clock with the start times of the session; warns when the recordings were never synchronized. Breaths left without a partner give one 'evaluate_event_timing_unpaired' warning flag.",
    category="quality",
    modality="emg",
    parameters_reviewed=True,
    session_reads=("session.start_times", "session.sync_methods"),
    session_writes=("session.quality",),
    input_artifacts=(
        _BREATHS_INPUT,
        StepArtifact(
            name="ventilator_breaths",
            artifact_type="breath_event_list",
            default_context_key="ventilator_breath_events",
            description="Ventilator breaths, from 'ventilator.normalize_breaths'.",
        ),
        _SESSION_ARTIFACT,
    ),
    parameters=(
        StepParameter(
            name="min_delta",
            value_type="number",
            default=0.0,
            unit="s",
            description="Shortest time by which the EMG peak must come before the ventilator peak.",
        ),
        StepParameter(
            name="max_delta",
            value_type="number",
            required=False,
            default=None,
            unit="s",
            description="Longest time by which the EMG peak may come before the ventilator peak. Leave empty for no limit.",
        ),
        StepParameter(
            name="pairing_tolerance_seconds",
            value_type="number",
            required=False,
            default=None,
            unit="s",
            description="Largest time between the peaks of an EMG breath and the ventilator breath it is paired with. Leave empty for half the median ventilator breath period. Breaths without a partner within it are not checked.",
        ),
    ),
    output_artifacts=(
        StepArtifact(
            name="evaluate_event_timing_flags",
            artifact_type="quality_flag_list",
            description="One QualityFlag per pair of breaths, with the time between the peaks (s) as its value, plus one warning flag when some breaths had no partner.",
        ),
    ),
    record=True,
)
def evaluate_event_timing(
    breaths: Any,
    ventilator_breaths: Any,
    *,
    session: M3Session,
    min_delta: float = 0.0,
    max_delta: float | None = None,
    pairing_tolerance_seconds: float | None = None,
) -> dict[str, Any]:
    """Check that each EMG breath peak comes before its ventilator breath peak.

    Args:
        breaths (Any): EMG breaths, a list of ``BreathEvent``s.
        ventilator_breaths (Any): Ventilator breaths, a list of
            ``BreathEvent``s, each on the clock of its modality.
        session (M3Session): Session with the start times, that receives
            the flags.
        min_delta (float): Shortest lead of the EMG peak, in seconds.
        max_delta (float | None): Longest lead of the EMG peak, in seconds;
            None sets no limit.
        pairing_tolerance_seconds (float | None): Largest time between the
            peaks of a pair, in seconds. Each EMG breath is paired with the
            nearest unused ventilator breath within it. None uses half the
            median ventilator breath period.

    Returns:
        dict[str, Any]: ``evaluate_event_timing_flags``.

    Raises:
        TypeError: If an input has the wrong type.
        ValueError: If `pairing_tolerance_seconds` is negative.

    Warns:
        UnsynchronizedDataWarning: When breaths of another modality are used
            and the recordings were never synchronized.
    """

    step = "emg.evaluate_event_timing"
    emg_breaths = _as_breaths(breaths, name="breaths", step=step)
    reference = _as_breaths(ventilator_breaths, name="ventilator_breaths", step=step)
    modalities = sorted(
        {normalize_modality(breath.modality) for breath in [*emg_breaths, *reference]}
    )
    if any(modality != "emg" for modality in modalities):
        warn_if_not_synchronized(session, ["emg", *modalities], action=step)
    # Both lists on the EMG clock: the EMG breaths keep their times.
    emg_on_clock = on_clock_of(session, emg_breaths, "emg")
    reference_on_clock = on_clock_of(session, reference, "emg")

    pairing: dict[str, Any] = {}
    paired_emg, paired_reference = emg_processing.pair_breaths_by_time(
        emg_on_clock,
        reference_on_clock,
        time_tolerance=pairing_tolerance_seconds,
        captures=pairing,
    )
    flags = emg_processing.evaluate_event_timing(
        paired_emg,
        paired_reference,
        min_delta=min_delta,
        max_delta=max_delta,
    )
    unpaired_emg = pairing["unpaired_first"]
    unpaired_reference = pairing["unpaired_second"]
    if unpaired_emg or unpaired_reference:
        flags.append(
            emg_processing.unpaired_breaths_flag(
                unpaired_emg,
                unpaired_reference,
                time_tolerance=pairing["time_tolerance"],
            )
        )
    return _store_check(
        session,
        flags,
        output="evaluate_event_timing_flags",
        provenance=_provenance(
            step,
            "evaluate_event_timing",
            {
                "min_delta": min_delta,
                "max_delta": max_delta,
                "pairing_tolerance_seconds": pairing["time_tolerance"],
                "paired_breaths": len(paired_emg),
                "unpaired_emg_breaths": len(unpaired_emg),
                "unpaired_ventilator_breaths": len(unpaired_reference),
            },
        ),
    )


def _median_rate(rate: Any, *, step: str) -> float:
    """The ventilator respiratory rate in breaths/min, from the forms steps give it in.

    Accepts a number in breaths/min, a ``(median, rates)`` pair in
    breaths/min, or the ``ParameterResult`` of ``ventilator.respiratory_rate``
    (in Hz).
    """
    value: float | None
    if isinstance(rate, ParameterResult):
        value = None if rate.value is None else float(rate.value) * 60.0
    elif isinstance(rate, Sequence) and not isinstance(rate, (str, bytes)):
        value = rate[0] if len(rate) else None
    else:
        value = rate
    try:
        if value is None:
            raise TypeError
        median = float(value)
    except (TypeError, ValueError):
        msg = (
            f"{step}: 'ventilator_respiratory_rate' must be a rate in "
            f"breaths/min, got {type(rate).__name__}."
        )
        raise TypeError(msg) from None
    if not math.isfinite(median) or median <= 0:
        msg = (
            f"{step}: the ventilator respiratory rate is {median}; it must be above 0."
        )
        raise ValueError(msg)
    return median


@register_step(
    "emg.evaluate_respiratory_rates",
    reads={
        "envelope": "emg_envelope",
        "breaths": "emg_breath_events",
        "ventilator_respiratory_rate": "ventilator_respiratory_rate",
        "session": "session",
    },
    writes=("evaluate_respiratory_rates_flag",),
    summary="Check how many breaths the EMG found compared with the ventilator rate.",
    description="Check that the number of EMG breaths is at least 'minimum_fraction' of the number the ventilator respiratory rate gives over the recording (m3resp.emg.processing.evaluate_respiratory_rates).",
    category="quality",
    modality="emg",
    session_writes=("session.quality",),
    input_artifacts=(
        StepArtifact(
            name="envelope",
            artifact_type=EMG_SIGNAL,
            default_context_key="emg_envelope",
            description="EMG envelope from 'emg.envelope', for the length of the recording.",
        ),
        _BREATHS_INPUT,
        StepArtifact(
            name="ventilator_respiratory_rate",
            artifact_type="parameter_result",
            default_context_key="ventilator_respiratory_rate",
            unit="Hz",
            description="Ventilator respiratory rate, the ParameterResult in Hz of 'ventilator.respiratory_rate'.",
        ),
        _SESSION_ARTIFACT,
    ),
    parameters=(
        StepParameter(
            name="minimum_fraction",
            value_type="number",
            default=DEFAULT_MINIMUM_RESPIRATORY_FRACTION,
            minimum=0,
            maximum=1,
            description="Lowest acceptable fraction of the expected breaths found in the EMG.",
        ),
    ),
    output_artifacts=(
        StepArtifact(
            name="evaluate_respiratory_rates_flag",
            artifact_type="quality_flag",
            description="One QualityFlag for the recording, with the fraction found as its value.",
        ),
    ),
    record=True,
)
def evaluate_respiratory_rates(
    envelope: Any,
    breaths: Any,
    ventilator_respiratory_rate: Any,
    *,
    session: M3Session,
    minimum_fraction: float = DEFAULT_MINIMUM_RESPIRATORY_FRACTION,
) -> dict[str, Any]:
    """Check how many breaths the EMG found compared with the ventilator rate.

    Args:
        envelope (Any): The EMG envelope, a ``Signal``; its duration is the
            length of the recording.
        breaths (Any): EMG breaths, a list of ``BreathEvent``s.
        ventilator_respiratory_rate (Any): The ventilator rate: the
            ``ParameterResult`` in Hz of ``ventilator.respiratory_rate``, or
            a number (or ``(median, rates)`` pair) in breaths/min.
        session (M3Session): Session that receives the flag.
        minimum_fraction (float): Lowest acceptable fraction found.

    Returns:
        dict[str, Any]: ``evaluate_respiratory_rates_flag``, a
            ``QualityFlag``.

    Raises:
        TypeError: If an input has the wrong type.
        ValueError: If the ventilator rate is not above 0.
    """

    step = "emg.evaluate_respiratory_rates"
    trace = _as_signal(envelope, name="envelope", step=step)
    rate = _median_rate(ventilator_respiratory_rate, step=step)
    fs = _require_integer_valued_sample_frequency(trace.sample_frequency)
    duration_seconds = len(trace.values) / fs
    provenance = _provenance(
        step,
        "evaluate_respiratory_rates",
        {
            "minimum_fraction": minimum_fraction,
            "ventilator_respiratory_rate": rate,
            "duration_seconds": duration_seconds,
        },
    )
    flag = emg_processing.evaluate_respiratory_rates(
        _as_breaths(breaths, name="breaths", step=step),
        duration_seconds,
        rate,
        minimum_fraction=minimum_fraction,
    )
    flag.metadata.update(provenance)
    session.quality.add(flag)
    return {"evaluate_respiratory_rates_flag": flag, "_provenance": provenance}
