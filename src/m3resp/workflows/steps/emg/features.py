"""Registered EMG per-breath feature workflow steps.

Each step gives an ``IntervalData`` with one value per breath, stored with
its ``BreathEvent``, and adds it to ``session.interval_data``. The values
are computed by ``m3resp.emg.processing.features``. Time-to-peak,
pseudo-slope, time-product and area-under-baseline use the window from the
start to the end of each breath, so they need the breaths of an
``emg.onoffpeak_*`` step. ``emg.respiratory_rate`` gives one
``ParameterResult`` in Hz instead, as the EIT respiratory rate, and adds it
to ``session.parameter_results``.
"""

from __future__ import annotations

from typing import Any

import m3resp.emg.processing as emg_processing
from m3resp.core.session import M3Session
from m3resp.emg.processing.features import (
    DEFAULT_AUB_WINDOW_SECONDS,
    DEFAULT_RR_OUTLIER_FACTOR,
    DEFAULT_RR_OUTLIER_PERCENTILE,
)
from m3resp.workflows.registry import StepArtifact, StepParameter, register_step

from ._shared import (
    _SESSION_ARTIFACT,
    EMG_SIGNAL,
    _as_breaths,
    _as_optional_signal,
    _as_signal,
    _require_bounded,
    _require_positive,
    _step_provenance,
    _store_interval_data,
    _store_parameter,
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

_BOUNDED_BREATHS_INPUT = StepArtifact(
    name="breaths",
    artifact_type="breath_event_list",
    default_context_key="emg_breath_events",
    description="EMG breaths with start and end, from an 'emg.onoffpeak_*' step.",
)


def _baseline_input(*, required: bool) -> StepArtifact:
    """The ``baseline`` input of a feature step."""

    return StepArtifact(
        name="baseline",
        artifact_type=EMG_SIGNAL,
        required=required,
        default_context_key="baseline",
        description=(
            "Baseline of the envelope from 'emg.moving_baseline' or "
            "'emg.slopesum_baseline'."
            + ("" if required else " Without it, values are measured from zero.")
        ),
    )


_SMOOTH_PARAMETER = StepParameter(
    name="smooth",
    value_type="boolean",
    default=True,
    description="Smooth the envelope before finding the peak in each breath window.",
    advanced=True,
)


def _provenance(step: str, function: str, parameters: dict[str, Any]) -> dict[str, Any]:
    """Provenance of a feature step computed by ``m3resp.emg.processing.<function>``."""

    return _step_provenance(
        source_function=f"m3resp.emg.processing.{function}",
        implementation="m3resp.emg.processing.features",
        operation=step,
        parameters=parameters,
    )


def _output(name: str, unit: str | None, description: str) -> tuple[StepArtifact, ...]:
    """The one ``interval_data`` output of a feature step."""

    return (
        StepArtifact(
            name=name,
            artifact_type="interval_data",
            unit=unit,
            description=description,
        ),
    )


@register_step(
    "emg.time_to_peak",
    reads={
        "envelope": "emg_envelope",
        "breaths": "emg_breath_events",
        "session": "session",
    },
    writes=("time_to_peak",),
    summary="Compute the time from the start of each EMG breath to its peak.",
    description="Compute the time from the start (onset) of each EMG breath to the envelope peak (m3resp.emg.processing.time_to_peak).",
    category="features",
    modality="emg",
    parameters_reviewed=True,
    session_writes=("session.interval_data",),
    input_artifacts=(_ENVELOPE_INPUT, _BOUNDED_BREATHS_INPUT, _SESSION_ARTIFACT),
    parameters=(_SMOOTH_PARAMETER,),
    output_artifacts=_output(
        "time_to_peak",
        "s",
        "One time-to-peak per breath, in seconds; the time as a percentage of the breath is in the metadata.",
    ),
    record=True,
)
def time_to_peak(
    envelope: Any, breaths: Any, *, session: M3Session, smooth: bool = True
) -> dict[str, Any]:
    """Compute the time from the start of each breath to its peak.

    Args:
        envelope (Any): The EMG envelope, a ``Signal``.
        breaths (Any): EMG breaths with start and end.
        session (M3Session): Session that receives the result.
        smooth (bool): Smooth the envelope before finding the peak.

    Returns:
        dict[str, Any]: ``time_to_peak``, an ``IntervalData``.

    Raises:
        TypeError: If an input has the wrong type.
        ValueError: If a breath has no start before its end.
    """

    step = "emg.time_to_peak"
    breath_list = _as_breaths(breaths, name="breaths", step=step)
    _require_bounded(breath_list, step=step)
    data = emg_processing.time_to_peak(
        _as_signal(envelope, name="envelope", step=step), breath_list, smooth=smooth
    )
    return _store_interval_data(
        session,
        data,
        output="time_to_peak",
        provenance=_provenance(step, "time_to_peak", {"smooth": smooth}),
    )


@register_step(
    "emg.pseudo_slope",
    reads={
        "envelope": "emg_envelope",
        "breaths": "emg_breath_events",
        "session": "session",
    },
    writes=("pseudo_slope",),
    summary="Compute the pseudo-slope (rise rate) of each EMG breath.",
    description="Compute the rise rate of each EMG breath: the peak height over the time to peak (m3resp.emg.processing.pseudo_slope).",
    category="features",
    modality="emg",
    parameters_reviewed=True,
    session_writes=("session.interval_data",),
    input_artifacts=(_ENVELOPE_INPUT, _BOUNDED_BREATHS_INPUT, _SESSION_ARTIFACT),
    parameters=(_SMOOTH_PARAMETER,),
    output_artifacts=_output(
        "pseudo_slope",
        None,
        "One pseudo-slope per breath, in the unit of the envelope per second.",
    ),
    record=True,
)
def pseudo_slope(
    envelope: Any, breaths: Any, *, session: M3Session, smooth: bool = True
) -> dict[str, Any]:
    """Compute the pseudo-slope (rise rate) of each breath.

    Args:
        envelope (Any): The EMG envelope, a ``Signal``.
        breaths (Any): EMG breaths with start and end.
        session (M3Session): Session that receives the result.
        smooth (bool): Smooth the envelope before finding the peak.

    Returns:
        dict[str, Any]: ``pseudo_slope``, an ``IntervalData``.

    Raises:
        TypeError: If an input has the wrong type.
        ValueError: If a breath has no start before its end.
    """

    step = "emg.pseudo_slope"
    breath_list = _as_breaths(breaths, name="breaths", step=step)
    _require_bounded(breath_list, step=step)
    data = emg_processing.pseudo_slope(
        _as_signal(envelope, name="envelope", step=step), breath_list, smooth=smooth
    )
    return _store_interval_data(
        session,
        data,
        output="pseudo_slope",
        provenance=_provenance(step, "pseudo_slope", {"smooth": smooth}),
    )


@register_step(
    "emg.amplitude",
    reads={
        "envelope": "emg_envelope",
        "breaths": "emg_breath_events",
        "baseline": "baseline",
        "session": "session",
    },
    optional_reads=("baseline",),
    writes=("amplitude",),
    summary="Compute the envelope amplitude above the baseline at each EMG breath peak.",
    description="Compute the envelope at each EMG breath peak, above the baseline when one is connected (m3resp.emg.processing.amplitude).",
    category="features",
    modality="emg",
    parameters_reviewed=True,
    session_writes=("session.interval_data",),
    input_artifacts=(
        _ENVELOPE_INPUT,
        _BREATHS_INPUT,
        _baseline_input(required=False),
        _SESSION_ARTIFACT,
    ),
    output_artifacts=_output(
        "amplitude",
        None,
        "One amplitude per breath, in the unit of the envelope.",
    ),
    record=True,
)
def amplitude(
    envelope: Any, breaths: Any, *, session: M3Session, baseline: Any = None
) -> dict[str, Any]:
    """Compute the envelope amplitude above the baseline at each breath peak.

    Args:
        envelope (Any): The EMG envelope, a ``Signal``.
        breaths (Any): EMG breaths.
        session (M3Session): Session that receives the result.
        baseline (Any): Baseline of the envelope, a ``Signal``; None measures
            from zero.

    Returns:
        dict[str, Any]: ``amplitude``, an ``IntervalData``.

    Raises:
        TypeError: If an input has the wrong type.
    """

    step = "emg.amplitude"
    baseline_signal = _as_optional_signal(baseline, name="baseline", step=step)
    data = emg_processing.amplitude(
        _as_signal(envelope, name="envelope", step=step),
        _as_breaths(breaths, name="breaths", step=step),
        baseline_signal,
    )
    return _store_interval_data(
        session,
        data,
        output="amplitude",
        provenance=_provenance(
            step,
            "amplitude",
            {"baseline": None if baseline_signal is None else baseline_signal.name},
        ),
    )


@register_step(
    "emg.time_product",
    reads={
        "envelope": "emg_envelope",
        "breaths": "emg_breath_events",
        "baseline": "baseline",
        "session": "session",
    },
    optional_reads=("baseline",),
    writes=("time_product",),
    summary="Compute the EMG time-product (area above the baseline) of each breath.",
    description="Integrate the envelope above the baseline from the start to the end of each EMG breath (m3resp.emg.processing.time_product).",
    category="features",
    modality="emg",
    parameters_reviewed=True,
    session_writes=("session.interval_data",),
    input_artifacts=(
        _ENVELOPE_INPUT,
        _BOUNDED_BREATHS_INPUT,
        _baseline_input(required=False),
        _SESSION_ARTIFACT,
    ),
    output_artifacts=_output(
        "time_product",
        None,
        "One time-product per breath, in the unit of the envelope times seconds.",
    ),
    record=True,
)
def time_product(
    envelope: Any, breaths: Any, *, session: M3Session, baseline: Any = None
) -> dict[str, Any]:
    """Compute the time-product (area above the baseline) of each breath.

    Args:
        envelope (Any): The EMG envelope, a ``Signal``.
        breaths (Any): EMG breaths with start and end.
        session (M3Session): Session that receives the result.
        baseline (Any): Baseline of the envelope, a ``Signal``; None
            integrates from zero.

    Returns:
        dict[str, Any]: ``time_product``, an ``IntervalData``.

    Raises:
        TypeError: If an input has the wrong type.
        ValueError: If a breath has no start before its end.
    """

    step = "emg.time_product"
    breath_list = _as_breaths(breaths, name="breaths", step=step)
    _require_bounded(breath_list, step=step)
    baseline_signal = _as_optional_signal(baseline, name="baseline", step=step)
    data = emg_processing.time_product(
        _as_signal(envelope, name="envelope", step=step), breath_list, baseline_signal
    )
    return _store_interval_data(
        session,
        data,
        output="time_product",
        provenance=_provenance(
            step,
            "time_product",
            {"baseline": None if baseline_signal is None else baseline_signal.name},
        ),
    )


@register_step(
    "emg.area_under_baseline",
    reads={
        "envelope": "emg_envelope",
        "breaths": "emg_breath_events",
        "baseline": "baseline",
        "session": "session",
    },
    writes=("area_under_baseline",),
    summary="Compute the EMG area under the baseline around each breath.",
    description="Compute the area between the baseline and the envelope where the envelope is below the baseline, in a window around each EMG breath (m3resp.emg.processing.area_under_baseline).",
    category="features",
    modality="emg",
    session_writes=("session.interval_data",),
    input_artifacts=(
        _ENVELOPE_INPUT,
        _BOUNDED_BREATHS_INPUT,
        _baseline_input(required=True),
        _SESSION_ARTIFACT,
    ),
    parameters=(
        StepParameter(
            name="window_seconds",
            value_type="number",
            default=DEFAULT_AUB_WINDOW_SECONDS,
            unit="s",
            minimum=0,
            description="Window around each breath searched for area under the baseline.",
        ),
    ),
    output_artifacts=_output(
        "area_under_baseline",
        None,
        "One area under the baseline per breath, in the unit of the envelope times seconds; the reference values are in the metadata.",
    ),
    record=True,
)
def area_under_baseline(
    envelope: Any,
    breaths: Any,
    baseline: Any,
    *,
    session: M3Session,
    window_seconds: float = DEFAULT_AUB_WINDOW_SECONDS,
) -> dict[str, Any]:
    """Compute the area under the baseline around each breath.

    Args:
        envelope (Any): The EMG envelope, a ``Signal``.
        breaths (Any): EMG breaths with start and end.
        baseline (Any): Baseline of the envelope, a ``Signal``.
        session (M3Session): Session that receives the result.
        window_seconds (float): Window around each breath, in seconds.

    Returns:
        dict[str, Any]: ``area_under_baseline``, an ``IntervalData``.

    Raises:
        TypeError: If an input has the wrong type.
        ValueError: If a breath has no start before its end, or the window
            is not above 0.
    """

    step = "emg.area_under_baseline"
    _require_positive("window_seconds", window_seconds, step=step)
    breath_list = _as_breaths(breaths, name="breaths", step=step)
    _require_bounded(breath_list, step=step)
    captures: dict[str, Any] = {}
    data = emg_processing.area_under_baseline(
        _as_signal(envelope, name="envelope", step=step),
        breath_list,
        _as_signal(baseline, name="baseline", step=step),
        aub_window_seconds=window_seconds,
        captures=captures,
    )
    return _store_interval_data(
        session,
        data,
        output="area_under_baseline",
        provenance=_provenance(
            step,
            "area_under_baseline",
            {
                "window_seconds": window_seconds,
                "window_samples": captures.get("aub_window_samples"),
            },
        ),
    )


@register_step(
    "emg.respiratory_rate",
    reads={
        "envelope": "emg_envelope",
        "breaths": "emg_breath_events",
        "session": "session",
    },
    writes=("respiratory_rate",),
    summary="Compute the respiratory rate of the EMG breaths.",
    description="Compute the median breath-to-breath respiratory rate of the EMG breath peaks, in Hz, leaving out gaps far longer than usual (m3resp.emg.processing.respiratory_rate). One ParameterResult, as the EIT respiratory rate.",
    category="parameters",
    modality="emg",
    parameters_reviewed=True,
    session_writes=("session.parameter_results",),
    input_artifacts=(_ENVELOPE_INPUT, _BREATHS_INPUT, _SESSION_ARTIFACT),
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
            name="respiratory_rate",
            artifact_type="parameter_result",
            unit="Hz",
            description="The respiratory rate of the EMG breaths, one ParameterResult in Hz.",
        ),
    ),
    record=True,
)
def respiratory_rate(
    envelope: Any,
    breaths: Any,
    *,
    session: M3Session,
    outlier_percentile: float = DEFAULT_RR_OUTLIER_PERCENTILE,
    outlier_factor: float = DEFAULT_RR_OUTLIER_FACTOR,
) -> dict[str, Any]:
    """Compute the respiratory rate of the EMG breaths, in Hz.

    Args:
        envelope (Any): The EMG envelope, a ``Signal`` (for the sample
            frequency and the names).
        breaths (Any): EMG breaths.
        session (M3Session): Session that receives the result.
        outlier_percentile (float): Percentile of the gaps used as the
            outlier reference.
        outlier_factor (float): Gaps longer than this factor times the
            reference are left out.

    Returns:
        dict[str, Any]: ``respiratory_rate``, a ``ParameterResult`` in Hz.

    Raises:
        TypeError: If an input has the wrong type.
    """

    step = "emg.respiratory_rate"
    data = emg_processing.respiratory_rate(
        _as_signal(envelope, name="envelope", step=step),
        _as_breaths(breaths, name="breaths", step=step),
        outlier_percentile=outlier_percentile,
        outlier_factor=outlier_factor,
    )
    return _store_parameter(
        session,
        data,
        output="respiratory_rate",
        provenance=_provenance(
            step,
            "respiratory_rate",
            {
                "outlier_percentile": outlier_percentile,
                "outlier_factor": outlier_factor,
            },
        ),
    )
