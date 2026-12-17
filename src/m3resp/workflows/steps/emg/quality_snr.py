"""Registered EMG quality workflow steps based on the baseline and the per-breath values.

``emg.snr_pseudo`` is a measurement: it gives an ``IntervalData`` and applies
no threshold. The other steps are checks: each gives one ``QualityFlag`` per
breath and adds the flags to ``session.quality``.
"""

from __future__ import annotations

from typing import Any

import m3resp.emg.processing as emg_processing
from m3resp.core.session import M3Session
from m3resp.emg.processing.quality import (
    DEFAULT_AUB_THRESHOLD,
    DEFAULT_AUB_THRESHOLD_FACTOR,
    DEFAULT_AUB_THRESHOLD_PERCENTILE,
    DEFAULT_AUB_WINDOW_SECONDS,
    DEFAULT_TIME_PRODUCT_LOWER_FACTOR,
    DEFAULT_TIME_PRODUCT_LOWER_PERCENTILE,
    DEFAULT_TIME_PRODUCT_UPPER_FACTOR,
    DEFAULT_TIME_PRODUCT_UPPER_PERCENTILE,
)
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
    _store_interval_data,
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
    description="EMG breaths with start and end, from an 'emg.onoffpeak_*' step.",
)

_BASELINE_INPUT = StepArtifact(
    name="baseline",
    artifact_type=EMG_SIGNAL,
    default_context_key="baseline",
    description="Baseline of the envelope from 'emg.moving_baseline' or 'emg.slopesum_baseline'.",
)


def _flags_output(name: str, description: str) -> tuple[StepArtifact, ...]:
    """The one ``quality_flag_list`` output of a check step."""

    return (
        StepArtifact(
            name=name, artifact_type="quality_flag_list", description=description
        ),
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
    "emg.snr_pseudo",
    reads={
        "envelope": "emg_envelope",
        "breaths": "emg_breath_events",
        "baseline": "baseline",
        "session": "session",
    },
    writes=("snr_pseudo",),
    summary="Compute a pseudo signal-to-noise ratio of each EMG breath.",
    description="Compute the ratio of the envelope at each breath peak to the median baseline over the breath (m3resp.emg.processing.snr_pseudo). A measurement: no threshold is applied.",
    category="quality",
    modality="emg",
    session_writes=("session.interval_data",),
    input_artifacts=(
        _ENVELOPE_INPUT,
        _BREATHS_INPUT,
        _BASELINE_INPUT,
        _SESSION_ARTIFACT,
    ),
    output_artifacts=(
        StepArtifact(
            name="snr_pseudo",
            artifact_type="interval_data",
            description="One pseudo signal-to-noise ratio per breath.",
        ),
    ),
    # No tunable parameter: the breaths and the baseline fix the windows.
    parameters_reviewed=True,
    record=True,
)
def snr_pseudo(
    envelope: Any, breaths: Any, baseline: Any, *, session: M3Session
) -> dict[str, Any]:
    """Compute a pseudo signal-to-noise ratio of each breath.

    Args:
        envelope (Any): The EMG envelope, a ``Signal``.
        breaths (Any): EMG breaths with start and end.
        baseline (Any): Baseline of the envelope, a ``Signal``.
        session (M3Session): Session that receives the result.

    Returns:
        dict[str, Any]: ``snr_pseudo``, an ``IntervalData``.

    Raises:
        TypeError: If an input has the wrong type.
        ValueError: If a breath has no start before its end.
    """

    step = "emg.snr_pseudo"
    breath_list = _as_breaths(breaths, name="breaths", step=step)
    _require_bounded(breath_list, step=step)
    data = emg_processing.snr_pseudo(
        _as_signal(envelope, name="envelope", step=step),
        breath_list,
        _as_signal(baseline, name="baseline", step=step),
    )
    return _store_interval_data(
        session,
        data,
        output="snr_pseudo",
        provenance=_provenance(step, "snr_pseudo", {}),
    )


@register_step(
    "emg.percentage_under_baseline",
    reads={
        "envelope": "emg_envelope",
        "breaths": "emg_breath_events",
        "baseline": "baseline",
        "session": "session",
    },
    writes=("percentage_under_baseline_flags",),
    summary="Check the share of each EMG breath's area that lies under the baseline.",
    description="Check, for each EMG breath, the area under the baseline in a window around it as a percentage of the breath's area (m3resp.emg.processing.percentage_under_baseline). A breath fails above 'aub_threshold'.",
    category="quality",
    modality="emg",
    session_writes=("session.quality",),
    input_artifacts=(
        _ENVELOPE_INPUT,
        _BREATHS_INPUT,
        _BASELINE_INPUT,
        _SESSION_ARTIFACT,
    ),
    parameters=(
        StepParameter(
            name="aub_window_seconds",
            value_type="number",
            default=DEFAULT_AUB_WINDOW_SECONDS,
            unit="s",
            minimum=0,
            description="Window around each breath searched for area under the baseline.",
        ),
        StepParameter(
            name="aub_threshold",
            value_type="number",
            default=DEFAULT_AUB_THRESHOLD,
            minimum=0,
            maximum=100,
            unit="%",
            description="Highest acceptable percentage under the baseline.",
        ),
    ),
    output_artifacts=_flags_output(
        "percentage_under_baseline_flags",
        "One QualityFlag per breath, with the percentage as its value.",
    ),
    record=True,
)
def percentage_under_baseline(
    envelope: Any,
    breaths: Any,
    baseline: Any,
    *,
    session: M3Session,
    aub_window_seconds: float = DEFAULT_AUB_WINDOW_SECONDS,
    aub_threshold: float = DEFAULT_AUB_THRESHOLD,
) -> dict[str, Any]:
    """Check the share of each breath's area that lies under the baseline.

    Args:
        envelope (Any): The EMG envelope, a ``Signal``.
        breaths (Any): EMG breaths with start and end.
        baseline (Any): Baseline of the envelope, a ``Signal``.
        session (M3Session): Session that receives the flags.
        aub_window_seconds (float): Window around each breath, in seconds.
        aub_threshold (float): Highest acceptable percentage.

    Returns:
        dict[str, Any]: ``percentage_under_baseline_flags``, one
            ``QualityFlag`` per breath.

    Raises:
        TypeError: If an input has the wrong type.
        ValueError: If a breath has no start before its end, or the window
            is not above 0.
    """

    step = "emg.percentage_under_baseline"
    _require_positive("aub_window_seconds", aub_window_seconds, step=step)
    breath_list = _as_breaths(breaths, name="breaths", step=step)
    _require_bounded(breath_list, step=step)
    captures: dict[str, Any] = {}
    flags = emg_processing.percentage_under_baseline(
        _as_signal(envelope, name="envelope", step=step),
        breath_list,
        _as_signal(baseline, name="baseline", step=step),
        aub_window_seconds=aub_window_seconds,
        aub_threshold=aub_threshold,
        captures=captures,
    )
    return _store_check(
        session,
        flags,
        output="percentage_under_baseline_flags",
        provenance=_provenance(
            step,
            "percentage_under_baseline",
            {
                "aub_window_seconds": aub_window_seconds,
                "aub_window_samples": captures.get("aub_window_samples"),
                "aub_threshold": aub_threshold,
            },
        ),
    )


@register_step(
    "emg.detect_local_high_aub",
    reads={"area_under_baseline": "area_under_baseline", "session": "session"},
    writes=("detect_local_high_aub_flags",),
    summary="Flag EMG breaths with a much larger area under the baseline than the rest.",
    description="Flag the EMG breaths whose area under the baseline is above 'threshold_factor' times the 'threshold_percentile' of all breaths (m3resp.emg.processing.detect_local_high_aub).",
    category="quality",
    modality="emg",
    session_writes=("session.quality",),
    input_artifacts=(
        StepArtifact(
            name="area_under_baseline",
            artifact_type="interval_data",
            default_context_key="area_under_baseline",
            description="Area under the baseline per breath, from 'emg.area_under_baseline'.",
        ),
        _SESSION_ARTIFACT,
    ),
    parameters=(
        StepParameter(
            name="threshold_percentile",
            value_type="number",
            default=DEFAULT_AUB_THRESHOLD_PERCENTILE,
            minimum=0,
            maximum=100,
            description="Percentile of the areas used as the reference.",
        ),
        StepParameter(
            name="threshold_factor",
            value_type="number",
            default=DEFAULT_AUB_THRESHOLD_FACTOR,
            minimum=0,
            description="A breath fails above this factor times the reference.",
        ),
    ),
    output_artifacts=_flags_output(
        "detect_local_high_aub_flags",
        "One QualityFlag per breath; the threshold used is the flag threshold.",
    ),
    record=True,
)
def detect_local_high_aub(
    area_under_baseline: Any,
    *,
    session: M3Session,
    threshold_percentile: float = DEFAULT_AUB_THRESHOLD_PERCENTILE,
    threshold_factor: float = DEFAULT_AUB_THRESHOLD_FACTOR,
) -> dict[str, Any]:
    """Flag breaths with a much larger area under the baseline than the rest.

    Args:
        area_under_baseline (Any): Area under the baseline per breath, an
            ``IntervalData``.
        session (M3Session): Session that receives the flags.
        threshold_percentile (float): Percentile of the areas used as the
            reference.
        threshold_factor (float): A breath fails above this factor times the
            reference.

    Returns:
        dict[str, Any]: ``detect_local_high_aub_flags``, one ``QualityFlag``
            per breath.

    Raises:
        TypeError: If ``area_under_baseline`` is not an ``IntervalData``.
    """

    step = "emg.detect_local_high_aub"
    flags = emg_processing.detect_local_high_aub(
        _as_interval_data(area_under_baseline, name="area_under_baseline", step=step),
        threshold_percentile=threshold_percentile,
        threshold_factor=threshold_factor,
    )
    return _store_check(
        session,
        flags,
        output="detect_local_high_aub_flags",
        provenance=_provenance(
            step,
            "detect_local_high_aub",
            {
                "threshold_percentile": threshold_percentile,
                "threshold_factor": threshold_factor,
            },
        ),
    )


@register_step(
    "emg.detect_extreme_time_products",
    reads={"time_product": "time_product", "session": "session"},
    writes=("detect_extreme_time_products_flags",),
    summary="Flag EMG breaths with an extreme time-product.",
    description="Flag the EMG breaths whose time-product is outside bounds taken from percentiles of all breaths (m3resp.emg.processing.detect_extreme_time_products).",
    category="quality",
    modality="emg",
    session_writes=("session.quality",),
    input_artifacts=(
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
            name="upper_percentile",
            value_type="number",
            default=DEFAULT_TIME_PRODUCT_UPPER_PERCENTILE,
            minimum=0,
            maximum=100,
            description="Percentile of the time-products used as the upper reference.",
        ),
        StepParameter(
            name="upper_factor",
            value_type="number",
            default=DEFAULT_TIME_PRODUCT_UPPER_FACTOR,
            minimum=0,
            description="Upper bound: this factor times the upper reference.",
        ),
        StepParameter(
            name="lower_percentile",
            value_type="number",
            default=DEFAULT_TIME_PRODUCT_LOWER_PERCENTILE,
            minimum=0,
            maximum=100,
            description="Percentile of the time-products used as the lower reference.",
        ),
        StepParameter(
            name="lower_factor",
            value_type="number",
            default=DEFAULT_TIME_PRODUCT_LOWER_FACTOR,
            minimum=0,
            description="Lower bound: this factor times the lower reference.",
        ),
    ),
    output_artifacts=_flags_output(
        "detect_extreme_time_products_flags",
        "One QualityFlag per breath; the bounds used are in the metadata.",
    ),
    record=True,
)
def detect_extreme_time_products(
    time_product: Any,
    *,
    session: M3Session,
    upper_percentile: float = DEFAULT_TIME_PRODUCT_UPPER_PERCENTILE,
    upper_factor: float = DEFAULT_TIME_PRODUCT_UPPER_FACTOR,
    lower_percentile: float = DEFAULT_TIME_PRODUCT_LOWER_PERCENTILE,
    lower_factor: float = DEFAULT_TIME_PRODUCT_LOWER_FACTOR,
) -> dict[str, Any]:
    """Flag breaths with an extreme time-product.

    Args:
        time_product (Any): Time-product per breath, an ``IntervalData``.
        session (M3Session): Session that receives the flags.
        upper_percentile (float): Percentile used as the upper reference.
        upper_factor (float): Upper bound as a factor of the upper reference.
        lower_percentile (float): Percentile used as the lower reference.
        lower_factor (float): Lower bound as a factor of the lower reference.

    Returns:
        dict[str, Any]: ``detect_extreme_time_products_flags``, one
            ``QualityFlag`` per breath.

    Raises:
        TypeError: If ``time_product`` is not an ``IntervalData``.
    """

    step = "emg.detect_extreme_time_products"
    flags = emg_processing.detect_extreme_time_products(
        _as_interval_data(time_product, name="time_product", step=step),
        upper_percentile=upper_percentile,
        upper_factor=upper_factor,
        lower_percentile=lower_percentile,
        lower_factor=lower_factor,
    )
    return _store_check(
        session,
        flags,
        output="detect_extreme_time_products_flags",
        provenance=_provenance(
            step,
            "detect_extreme_time_products",
            {
                "upper_percentile": upper_percentile,
                "upper_factor": upper_factor,
                "lower_percentile": lower_percentile,
                "lower_factor": lower_factor,
            },
        ),
    )
