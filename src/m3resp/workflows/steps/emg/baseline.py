"""Registered EMG baseline workflow steps.

Both steps take the envelope and give a ``baseline`` Signal with one value
per envelope sample. Breath detection measures peak prominence above it,
baseline-crossing onset/offset detection looks for where the envelope
crosses it, and several per-breath values are measured above or below it.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np

import m3resp.emg.processing as emg_processing
from m3resp.core.session import M3Session
from m3resp.emg.processing.shared import _require_integer_valued_sample_frequency
from m3resp.workflows.registry import StepArtifact, StepParameter, register_step

from ._shared import (
    _SESSION_ARTIFACT,
    EMG_SIGNAL,
    _as_signal,
    _require_positive,
    _step_provenance,
    _store_signal,
    _with_provenance,
)

_ENVELOPE_INPUT = StepArtifact(
    name="envelope",
    artifact_type=EMG_SIGNAL,
    default_context_key="emg_envelope",
    description="EMG envelope from 'emg.envelope'.",
)

_WINDOW_PARAMETERS = (
    StepParameter(
        name="window_seconds",
        value_type="number",
        default=7.5,
        unit="s",
        minimum=0,
        description="Length of the moving window.",
    ),
    StepParameter(
        name="step_seconds",
        value_type="number",
        default=0.2,
        unit="s",
        minimum=0,
        description="Time between updates of the moving baseline.",
    ),
    StepParameter(
        name="percentile",
        value_type="number",
        default=33.0,
        minimum=0,
        maximum=100,
        description="Percentile of the envelope in each window.",
    ),
)


def _samples(seconds: float, fs: int) -> int:
    """A duration in seconds as a number of samples, at least one."""

    return max(1, int(seconds * fs))


@register_step(
    "emg.moving_baseline",
    reads={"envelope": "emg_envelope", "session": "session"},
    writes=("baseline",),
    summary="Compute a moving-percentile baseline of the EMG envelope.",
    description="Compute a baseline of the EMG envelope as a percentile of the envelope in a moving window (m3resp.emg.processing.moving_baseline; Graßhoff et al. 2021).",
    category="preprocessing",
    modality="emg",
    session_writes=("session.signals",),
    alternatives=("emg.slopesum_baseline",),
    input_artifacts=(_ENVELOPE_INPUT, _SESSION_ARTIFACT),
    parameters=_WINDOW_PARAMETERS,
    output_artifacts=(
        StepArtifact(
            name="baseline",
            artifact_type=EMG_SIGNAL,
            description="The baseline as a Signal, one value per envelope sample, in the units of the envelope.",
        ),
    ),
    record=True,
)
def moving_baseline(
    envelope: Any,
    *,
    session: M3Session,
    window_seconds: float = 7.5,
    step_seconds: float = 0.2,
    percentile: float = 33.0,
) -> dict[str, Any]:
    """Compute a moving-percentile baseline of the EMG envelope.

    Args:
        envelope (Any): The EMG envelope, a ``Signal``.
        session (M3Session): Session that receives the baseline.
        window_seconds (float): Length of the moving window, in seconds.
        step_seconds (float): Time between updates, in seconds.
        percentile (float): Percentile of the envelope in each window, 0-100.

    Returns:
        dict[str, Any]: ``baseline``, a ``Signal`` named
            ``"<envelope>_moving_baseline"``.

    Raises:
        TypeError: If ``envelope`` is not a ``Signal``.
        ValueError: If a time is not above 0 or the percentile is not 0-100.
    """

    step = "emg.moving_baseline"
    trace = _as_signal(envelope, name="envelope", step=step)
    _require_positive("window_seconds", window_seconds, step=step)
    _require_positive("step_seconds", step_seconds, step=step)
    fs = _require_integer_valued_sample_frequency(trace.sample_frequency)
    window_samples = _samples(window_seconds, fs)
    step_samples = _samples(step_seconds, fs)
    provenance = _step_provenance(
        source_function="m3resp.emg.processing.moving_baseline",
        implementation="m3resp.emg.processing.baseline",
        operation=step,
        parameters={
            "envelope": trace.name,
            "window_seconds": window_seconds,
            "step_seconds": step_seconds,
            "percentile": percentile,
            "window_samples": window_samples,
            "step_samples": step_samples,
        },
    )
    baseline = _store_signal(
        session,
        _with_provenance(
            emg_processing.moving_baseline(
                trace,
                window_samples=window_samples,
                step_samples=step_samples,
                percentile=percentile,
            ),
            provenance,
        ),
    )
    return {"baseline": baseline, "_provenance": provenance}


@register_step(
    "emg.slopesum_baseline",
    reads={"envelope": "emg_envelope", "session": "session"},
    writes=("baseline", "baseline_captures"),
    summary="Compute a slope-sum baseline of the EMG envelope.",
    description="Compute a baseline of the EMG envelope from a percentile of the envelope plus its slope (m3resp.emg.processing.slopesum_baseline). It follows a drifting quiet level better than the moving baseline.",
    category="preprocessing",
    modality="emg",
    session_writes=("session.signals",),
    alternatives=("emg.moving_baseline",),
    input_artifacts=(_ENVELOPE_INPUT, _SESSION_ARTIFACT),
    parameters=(
        *_WINDOW_PARAMETERS,
        StepParameter(
            name="augmented_percentile",
            value_type="number",
            default=25.0,
            minimum=0,
            maximum=100,
            description="Percentile of the envelope plus its slope in each window; 1.2 times this value is the slope-sum baseline.",
        ),
        StepParameter(
            name="moving_average_seconds",
            value_type="number",
            default=0.5,
            unit="s",
            minimum=0,
            description="Smoothing window of the envelope slope.",
        ),
        StepParameter(
            name="percentile_window_seconds",
            value_type="number",
            default=1.0,
            unit="s",
            minimum=0,
            description="Time between updates of the slope-sum baseline.",
        ),
    ),
    output_artifacts=(
        StepArtifact(
            name="baseline",
            artifact_type=EMG_SIGNAL,
            description="The baseline as a Signal, one value per envelope sample, in the units of the envelope.",
        ),
        StepArtifact(
            name="baseline_captures",
            artifact_type="diagnostic_summary",
            description="In-between results: the moving baseline, and its running mean and running standard deviation, as Signals (moving_baseline, running_mean, running_std), and the settings in samples.",
        ),
    ),
    record=True,
)
def slopesum_baseline(
    envelope: Any,
    *,
    session: M3Session,
    window_seconds: float = 7.5,
    step_seconds: float = 0.2,
    percentile: float = 33.0,
    augmented_percentile: float = 25.0,
    moving_average_seconds: float = 0.5,
    percentile_window_seconds: float = 1.0,
) -> dict[str, Any]:
    """Compute a slope-sum baseline of the EMG envelope.

    The running mean and running standard deviation of the moving baseline
    are also added to ``session.signals``.

    Args:
        envelope (Any): The EMG envelope, a ``Signal``.
        session (M3Session): Session that receives the baseline.
        window_seconds (float): Length of the moving window, in seconds.
        step_seconds (float): Time between updates of the moving baseline.
        percentile (float): Percentile of the envelope in each window, 0-100.
        augmented_percentile (float): Percentile of the envelope plus its
            slope in each window, 0-100.
        moving_average_seconds (float): Smoothing window of the slope, in
            seconds.
        percentile_window_seconds (float): Time between updates of the
            slope-sum baseline, in seconds.

    Returns:
        dict[str, Any]: ``baseline``, a ``Signal`` named
            ``"<envelope>_slopesum_baseline"``, and ``baseline_captures``.

    Raises:
        TypeError: If ``envelope`` is not a ``Signal``.
        ValueError: If a time is not above 0 or a percentile is not 0-100.
    """

    step = "emg.slopesum_baseline"
    trace = _as_signal(envelope, name="envelope", step=step)
    for name, value in (
        ("window_seconds", window_seconds),
        ("step_seconds", step_seconds),
        ("moving_average_seconds", moving_average_seconds),
        ("percentile_window_seconds", percentile_window_seconds),
    ):
        _require_positive(name, value, step=step)
    fs = _require_integer_valued_sample_frequency(trace.sample_frequency)
    window_samples = _samples(window_seconds, fs)
    step_samples = _samples(step_seconds, fs)
    captures: dict[str, Any] = {}
    baseline = emg_processing.slopesum_baseline(
        trace,
        window_samples=window_samples,
        step_samples=step_samples,
        percentile=percentile,
        augmented_percentile=augmented_percentile,
        moving_average_samples=_samples(moving_average_seconds, fs),
        percentile_window_samples=_samples(percentile_window_seconds, fs),
        captures=captures,
    )
    provenance = _step_provenance(
        source_function="m3resp.emg.processing.slopesum_baseline",
        implementation="m3resp.emg.processing.baseline",
        operation=step,
        parameters={
            "envelope": trace.name,
            "window_seconds": window_seconds,
            "step_seconds": step_seconds,
            "percentile": percentile,
            "augmented_percentile": augmented_percentile,
            "moving_average_seconds": moving_average_seconds,
            "percentile_window_seconds": percentile_window_seconds,
            "window_samples": window_samples,
            "step_samples": step_samples,
            "moving_average_samples": captures.get("moving_average_samples"),
            "percentile_window_samples": captures.get("percentile_window_samples"),
        },
    )
    baseline = _store_signal(session, _with_provenance(baseline, provenance))
    for key in ("running_mean", "running_std"):
        captures[key] = _store_signal(
            session,
            replace(
                baseline,
                values=np.asarray(captures[key], dtype=float),
                name=f"{baseline.name}_{key}",
            ),
        )
    return {
        "baseline": baseline,
        "baseline_captures": captures,
        "_provenance": provenance,
    }
