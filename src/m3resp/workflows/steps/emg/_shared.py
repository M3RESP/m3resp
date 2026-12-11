"""Shared helpers for the registered EMG workflow step modules.

The EMG steps pass m3resp data between each other, as the EIT steps do: a
``Signal`` for each trace (raw channel, filtered, ECG-cleaned, envelope,
baseline), a list of ``Event``s for the ECG peaks, a list of
``BreathEvent``s for the breaths, an ``IntervalData`` for each per-breath
value and a list of ``QualityFlag``s for each check. The array math is done
by ``m3resp.emg.processing``.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import replace
from typing import Any

from m3resp.core.session import M3Session
from m3resp.data import BreathEvent, IntervalData, ParameterResult, QualityFlag, Signal
from m3resp.data.events import Event
from m3resp.workflows.registry import StepArtifact

#: Artifact type of an EMG trace (a ``Signal`` with one value per sample).
EMG_SIGNAL = "emg_signal"

#: Keys of ``session.processed["emg"]``, as `M3Session.preprocess_emg` fills it.
_PROCESSED_KEYS = (
    "raw",
    "filtered",
    "ecg_cleaned",
    "envelope",
    "ecg_peaks",
    "captures",
)

_SESSION_ARTIFACT = StepArtifact(
    name="session",
    artifact_type="m3session",
    default_context_key="session",
    description="Backing M3Session the step reads from and/or records provenance onto.",
    public=False,
)


def _as_signal(value: Any, *, name: str, step: str) -> Signal:
    """Return a step input that must be a ``Signal``.

    Raises:
        TypeError: If ``value`` is not a ``Signal``.
    """

    if not isinstance(value, Signal):
        msg = f"{step}: '{name}' must be an m3resp Signal, got {type(value).__name__}."
        raise TypeError(msg)
    return value


def _as_optional_signal(value: Any, *, name: str, step: str) -> Signal | None:
    """Return a step input that is a ``Signal`` or None."""

    return None if value is None else _as_signal(value, name=name, step=step)


def _as_breaths(value: Any, *, name: str, step: str) -> list[BreathEvent]:
    """Return a step input of breaths as a list of ``BreathEvent``s.

    Accepts a sequence of ``BreathEvent``s or an ``IntervalData`` whose
    intervals are breaths (for example a per-breath feature).

    Raises:
        TypeError: If ``value`` holds anything other than breaths.
    """

    items = value.intervals if isinstance(value, IntervalData) else value
    if not isinstance(items, Iterable) or isinstance(items, (str, bytes)):
        msg = (
            f"{step}: '{name}' must be a list of BreathEvents, got "
            f"{type(value).__name__}."
        )
        raise TypeError(msg)
    breaths = list(items)
    for breath in breaths:
        if not isinstance(breath, BreathEvent):
            msg = (
                f"{step}: '{name}' must hold BreathEvents, got {type(breath).__name__}."
            )
            raise TypeError(msg)
    return breaths


def _as_events(value: Any, *, name: str, step: str) -> list[Event]:
    """Return a step input of point events (such as ECG peaks) as a list.

    Raises:
        TypeError: If ``value`` holds anything other than ``Event``s.
    """

    if not isinstance(value, Iterable) or isinstance(value, (str, bytes)):
        msg = f"{step}: '{name}' must be a list of Events, got {type(value).__name__}."
        raise TypeError(msg)
    events = list(value)
    for event in events:
        if not isinstance(event, Event):
            msg = f"{step}: '{name}' must hold Events, got {type(event).__name__}."
            raise TypeError(msg)
    return events


def _as_interval_data(value: Any, *, name: str, step: str) -> IntervalData:
    """Return a step input that must be an ``IntervalData``.

    Raises:
        TypeError: If ``value`` is not an ``IntervalData``.
    """

    if not isinstance(value, IntervalData):
        msg = (
            f"{step}: '{name}' must be an m3resp IntervalData (one value per "
            f"breath), got {type(value).__name__}."
        )
        raise TypeError(msg)
    return value


def _require_bounded(breaths: Sequence[BreathEvent], *, step: str) -> None:
    """Raise ValueError unless every breath has a start before its end.

    Breaths from ``emg.detect_breaths`` start and end at their peak until an
    onset/offset step measures them; a value over the breath window would
    then cover no samples.
    """

    for breath in breaths:
        if (
            breath.start_index is None
            or breath.end_index is None
            or breath.end_index <= breath.start_index
        ):
            msg = (
                f"{step} needs breaths with a start before the end; run "
                "'emg.onoffpeak_baseline_crossing' or "
                "'emg.onoffpeak_slope_extrapolation' after 'emg.detect_breaths'."
            )
            raise ValueError(msg)


def _require_positive(name: str, value: float, *, step: str) -> None:
    """Raise ValueError unless ``value`` is a finite number above 0."""

    if not math.isfinite(float(value)) or value <= 0:
        msg = f"{step}: {name} must be a finite number above 0; got {value!r}."
        raise ValueError(msg)


def _step_provenance(
    *,
    source_function: str,
    operation: str,
    parameters: dict[str, Any],
    implementation: str,
    source_package: str = "m3resp",
) -> dict[str, Any]:
    """The provenance details an EMG step returns under ``"_provenance"``.

    The same fields as the EIT steps: which package, module
    (``implementation``) and function computed the value, the settings used,
    and the step name.
    """

    return {
        "source_package": source_package,
        "source_function": source_function,
        "implementation": implementation,
        "parameters": parameters,
        "operation": operation,
    }


def _with_provenance(
    signal: Signal, provenance: dict[str, Any], *, name: str | None = None
) -> Signal:
    """A copy of ``signal`` with the step provenance added to its metadata.

    ``name`` renames the copy; None keeps the name.
    """

    return replace(
        signal,
        name=signal.name if name is None else name,
        metadata={**signal.metadata, **provenance},
    )


def _store_signal(session: M3Session, signal: Signal) -> Signal:
    """Add an EMG signal to ``session.signals``, replacing one with its name."""

    session.signals.items[:] = [
        existing
        for existing in session.signals.items
        if not (existing.modality == signal.modality and existing.name == signal.name)
    ]
    session.signals.add(signal)
    return signal


def _update_processed_emg(session: M3Session, **items: Any) -> None:
    """Update ``session.processed["emg"]`` with the traces a step made.

    The dictionary has the keys of `M3Session.preprocess_emg`
    (``raw``, ``filtered``, ``ecg_cleaned``, ``envelope``, ``ecg_peaks``,
    ``captures``), so
    the session summary and the export read the step results as they read
    those of ``preprocess_emg``. A new trace makes the traces computed from
    the old one out of date: a new raw trace clears all others, a new
    filtered trace clears ``ecg_cleaned`` and ``envelope``, and a new
    ECG-cleaned trace clears ``envelope``. ``captures`` of an earlier
    `preprocess_emg` no longer describe the traces once a step changed one,
    so they are cleared; each step keeps its own captures in the workflow
    context.
    """

    current = session.processed.get("emg")
    processed: dict[str, Any] = (
        {key: current.get(key) for key in _PROCESSED_KEYS}
        if isinstance(current, dict)
        else dict.fromkeys(_PROCESSED_KEYS)
    )
    if "raw" in items:
        processed.update(filtered=None, ecg_cleaned=None, envelope=None, ecg_peaks=None)
    if "filtered" in items:
        processed.update(ecg_cleaned=None, envelope=None)
    if "ecg_cleaned" in items:
        processed["envelope"] = None
    processed["captures"] = None
    processed.update(items)
    session.processed["emg"] = processed


def _store_flags(session: M3Session, flags: Sequence[QualityFlag]) -> None:
    """Add quality flags to ``session.quality``."""

    for flag in flags:
        session.quality.add(flag)


def _tag_flags(
    flags: Sequence[QualityFlag], provenance: dict[str, Any]
) -> list[QualityFlag]:
    """Copies of the flags with the step provenance added to their metadata."""

    return [replace(flag, metadata={**flag.metadata, **provenance}) for flag in flags]


def _tag_interval_data(data: IntervalData, provenance: dict[str, Any]) -> IntervalData:
    """A copy of ``data`` with the step provenance added to its metadata."""

    return replace(data, metadata={**data.metadata, **provenance})


def _store_interval_data(
    session: M3Session,
    data: IntervalData,
    *,
    output: str,
    provenance: dict[str, Any],
) -> dict[str, Any]:
    """Tag a per-breath result, add it to ``session.interval_data`` and return the step output."""

    tagged = _tag_interval_data(data, provenance)
    session.interval_data.add(tagged)
    return {output: tagged, "_provenance": provenance}


def _store_parameter(
    session: M3Session,
    parameter: ParameterResult,
    *,
    output: str,
    provenance: dict[str, Any],
) -> dict[str, Any]:
    """Tag a single-value result, add it to ``session.parameter_results`` and return the step output."""

    tagged = replace(parameter, metadata={**parameter.metadata, **provenance})
    session.parameter_results.add(tagged)
    return {output: tagged, "_provenance": provenance}


def _store_check(
    session: M3Session,
    flags: Sequence[QualityFlag],
    *,
    output: str,
    provenance: dict[str, Any],
) -> dict[str, Any]:
    """Tag the flags of a check, add them to ``session.quality`` and return the step output."""

    tagged = _tag_flags(flags, provenance)
    _store_flags(session, tagged)
    return {output: tagged, "_provenance": provenance}
