"""Registered EMG step that leaves out the breaths that failed chosen quality checks."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from typing import Any

import numpy as np

from m3resp.core.session import M3Session
from m3resp.data import BreathEvent, IntervalData, QualityFlag
from m3resp.workflows.registry import StepArtifact, StepParameter, register_step

from ._shared import (
    _SESSION_ARTIFACT,
    _as_breaths,
    _as_interval_data,
    _step_provenance,
)

#: Per-breath EMG values this step shortens together with the breaths.
_FEATURE_KEYS = (
    "time_to_peak",
    "pseudo_slope",
    "amplitude",
    "time_product",
    "area_under_baseline",
    "snr_pseudo",
)

#: Breaths and flags are matched on their start and end, rounded to this
#: many decimals of a second.
_TIME_DECIMALS = 9

_BreathKey = tuple[float, float]


def _key(start: float | None, end: float | None) -> _BreathKey | None:
    """The start and end of a breath or flag, as a matching key."""

    if start is None or end is None:
        return None
    return (round(float(start), _TIME_DECIMALS), round(float(end), _TIME_DECIMALS))


@register_step(
    "emg.remove_invalid_breaths",
    reads={
        "breaths": "emg_breath_events",
        "session": "session",
        **{key: key for key in _FEATURE_KEYS},
    },
    optional_reads=_FEATURE_KEYS,
    writes=("valid_emg_breath_events", "valid_breaths"),
    summary="Keep only the EMG breaths that passed chosen quality checks.",
    description="Leave out the EMG breaths that failed any of the chosen per-breath quality checks, and give the remaining breaths and their per-breath values. The inputs and the session events are left unchanged. Comparable to ReSurfEMG's PeaksSet.sanitize, but the checks that decide are named explicitly.",
    category="quality",
    modality="emg",
    session_reads=("session.quality",),
    input_artifacts=(
        StepArtifact(
            name="breaths",
            artifact_type="breath_event_list",
            default_context_key="emg_breath_events",
            description="EMG breaths, from an 'emg.onoffpeak_*' step.",
        ),
        _SESSION_ARTIFACT,
        *(
            StepArtifact(
                name=key,
                artifact_type="interval_data",
                required=False,
                default_context_key=key,
                description=f"Per-breath '{key}' from 'emg.{key}', if computed.",
            )
            for key in _FEATURE_KEYS
        ),
    ),
    parameters=(
        StepParameter(
            name="flag_names",
            value_type="list",
            default=("start_end_validity",),
            description="Names of the per-breath EMG quality flags that decide. A breath is left out if any of them failed for it. For example 'start_end_validity', 'evaluate_bell_curve_error', 'percentage_under_baseline'.",
        ),
    ),
    output_artifacts=(
        StepArtifact(
            name="valid_emg_breath_events",
            artifact_type="breath_event_list",
            description="The breaths that passed, in their original order.",
        ),
        StepArtifact(
            name="valid_breaths",
            artifact_type="mapping",
            description="The positions of the kept breaths in the original list ('breath_numbers'), the per-breath values of the kept breaths ('features', IntervalData by name), 'flag_names', and the breaths left out with the flags they failed ('removed').",
        ),
    ),
    record=True,
)
def remove_invalid_breaths(
    breaths: Any,
    *,
    session: M3Session,
    flag_names: Sequence[str] = ("start_end_validity",),
    **features: Any,
) -> dict[str, Any]:
    """Leave out the EMG breaths that failed the chosen quality checks.

    A flag belongs to a breath when it has the same start and end time; when
    several breaths share them, the flag's ``breath_id`` (the breath's
    position) picks one. For each check and breath, the latest flag in
    ``session.quality`` decides. A
    breath is left out if any chosen check failed for it; a breath a check
    did not assess is kept.

    Args:
        breaths (Any): EMG breaths, a list of ``BreathEvent``s.
        session (M3Session): Session holding the per-breath EMG flags.
        flag_names (Sequence[str]): Names of the checks that decide; at least
            one.
        **features (Any): Per-breath values (``IntervalData``) by name, from
            ``time_to_peak``, ``pseudo_slope``, ``amplitude``,
            ``time_product``, ``area_under_baseline`` and ``snr_pseudo``.

    Returns:
        dict[str, Any]: ``valid_emg_breath_events``, the kept breaths, and
            ``valid_breaths``, the details (see the step outputs).

    Raises:
        TypeError: If an input has the wrong type.
        ValueError: If ``flag_names`` is empty, a chosen check has no
            per-breath EMG flag in the session, or a breath has no start or
            end time.
    """

    step = "emg.remove_invalid_breaths"
    breath_list = _as_breaths(breaths, name="breaths", step=step)
    names = [str(name) for name in flag_names]
    if not names:
        msg = f"{step}: 'flag_names' must name at least one quality flag."
        raise ValueError(msg)
    keys = [_key(breath.start_time, breath.end_time) for breath in breath_list]
    if any(key is None for key in keys):
        msg = f"{step}: every breath needs a start and an end time."
        raise ValueError(msg)

    failed = _failed_flags_per_breath(session, keys, names, step=step)
    keep = np.array([not failed_names for failed_names in failed], dtype=bool)
    kept_keys = {
        key for key, kept in zip(keys, keep, strict=True) if kept and key is not None
    }
    kept_breaths = [
        breath for breath, kept in zip(breath_list, keep, strict=True) if kept
    ]
    kept_ids = {
        breath.id: bool(kept) for breath, kept in zip(breath_list, keep, strict=True)
    }
    kept_features = {
        name: _keep_intervals(
            _as_interval_data(value, name=name, step=step), kept_ids, kept_keys
        )
        for name, value in features.items()
        if name in _FEATURE_KEYS and value is not None
    }
    provenance = _step_provenance(
        source_function="m3resp.workflows.steps.emg.selection.remove_invalid_breaths",
        implementation="m3resp.workflows.steps.emg.selection",
        operation=step,
        parameters={"flag_names": names},
    )
    return {
        "valid_emg_breath_events": kept_breaths,
        "valid_breaths": {
            "breath_numbers": np.flatnonzero(keep),
            "features": kept_features,
            "flag_names": names,
            "removed": [
                _removed(int(position), breath_list[position], failed[position])
                for position in np.flatnonzero(~keep)
            ],
        },
        "_provenance": provenance,
    }


def _removed(position: int, breath: BreathEvent, failed: list[str]) -> dict[str, Any]:
    """The description of one breath that was left out."""

    return {
        "breath_number": int(position),
        "start_time": breath.start_time,
        "end_time": breath.end_time,
        "extremum_time": breath.extremum_time,
        "failed_flags": failed,
    }


def _flag_positions(flag: QualityFlag, candidates: list[int]) -> list[int]:
    """The breaths a flag belongs to, among those with its start and end.

    Breaths can share a start and end (overlapping breaths, which the
    ``start_end_validity`` check flags). The flag's ``breath_id``, the
    position of the breath in the list the check was given, then picks one;
    without a usable ``breath_id`` the flag belongs to all of them.
    """

    if len(candidates) <= 1:
        return candidates
    try:
        position = int(flag.breath_id)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return candidates
    return [position] if position in candidates else candidates


def _failed_flags_per_breath(
    session: M3Session,
    keys: Sequence[_BreathKey | None],
    names: Sequence[str],
    *,
    step: str,
) -> list[list[str]]:
    """The names of the chosen checks that failed, for each breath in order.

    Raises:
        ValueError: If a chosen check has no per-breath EMG flag.
    """

    positions_of: dict[_BreathKey, list[int]] = {}
    for position, key in enumerate(keys):
        if key is not None:
            positions_of.setdefault(key, []).append(position)
    failed: list[list[str]] = [[] for _ in keys]
    for name in names:
        latest: dict[int, bool] = {}
        found = False
        for flag in session.quality:
            if flag.name != name or flag.modality != "emg" or flag.breath_id is None:
                continue
            key = _key(flag.start_time, flag.end_time)
            if key is None:
                continue
            found = True
            for position in _flag_positions(flag, positions_of.get(key, [])):
                latest[position] = flag.passed
        if not found:
            msg = (
                f"{step}: no per-breath EMG quality flag named '{name}' was "
                "found. Run the step that gives it first."
            )
            raise ValueError(msg)
        for position, passed in sorted(latest.items()):
            if not passed:
                failed[position].append(name)
    return failed


def _keep_intervals(
    data: IntervalData, kept_ids: dict[str, bool], kept: set[_BreathKey]
) -> IntervalData:
    """A copy of ``data`` with only the intervals (and their values) kept.

    An interval that is one of the breaths (same ``id``) is kept with it;
    another interval is kept when its start and end are those of a kept
    breath.
    """

    mask = [
        kept_ids[item.id]
        if item.id in kept_ids
        else _key(item.start_time, item.end_time) in kept
        for item in data.intervals
    ]
    values = data.values
    if values is not None:
        values = np.asarray(values)[np.asarray(mask, dtype=bool)]
    return replace(
        data,
        intervals=[
            item
            for item, kept_item in zip(data.intervals, mask, strict=True)
            if kept_item
        ],
        values=values,
        metadata=dict(data.metadata),
    )
