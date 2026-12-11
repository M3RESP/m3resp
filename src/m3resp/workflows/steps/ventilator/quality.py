"""Registered ventilator event-quality workflow steps."""

from __future__ import annotations

from typing import Any

import m3resp.emg.processing as emg_processing
from m3resp.core.session import M3Session
from m3resp.workflows.registry import StepArtifact, register_step

from ._shared import (
    _BREATHS_INPUT,
    _POCC_INPUT,
    _SESSION_ARTIFACT,
    _as_breaths,
    _extremum_indices,
    _provenance,
    _store_flags,
    _tag_flags,
)


@register_step(
    "ventilator.detect_non_consecutive_manoeuvres",
    aliases=("emg.detect_non_consecutive_manoeuvres",),
    reads={
        "ventilator_breath_events": "ventilator_breath_events",
        "pocc_events": "pocc_events",
        "session": "session",
    },
    writes=("detect_non_consecutive_manoeuvres_flags",),
    summary="Flag non-consecutive occlusion manoeuvres against ventilator breaths.",
    description="Flag Pocc manoeuvres that are not consecutive ventilator breaths, since a valid occlusion trial requires uninterrupted breaths (m3resp.emg.processing.detect_non_consecutive_manoeuvres).",
    category="quality",
    modality="ventilator",
    parameters_reviewed=True,
    session_writes=("session.quality",),
    input_artifacts=(_BREATHS_INPUT, _POCC_INPUT, _SESSION_ARTIFACT),
    output_artifacts=(
        StepArtifact(
            name="detect_non_consecutive_manoeuvres_flags",
            artifact_type="quality_flag_list",
            description="One QualityFlag per manoeuvre; it fails when no ventilator breath lies between it and the previous manoeuvre.",
        ),
    ),
    record=True,
)
def detect_non_consecutive_manoeuvres(
    ventilator_breath_events: Any,
    pocc_events: Any,
    *,
    session: M3Session,
) -> dict[str, Any]:
    """Flag occlusion manoeuvres with no ventilator breath before the previous one.

    Only the sample order of the breaths and manoeuvres matters; both must be
    on the same ventilator clock.

    Args:
        ventilator_breath_events (Any): Ventilator breaths with an
            ``extremum_index``.
        pocc_events (Any): Pocc manoeuvres with an ``extremum_index``.
        session (M3Session): Session that receives the flags.

    Returns:
        dict[str, Any]: ``detect_non_consecutive_manoeuvres_flags``, one
            ``QualityFlag`` per manoeuvre.

    Raises:
        TypeError: If an input has the wrong type.
        ValueError: If a breath or manoeuvre has no ``extremum_index``.
    """

    step = "ventilator.detect_non_consecutive_manoeuvres"
    breaths = _as_breaths(
        ventilator_breath_events, name="ventilator_breath_events", step=step
    )
    manoeuvres = _as_breaths(pocc_events, name="pocc_events", step=step)
    _extremum_indices(breaths, step=step)
    _extremum_indices(manoeuvres, step=step)
    provenance = _provenance(
        step,
        "detect_non_consecutive_manoeuvres",
        {},
        module="m3resp.emg.processing.quality",
    )
    flags = _tag_flags(
        emg_processing.detect_non_consecutive_manoeuvres(breaths, manoeuvres),
        provenance,
    )
    _store_flags(session, flags)
    return {"detect_non_consecutive_manoeuvres_flags": flags, "_provenance": provenance}
