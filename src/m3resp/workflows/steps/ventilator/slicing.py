"""Registered ventilator cutting step: keep a time window of the standalone
ventilator recordings.
"""

from __future__ import annotations

from typing import Annotated, Any

from m3resp.core.session import M3Session
from m3resp.workflows.registry import StepArtifact, register_step
from m3resp.workflows.step_settings import Setting

from ._shared import _SESSION_ARTIFACT


@register_step(
    "ventilator.slice_recording",
    reads={"session": "session"},
    summary="Keep only a time window of the standalone ventilator recordings.",
    description="Keep only the part of the standalone ventilator recordings (loaded with source 'ventilator') between two times: the one named, or all of them. Each cut recording's start time moves later so it stays lined up. Ventilator data from the EIT or EMG file is cut with its host by eit.slice_recording or emg.slice_recording instead. Run before the ventilator preprocessing steps.",
    category="preprocessing",
    modality="ventilator",
    session_reads=("session.raw.ventilator",),
    session_writes=("session.raw.ventilator", "session.clock"),
    input_artifacts=(_SESSION_ARTIFACT,),
    output_artifacts=(
        StepArtifact(
            name="ventilator_slice",
            artifact_type="ventilator_slice_summary",
            description="The kept window and how many samples were removed at each end, per recording.",
        ),
    ),
)
def slice_recording(
    session: M3Session,
    *,
    start_seconds: Annotated[float, Setting(unit="s", minimum=0)],
    end_seconds: Annotated[float | None, Setting(unit="s")] = None,
    name: Annotated[str | None, Setting(advanced=True)] = None,
) -> dict[str, Any]:
    """Keep only a time window of the standalone ventilator recordings.

    Args:
        session (M3Session): The session of the workflow.
        start_seconds (float): Start of the part to keep, in seconds from the start of
            the recording as it is now (after any earlier slicing).
        end_seconds (float | None): End of the part to keep, in seconds. Leave empty to
            keep everything up to the end.
        name (str | None): Cut only the ventilator recording loaded under this name.
            Leave empty to cut every standalone ventilator recording.

    Returns:
        dict[str, Any]: The output ``ventilator_slice``.
    """

    return {
        "ventilator_slice": session.slice_ventilator(
            start_seconds, end_seconds, name=name
        )
    }
