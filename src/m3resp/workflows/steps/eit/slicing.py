"""Registered EIT cutting steps: keep a time window of the loaded recording
(`eit.slice_recording`) or of one signal (`eit.slice_signal`).
"""

from __future__ import annotations

from typing import Annotated, Any, Literal

from m3resp.core.session import M3Session
from m3resp.processing.slicing import slice_by_time, slice_signal_by_mode
from m3resp.workflows.registry import ANY_ARTIFACT_TYPE, StepArtifact, register_step
from m3resp.workflows.step_settings import Setting

from ._shared import _SESSION_ARTIFACT
from .loading import _LOAD_OUTPUTS, _LOAD_WRITES, _loaded_recording_outputs


@register_step(
    "eit.slice_signal",
    reads={"signal": "raw_eit"},
    aliases=("eit.slice",),
    summary="Cut one EIT signal to a window, by sample index or time.",
    description="Copy a window of one EIT Signal, by sample index or by time in seconds on its own clock. For Draeger data the clock may be the time of day. In time mode, start_inclusive and end_inclusive set whether the samples next to the window edges are kept. Use eit.slice_recording to cut the loaded recording.",
    category="preprocessing",
    modality="eit",
    input_artifacts=(
        StepArtifact(
            name="signal",
            artifact_type=ANY_ARTIFACT_TYPE,
            default_context_key="raw_eit",
            description="EIT signal to cut, an m3resp Signal.",
        ),
    ),
    output_artifacts=(
        StepArtifact(
            name="result",
            artifact_type=ANY_ARTIFACT_TYPE,
            description="The cut signal, of the same type as the input.",
        ),
    ),
)
def slice_signal(
    signal: Any,
    *,
    start: float,
    end: float,
    mode: Literal["index", "time"] = "index",
    start_inclusive: bool = False,
    end_inclusive: bool = False,
) -> dict[str, Any]:
    """Cut one EIT signal to a window.

    Args:
        signal (Any): The signal, an m3resp ``Signal``.
        start (float): Start of the window: a sample index (mode='index') or a time
            value on the signal's own time axis, in seconds (mode='time').
        end (float): End of the window, not included: a sample index (mode='index') or a
            time value on the signal's own time axis, in seconds (mode='time').
        mode (str): Whether 'start'/'end' are sample indices or seconds.
        start_inclusive (bool): In time mode, keep the sample before a start that falls
            between samples. An exact start is kept with either setting.
        end_inclusive (bool): In time mode, keep the first sample at or after the end
            time.

    Returns:
        dict[str, Any]: ``result``, the cut copy of ``signal``.

    Raises:
        TypeError: If ``signal`` is not a ``Signal``.
        ValueError: If a boundary flag is set in index mode, or if the
            window keeps no samples.
    """

    if mode == "time":
        return {
            "result": slice_by_time(
                signal,
                start_time=start,
                end_time=end,
                start_inclusive=start_inclusive,
                end_inclusive=end_inclusive,
            )
        }
    if start_inclusive or end_inclusive:
        raise ValueError("The inclusive boundary flags apply to mode='time'.")
    return {
        "result": slice_signal_by_mode(signal, start=start, end=end, slicing_mode=mode)
    }


@register_step(
    "eit.slice_recording",
    reads={"session": "session"},
    replaces=_LOAD_WRITES,
    summary="Keep only a time window of the loaded EIT recording.",
    description="Keep a time window of the pixel impedance, waveforms, device marks and breaths. A ventilator recording from the same EIT file is cut at the same frames. The outputs have the same names as eit.load (raw_eit), and the cut raw pixel impedance replaces the full one in session.signals. Run before preprocessing.",
    category="preprocessing",
    modality="eit",
    session_reads=("session.raw.eit",),
    session_writes=(
        "session.raw.eit",
        "session.raw.ventilator",
        "session.clock",
        "session.signals",
    ),
    input_artifacts=(_SESSION_ARTIFACT,),
    output_artifacts=(
        StepArtifact(
            name="eit_slice",
            artifact_type="eit_slice_summary",
            description="The kept window and how many frames were removed at each end.",
        ),
        *_LOAD_OUTPUTS,
    ),
)
def slice_recording(
    session: M3Session,
    *,
    start_seconds: Annotated[float, Setting(unit="s", minimum=0)],
    end_seconds: Annotated[float | None, Setting(unit="s")] = None,
) -> dict[str, Any]:
    """Cut the loaded EIT recording to a window.

    Args:
        session (M3Session): The session of the workflow.
        start_seconds (float): Start of the part to keep, in seconds from the first
            frame of the recording as it is now (not the time of day stored in the
            file).
        end_seconds (float | None): End of the part to keep, in seconds. Leave empty to
            keep everything up to the end.

    Returns:
        dict[str, Any]: ``eit_slice`` (the kept window, see
            `M3Session.slice_eit`) and the cut recording under the names
            `eit.load` uses: ``raw_eit``.
    """

    summary = session.slice_eit(start_seconds, end_seconds)
    return {
        "eit_slice": summary,
        **_loaded_recording_outputs(session, replace_raw_signals=True),
    }
