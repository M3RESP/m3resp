"""Registered EIT cutting steps: keep a time window of the loaded recording
(`eit.slice_recording`) or of one signal (`eit.slice_signal`).
"""

from __future__ import annotations

from typing import Annotated, Any, Literal

from m3resp.core.session import M3Session
from m3resp.processing.slicing import (
    PartialInterval,
    SliceClock,
    slice_by_time,
    slice_signal_by_mode,
)
from m3resp.workflows.registry import ANY_ARTIFACT_TYPE, StepArtifact, register_step
from m3resp.workflows.step_settings import Setting

from ._shared import _SESSION_ARTIFACT
from .loading import _LOAD_OUTPUTS, _LOAD_WRITES, _loaded_recording_outputs


@register_step(
    "eit.slice_signal",
    reads={"signal": "raw_eit", "session": "session"},
    aliases=("eit.slice",),
    summary="Cut one EIT signal to a window, by sample index or time.",
    description="Copy a window of one EIT Signal, by sample index or by time in seconds. In time mode the times are on the clock of the recording (for Draeger data often the time of day) or on the shared clock of the session; the window keeps the samples from start up to end, and end_inclusive also keeps a sample at end. Use eit.slice_recording to cut the loaded recording.",
    category="preprocessing",
    modality="eit",
    session_reads=("session.clock",),
    input_artifacts=(
        StepArtifact(
            name="signal",
            artifact_type=ANY_ARTIFACT_TYPE,
            default_context_key="raw_eit",
            description="EIT signal to cut, an m3resp Signal.",
        ),
        _SESSION_ARTIFACT,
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
    session: M3Session | None = None,
    *,
    start: float,
    end: float,
    mode: Literal["index", "time"] = "index",
    clock: SliceClock = "own",
    end_inclusive: bool = False,
) -> dict[str, Any]:
    """Cut one EIT signal to a window.

    Args:
        signal (Any): The signal, an m3resp ``Signal``.
        session (M3Session | None): The session of the workflow. Needed for
            clock="shared".
        start (float): Start of the window: a sample index (mode='index') or a time in
            seconds on the clock named by clock (mode='time').
        end (float): End of the window: a sample index (mode='index') or a time in
            seconds on the clock named by clock (mode='time'). The sample at the end
            is left out, unless end_inclusive is True.
        mode (str): Whether 'start'/'end' are sample indices or seconds.
        clock (str): In time mode, "own" when the times are on the clock of the
            recording (the time values of the signal), "shared" when they are on the
            shared clock of the session after the synchronization.
        end_inclusive (bool): In time mode, also keep a sample at the end time.

    Returns:
        dict[str, Any]: ``result``, the cut copy of ``signal``. Its times stay
            on the clock of the recording.

    Raises:
        TypeError: If ``signal`` is not a ``Signal``.
        ValueError: If end_inclusive is True or clock is "shared" in index
            mode, if clock is "shared" without a session, or if the window
            keeps no samples.
    """

    if mode == "time":
        if clock == "shared" and session is None:
            raise ValueError("clock='shared' needs the session.")
        shift = (
            session.clock.signal_clock_shift(signal)
            if clock == "shared" and session is not None
            else 0.0
        )
        return {
            "result": slice_by_time(
                signal,
                start_time=start - shift,
                end_time=end - shift,
                end_inclusive=end_inclusive,
            )
        }
    if end_inclusive or clock != "own":
        raise ValueError("end_inclusive and clock='shared' apply to mode='time'.")
    return {
        "result": slice_signal_by_mode(signal, start=start, end=end, slicing_mode=mode)
    }


@register_step(
    "eit.slice_recording",
    reads={"session": "session"},
    replaces=_LOAD_WRITES,
    summary="Keep only a time window of the loaded EIT recording.",
    description="Keep a time window of the pixel impedance, waveforms, device marks and breaths. The times are on the clock of the EIT file (often the time of day) or on the shared clock of the session. A ventilator recording from the same EIT file is cut at the same frames. The outputs have the same names as eit.load (raw_eit), and the cut raw pixel impedance replaces the full one in session.signals. Run before preprocessing.",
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
    start_time: Annotated[float | None, Setting(unit="s")] = None,
    end_time: Annotated[float | None, Setting(unit="s")] = None,
    clock: SliceClock = "own",
    end_inclusive: bool = False,
    partial: PartialInterval | None = None,
) -> dict[str, Any]:
    """Cut the loaded EIT recording to a window.

    Args:
        session (M3Session): The session of the workflow.
        start_time (float | None): Start of the part to keep, in seconds on the clock
            named by clock. Leave empty to keep everything from the first frame.
        end_time (float | None): End of the part to keep, in seconds on the clock named
            by clock. Leave empty to keep everything up to the last frame.
        clock (str): "own" when the times are on the clock of the recording (the time
            values of its samples), "shared" when they are on the shared clock of the
            session after the synchronization.
        end_inclusive (bool): Also keep a frame at end_time.
        partial (str | None): What happens to a breath partly inside the window:
            "drop" leaves it out, "keep" keeps all of it, "cut" keeps the part
            inside. Leave empty to use the choice stored with the breaths, and
            "drop" when there is none.

    Returns:
        dict[str, Any]: ``eit_slice`` (the kept window, see
            `M3Session.slice_eit`) and the cut recording under the names
            `eit.load` uses: ``raw_eit``.
    """

    summary = session.slice_eit(
        start_time=start_time,
        end_time=end_time,
        clock=clock,
        end_inclusive=end_inclusive,
        partial=partial,
    )
    return {
        "eit_slice": summary,
        **_loaded_recording_outputs(session, replace_raw_signals=True),
    }
