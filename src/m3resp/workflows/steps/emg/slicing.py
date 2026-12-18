"""Registered EMG cutting step: keep a time window of the loaded recording."""

from __future__ import annotations

from typing import Annotated, Any

from m3resp.core.session import M3Session
from m3resp.processing.slicing import SliceClock
from m3resp.workflows.registry import StepArtifact, register_step
from m3resp.workflows.step_settings import Setting

from ._shared import _SESSION_ARTIFACT
from .loading import _LOAD_OUTPUTS, _LOAD_WRITES, _loaded_recording_outputs


@register_step(
    "emg.slice_recording",
    reads={"session": "session"},
    # Named `emg.slice` until the slicing steps were renamed:
    # `*.slice_recording` cuts the loaded recording, `*.slice_signal` one signal.
    aliases=("emg.slice",),
    replaces=_LOAD_WRITES,
    summary="Keep only a time window of the loaded EMG recording.",
    description="Keep only the part of the loaded EMG recording between two times on the clock of the EMG file or on the shared clock of the session, for example to leave out a stretch where another device disturbed the EMG. Ventilator channels from the same file are cut the same way. The step gives the cut recording under the same names as emg.load (emg_recording, raw_emg_signals), and its raw signals replace the uncut ones in session.signals. Run before emg.preprocess.",
    category="preprocessing",
    modality="emg",
    session_reads=("session.raw.emg",),
    session_writes=(
        "session.raw.emg",
        "session.raw.ventilator",
        "session.clock",
        "session.signals",
    ),
    input_artifacts=(_SESSION_ARTIFACT,),
    output_artifacts=(
        StepArtifact(
            name="emg_slice",
            artifact_type="emg_slice_summary",
            description="The kept window and how many samples were removed at each end.",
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
) -> dict[str, Any]:
    """Cut the loaded EMG recording to a window.

    Args:
        session (M3Session): The session of the workflow.
        start_time (float | None): Start of the part to keep, in seconds on the clock
            named by clock. Leave empty to keep everything from the first sample.
        end_time (float | None): End of the part to keep, in seconds on the clock named
            by clock. Leave empty to keep everything up to the last sample.
        clock (str): "own" when the times are on the clock of the recording (the time
            values of its samples), "shared" when they are on the shared clock of the
            session after the synchronization.
        end_inclusive (bool): Also keep a sample at end_time.

    Returns:
        dict[str, Any]: ``emg_slice`` (the kept window, see
            `M3Session.slice_emg`) and the cut recording under the names
            `emg.load` uses: ``emg_recording`` and ``raw_emg_signals``.
    """

    summary = session.slice_emg(
        start_time=start_time,
        end_time=end_time,
        clock=clock,
        end_inclusive=end_inclusive,
    )
    return {
        "emg_slice": summary,
        **_loaded_recording_outputs(session, replace_raw_signals=True),
    }
