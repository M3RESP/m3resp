"""The ``sequence`` input of the load steps and of ``sync.cut_to_sequence``.

``sync.read_sequence`` reads a sequence file. A load step that gets the
sequence puts its recording on the shared clock of the sequence and keeps
only the window of the sequence (`M3Session.apply_sequence`). For a sequence
with several windows, the workflow runs the steps once for each window, so
each load step gets a sequence with one window.

``sync.read_sequences`` reads all sequences of a file. The first step that
gets them as its ``sequence`` input, and every step after it, run once for
each sequence; each run gets one sequence.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from m3resp.synchronization.sequences import RecordingSequence
from m3resp.workflows.registry import (
    SEQUENCE_ARTIFACT_TYPE,
    SEQUENCE_SET_ARTIFACT_TYPE,
    StepArtifact,
)

if TYPE_CHECKING:
    from m3resp.core.session import M3Session

__all__ = [
    "SEQUENCE_ARTIFACT_TYPE",
    "SEQUENCE_INPUT",
    "SEQUENCE_SET_ARTIFACT_TYPE",
    "cut_to_sequence",
]

#: The optional ``sequence`` input of ``eit.load``, ``eit.load_custom``,
#: ``emg.load`` and ``ventilator.load``.
SEQUENCE_INPUT = StepArtifact(
    name="sequence",
    artifact_type=SEQUENCE_ARTIFACT_TYPE,
    required=False,
    description=(
        "A sequence from 'sync.read_sequence'. The loaded recording takes the "
        "start time of the sequence and keeps only its time window. With "
        "several windows, the steps from this step on run once for each "
        "window, and their outputs are joined. With several sequences from "
        "'sync.read_sequences', the steps from this step on run once for each "
        "sequence."
    ),
)


def cut_to_sequence(
    session: M3Session, sequence: Any, modality: str, *, name: str | None = None
) -> dict[str, Any] | None:
    """Cut a newly loaded recording to a sequence, when the step got one.

    Args:
        session (M3Session): The session of the workflow.
        sequence (Any): The ``sequence`` input of the step, or None.
        modality (str): ``"eit"``, ``"emg"`` or ``"ventilator"``.
        name (str | None): The name of the ventilator recording.

    Returns:
        dict[str, Any] | None: The summary of the cut, or None without a
            sequence.

    Raises:
        TypeError: If ``sequence`` is not a `RecordingSequence`.
    """

    if sequence is None:
        return None
    if not isinstance(sequence, RecordingSequence):
        msg = (
            "The 'sequence' input must be a RecordingSequence, for example from "
            f"'sync.read_sequence'; got {type(sequence).__name__}."
        )
        raise TypeError(msg)
    return session.apply_sequence(sequence, modality, name=name)
