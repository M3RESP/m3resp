"""Shapes of the data that the service and the interface send to each other.

Each class describes one answer or one request body. FastAPI checks the data
against its class, and the TypeScript types of the interface are made from
these classes.
"""

from __future__ import annotations

from datetime import datetime
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

from m3resp.gui.errors import ErrorResponse


class HealthResponse(BaseModel):
    """Answer of ``GET /api/health``.

    Attributes:
        status (Literal["ok"]): ``"ok"`` while the service runs.
        version (str): Version of the installed ``m3resp`` package.
    """

    status: Literal["ok"]
    version: str


SubjectType = Literal["adult", "neonate"]
BodyPosition = Literal[
    "supine", "prone", "semi_recumbent", "lateral", "dynamic", "other"
]
SessionState = Literal["baseline", "intervention", "recovery", "other"]


class SessionDetails(BaseModel):
    """What the user writes about the session on 1 · Prepare.

    A change always sends all fields, so every field is required.

    Attributes:
        subject_id (str): First part of the output file names.
        subject_type (SubjectType): ``"adult"`` or ``"neonate"``. It sets
            the breathing-rate limits of the EIT steps.
        recording_id (str): A label for this session.
        mode (str): Second part of the output file names, for example ``"PS"``.
        timepoint (str): Third part of the output file names; empty leaves
            it out.
        body_position (BodyPosition | None): Body position for the whole
            session; ``"dynamic"`` when it changes. None when not set.
        session_state (SessionState | None): Part of the study that the
            session belongs to. None when not set.
        notes (str): Free text about the session.
    """

    model_config = ConfigDict(extra="forbid")

    subject_id: str
    subject_type: SubjectType
    recording_id: str
    mode: str
    timepoint: str
    body_position: BodyPosition | None
    session_state: SessionState | None
    notes: str

    @classmethod
    def empty(cls) -> SessionDetails:
        """Return the details of a new session: all text empty, subject type adult."""

        return cls(
            subject_id="",
            subject_type="adult",
            recording_id="",
            mode="",
            timepoint="",
            body_position=None,
            session_state=None,
            notes="",
        )


class SessionStages(BaseModel):
    """How far the user got: the tabs that are open.

    Attributes:
        check_open (bool): 3 · Check is open. It opens after a full run.
        results_open (bool): 4 · Results is open. It opens after the
            confirm on 3 · Check.
    """

    model_config = ConfigDict(
        extra="forbid", json_schema_serialization_defaults_required=True
    )

    check_open: bool = False
    results_open: bool = False


SESSION_FORMAT: Literal["m3resp-session"] = "m3resp-session"
SESSION_FORMAT_VERSION = 1


class SessionRecord(BaseModel):
    """The session as it is saved in ``session.json`` of a session folder.

    Attributes:
        format (Literal["m3resp-session"]): Marks the file as an M3Resp session.
        format_version (int): Version of this file layout.
        id (str): Name of the session, from the clock at its start, for
            example ``"2026-12-14_153009"``.
        created (datetime): Start time of the session.
        saved (datetime | None): Time of the last save; None before the
            first save.
        details (SessionDetails): What the user wrote about the session.
        stages (SessionStages): The tabs that are open.
    """

    model_config = ConfigDict(
        extra="forbid", json_schema_serialization_defaults_required=True
    )

    format: Literal["m3resp-session"] = SESSION_FORMAT
    format_version: int = SESSION_FORMAT_VERSION
    id: str
    created: datetime
    saved: datetime | None = None
    details: SessionDetails = Field(default_factory=SessionDetails.empty)
    stages: SessionStages = Field(default_factory=SessionStages)


class SessionView(BaseModel):
    """Answer of the session calls: the open session and where it is saved.

    Attributes:
        session (SessionRecord): The open session.
        folder (str | None): Session folder of the last save or load; None
            for a session that was never saved.
        unsaved_changes (bool): True when the session changed after the
            last save or load.
    """

    session: SessionRecord
    folder: str | None
    unsaved_changes: bool


class SaveSessionRequest(BaseModel):
    """Body of ``POST /api/session/save``.

    Attributes:
        folder (str | None): Session folder to write. None gives the folder
            of the last save, or else a new folder named after the session
            id in the sessions folder of M3Resp.
    """

    folder: str | None = None


class LoadSessionRequest(BaseModel):
    """Body of ``POST /api/session/load``.

    Attributes:
        folder (str): Session folder that holds ``session.json``.
    """

    folder: str


class SavedSession(BaseModel):
    """One saved session in the sessions folder of M3Resp.

    Attributes:
        id (str): Name of the session.
        folder (str): Its session folder.
        saved (datetime | None): Time of its last save.
        subject_id (str): Subject ID of the session.
    """

    id: str
    folder: str
    saved: datetime | None
    subject_id: str


PlotModality = Literal["eit", "emg", "ventilator"]


class SignalInfo(BaseModel):
    """One signal that the interface can plot.

    Attributes:
        modality (PlotModality): ``"eit"``, ``"emg"`` or ``"ventilator"``.
        recording (str): Name of the recording that holds the signal.
        signal (str): Name of the signal in the recording, for example
            ``"EMGdi"``.
        label (str): Text for the plot title.
        unit (str): Unit of the values, for example ``"µV"``.
        sample_frequency (float | None): Samples per second, in Hz. None
            when the samples are not evenly spaced.
        start (float): Time of the first sample, in seconds.
        end (float): Time of the last sample, in seconds. Always after
            ``start``.
        samples (int): Number of samples.
    """

    modality: PlotModality
    recording: str
    signal: str
    label: str
    unit: str
    sample_frequency: float | None
    start: float
    end: float
    samples: int


class SignalTrace(BaseModel):
    """Answer of ``GET /api/signals/{modality}/{recording}/{signal}``.

    The points of one signal for one time range, at most two per pixel
    column (see :func:`m3resp.visualization.downsample_min_max`).

    Attributes:
        info (SignalInfo): The signal.
        start (float): Start of the time range, in seconds.
        end (float): End of the time range, in seconds.
        time (list[float]): Times of the points, in seconds.
        values (list[float | None]): Values of the points, in ``info.unit``.
            None marks a gap in the signal: a NaN or infinite value.
        downsampled (bool): True when the points are the smallest and the
            largest value per pixel column. False when they are all the
            samples of the time range.
    """

    info: SignalInfo
    start: float
    end: float
    time: list[float]
    values: list[float | None]
    downsampled: bool


# Messages of the live connection (``/api/ws``). The service numbers its
# events from 1 (``seq``); a gap in the numbers shows the tab that it lost
# events.

JobStatus = Literal["running", "done", "failed"]


class LiveReady(BaseModel):
    """First message of each live connection.

    Attributes:
        type (Literal["ready"]): Kind of message.
        seq (int): Number of the last event before the connection opened.
            The first event on this connection has number ``seq + 1``.
    """

    model_config = ConfigDict(json_schema_serialization_defaults_required=True)

    type: Literal["ready"] = "ready"
    seq: int


class JobEvent(BaseModel):
    """Progress of a long job, for example the load of a recording.

    Attributes:
        type (Literal["job"]): Kind of message.
        seq (int): Number of the event. The live connection sets it when it
            sends the event.
        job_id (str): Id of the job, from the call that started it.
        status (JobStatus): ``"running"`` while the job works, ``"done"``
            at its end, ``"failed"`` when an error stopped it.
        fraction (float | None): Part of the job that is done, from 0 to 1.
            None when the job cannot tell.
        message (str): What the job does now, in plain language.
        error (ErrorResponse | None): The error that stopped the job, when
            ``status`` is ``"failed"``.
    """

    model_config = ConfigDict(json_schema_serialization_defaults_required=True)

    type: Literal["job"] = "job"
    seq: int = 0
    job_id: str
    status: JobStatus
    fraction: float | None = Field(default=None, ge=0.0, le=1.0)
    message: str = ""
    error: ErrorResponse | None = None


class LivePong(BaseModel):
    """Answer to a ``ping`` message of the tab.

    Attributes:
        type (Literal["pong"]): Kind of message.
    """

    model_config = ConfigDict(json_schema_serialization_defaults_required=True)

    type: Literal["pong"] = "pong"


class LiveError(BaseModel):
    """Answer to a message of the tab that the service cannot read.

    Attributes:
        type (Literal["error"]): Kind of message.
        error (ErrorResponse): What was wrong with the message.
    """

    model_config = ConfigDict(json_schema_serialization_defaults_required=True)

    type: Literal["error"] = "error"
    error: ErrorResponse


LiveMessage = Annotated[
    LiveReady | JobEvent | LivePong | LiveError, Field(discriminator="type")
]
"""A message from the service to the tab on the live connection."""


class LivePing(BaseModel):
    """Message of the tab that asks the service for a ``pong``.

    Attributes:
        type (Literal["ping"]): Kind of message.
    """

    model_config = ConfigDict(extra="forbid")

    type: Literal["ping"]
