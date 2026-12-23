"""The open session of the service and its session folders.

The service holds one open session. A save writes it to a session folder as
``session.json``; a load reads it back. Without a folder from the user, a
session goes to ``<data folder>/sessions/<session id>/``.
"""

from __future__ import annotations

import json
import os
import threading
from datetime import datetime
from pathlib import Path

from fastapi import status
from pydantic import ValidationError

from m3resp.core.path_helper import expand_path
from m3resp.gui.errors import ServiceError
from m3resp.gui.models import (
    SESSION_FORMAT,
    SESSION_FORMAT_VERSION,
    SavedSession,
    SessionDetails,
    SessionRecord,
    SessionView,
)

SESSION_FILE = "session.json"


def default_data_dir() -> Path:
    """Return the folder where M3Resp keeps sessions and log files.

    Returns:
        Path: ``M3Resp`` in the home folder of the user.
    """

    return Path.home() / "M3Resp"


def new_session_id(now: datetime | None = None) -> str:
    """Make a session name from the clock, for example ``"2026-12-14_153009"``.

    Args:
        now (datetime | None): The time to use; None takes the present time.

    Returns:
        str: The date, an underscore and the time to the second.
    """

    return (now or datetime.now().astimezone()).strftime("%Y-%m-%d_%H%M%S")


class SessionStore:
    """Keeps the open session and saves it to and loads it from session folders.

    The calls of the service and the job thread can use one store at the same
    time: each method holds a lock while it reads or changes the session.

    Args:
        data_dir (str | os.PathLike[str]): Folder for the sessions folder.
    """

    def __init__(self, data_dir: str | os.PathLike[str]) -> None:
        self.sessions_dir = Path(data_dir) / "sessions"
        self._lock = threading.Lock()
        self._session = self._fresh_session()
        self._folder: Path | None = None
        self._unsaved = False

    @staticmethod
    def _fresh_session() -> SessionRecord:
        now = datetime.now().astimezone()
        return SessionRecord(id=new_session_id(now), created=now)

    def _view(self) -> SessionView:
        return SessionView(
            session=self._session.model_copy(deep=True),
            folder=None if self._folder is None else str(self._folder),
            unsaved_changes=self._unsaved,
        )

    def view(self) -> SessionView:
        """Return the open session, its folder and whether it has unsaved changes.

        Returns:
            SessionView: A copy of the open session.
        """

        with self._lock:
            return self._view()

    def new(self) -> SessionView:
        """Close the open session and start an empty one.

        Returns:
            SessionView: The new session.
        """

        with self._lock:
            self._session = self._fresh_session()
            self._folder = None
            self._unsaved = False
            return self._view()

    def update_details(self, details: SessionDetails) -> SessionView:
        """Replace the details of the open session.

        Args:
            details (SessionDetails): All details, as the user set them.

        Returns:
            SessionView: The changed session.
        """

        with self._lock:
            if details != self._session.details:
                self._session.details = details
                self._unsaved = True
            return self._view()

    def save(self, folder: str | os.PathLike[str] | None = None) -> SessionView:
        """Write the open session to ``session.json`` in a session folder.

        Args:
            folder (str | os.PathLike[str] | None): Session folder; ``~`` is
                the home folder. None gives the folder of the last save, or
                else ``<sessions folder>/<session id>``.

        Returns:
            SessionView: The saved session with its folder.

        Raises:
            ServiceError: ``"folder_not_absolute"`` for a relative folder,
                ``"folder_in_use"`` when the folder holds another session,
                ``"folder_not_writable"`` when the file cannot be written.
        """

        with self._lock:
            target = self._target_folder(folder)
            self._check_same_session(target)
            record = self._session.model_copy(deep=True)
            record.saved = datetime.now().astimezone()
            try:
                target.mkdir(parents=True, exist_ok=True)
                (target / SESSION_FILE).write_text(
                    record.model_dump_json(indent=2) + "\n", encoding="utf-8"
                )
            except OSError as exc:
                raise ServiceError(
                    "folder_not_writable",
                    f"The session cannot be written to {target}: {exc.strerror or exc}.",
                    hint="Choose a folder where you can save files.",
                ) from exc
            self._session = record
            self._folder = target
            self._unsaved = False
            return self._view()

    def load(self, folder: str | os.PathLike[str]) -> SessionView:
        """Read ``session.json`` from a session folder and make it the open session.

        Args:
            folder (str | os.PathLike[str]): Session folder; ``~`` is the
                home folder.

        Returns:
            SessionView: The loaded session.

        Raises:
            ServiceError: ``"folder_not_absolute"`` for a relative folder,
                ``"session_not_found"`` when the folder has no
                ``session.json``, ``"session_too_new"`` when a newer M3Resp
                wrote it, ``"session_not_valid"`` when its content is wrong.
        """

        target = _absolute_folder(folder)
        record = read_session_file(target / SESSION_FILE)
        with self._lock:
            self._session = record
            self._folder = target
            self._unsaved = False
            return self._view()

    def saved_sessions(self) -> list[SavedSession]:
        """List the sessions in the sessions folder of M3Resp, the newest first.

        Folders whose ``session.json`` cannot be read are left out of the list.

        Returns:
            list[SavedSession]: One entry per session folder.
        """

        entries: list[SavedSession] = []
        if not self.sessions_dir.is_dir():
            return entries
        for session_file in self.sessions_dir.glob(f"*/{SESSION_FILE}"):
            try:
                record = read_session_file(session_file)
            except ServiceError:
                continue
            entries.append(
                SavedSession(
                    id=record.id,
                    folder=str(session_file.parent),
                    saved=record.saved,
                    subject_id=record.details.subject_id,
                )
            )
        entries.sort(
            key=lambda entry: entry.saved.timestamp() if entry.saved else 0.0,
            reverse=True,
        )
        return entries

    def _target_folder(self, folder: str | os.PathLike[str] | None) -> Path:
        if folder is not None:
            return _absolute_folder(folder)
        if self._folder is not None:
            return self._folder
        return self.sessions_dir / self._session.id

    def _check_same_session(self, target: Path) -> None:
        session_file = target / SESSION_FILE
        if not session_file.is_file():
            return
        try:
            other_id = json.loads(session_file.read_text(encoding="utf-8")).get("id")
        except (OSError, ValueError, AttributeError):
            other_id = None
        if other_id != self._session.id:
            raise ServiceError(
                "folder_in_use",
                f"The folder {target} holds another session.",
                status_code=status.HTTP_409_CONFLICT,
                hint="Choose an empty folder or a new folder name.",
            )


def _absolute_folder(folder: str | os.PathLike[str]) -> Path:
    path = expand_path(folder)
    if not path.is_absolute():
        raise ServiceError(
            "folder_not_absolute",
            f"The folder {folder} is not a full path.",
            hint="Give the full path, for example ~/M3Resp/sessions/my_session.",
        )
    return path


def read_session_file(path: str | os.PathLike[str]) -> SessionRecord:
    """Read and check one ``session.json`` file.

    Args:
        path (str | os.PathLike[str]): The ``session.json`` file.

    Returns:
        SessionRecord: The session in the file.

    Raises:
        ServiceError: ``"session_not_found"``, ``"session_too_new"`` or
            ``"session_not_valid"``.
    """

    path = Path(path)
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise ServiceError(
            "session_not_found",
            f"The folder {path.parent} holds no M3Resp session ({SESSION_FILE} is missing).",
            status_code=status.HTTP_404_NOT_FOUND,
            hint="Choose the folder that you saved the session to.",
        ) from exc
    except (OSError, ValueError) as exc:
        raise ServiceError(
            "session_not_valid", f"The session file {path} cannot be read: {exc}."
        ) from exc

    if not isinstance(raw, dict) or raw.get("format") != SESSION_FORMAT:
        raise ServiceError(
            "session_not_valid", f"The file {path} is not an M3Resp session file."
        )
    version = raw.get("format_version")
    if isinstance(version, int) and version > SESSION_FORMAT_VERSION:
        raise ServiceError(
            "session_too_new",
            f"A newer version of M3Resp saved the session in {path.parent}.",
            hint="Install the newest version of M3Resp to open it.",
        )
    try:
        return SessionRecord.model_validate(raw)
    except ValidationError as exc:
        raise ServiceError(
            "session_not_valid",
            f"The session file {path} has values that are not valid: {exc.error_count()} problem(s).",
        ) from exc
