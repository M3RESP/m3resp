"""The shared clock of a session: the start time of each recording.

Each device has its own clock. The session puts every loaded recording on one
shared clock with one number per recording: its **start time**, the time in
seconds on the shared clock at which the first sample of the recording was
taken. Every recording keeps all its samples.

`SessionClock` is at ``session.clock``. It holds the start times
(``session.clock.start_times``), how each recording was put on the shared
clock (``session.clock.sync_methods``), and the methods that use them.

The results of each modality (breath times, signals) stay on the clock of
their own recording. The start time is added only where modalities are
compared: when breaths are moved or linked across modalities, and in the
before/after synchronization plot:

    time on the shared clock = own time - own first time + start time

The "own first time" is the time of the first sample of the recording on its
own clock. EIT files carry the time of day (a Draeger file can start at
36528.6 s), and so does ventilator data from an EIT file, which has the EIT
frame times. A ventilator reader can give the times of its recording in
``metadata["time"]``. Without such times the samples are counted from 0 s.
EMG samples are counted from the time of the first sample of the EMG
recording (``metadata["first_time"]``), which is 0 s for a loaded file.
A cut keeps the times of the kept samples, so these first times move later.

The keys of ``start_times`` and ``sync_methods`` are:

- ``"eit"`` and ``"emg"``: the loaded EIT and EMG recordings.
- ``"ventilator"``: the start time of all standalone ventilator recordings
  (loaded with ``source="ventilator"``, each with a clock of its own).
- ``"ventilator:<name>"``: the start time of one standalone ventilator
  recording, for example when a ventilator export and a monitor export were
  started at different moments. ``sync_methods`` uses this key for every
  standalone ventilator recording.

Ventilator data that came inside the EIT or EMG file was recorded on the clock
of that file, so it uses the start time and the record of that modality.

Each ventilator breath names the loaded recording it was found in, in its
metadata under ``"recording"``. `SessionClock.on_shared_clock` and
`SessionClock.on_clock_of` move it by the start time and own first time of
that recording. A breath made from a sample index without the times of the
reader has ``"times_from_zero"`` set in its metadata: its own first time is
0 s.

The values of ``sync_methods`` come from the sync vocabulary of the data model
(`m3resp.datamodel.entities.SyncMethod`): ``"manual"`` for an offset given by
hand, ``"none"`` for recordings used as they are. A recording without a record
was never synchronized; steps that compare it with a recording on another
clock warn (`SessionClock.warn_if_not_synchronized`).
"""

from __future__ import annotations

import warnings
from collections.abc import Iterable, Mapping, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np

from m3resp.adapters.ventilator_adapter import RECORDING_KEY, TIMES_FROM_ZERO_KEY
from m3resp.core.exceptions import UnsynchronizedDataWarning
from m3resp.data.events import Event, Interval
from m3resp.modalities.emg import first_sample_time
from m3resp.modalities.names import VENTILATOR, normalize_modality
from m3resp.modalities.ventilator import (
    DEFAULT_VENTILATOR_NAME,
    ventilator_clock,
    ventilator_payload,
    ventilator_raw,
    ventilator_recording,
    ventilator_recordings,
)
from m3resp.synchronization.alignment import (
    _event_modality,
    align_events_manual_offset,
    ventilator_start_key,
)

if TYPE_CHECKING:
    from m3resp.core.session import M3Session

#: The modalities a start time can be set for.
MODALITIES = ("eit", "emg", VENTILATOR)

#: An offset given by hand (`M3Session.synchronize_raw_modalities`,
#: `M3Session.synchronize_multimodal_breaths`).
MANUAL = "manual"
#: Used as it is, taken to have started with the others
#: (`M3Session.skip_synchronization`).
NONE = "none"


class SessionClock:
    """The start time of each recording of a session, and how it was found.

    Args:
        session (M3Session): The session the clock belongs to. The clock reads
            its loaded recordings, for example the first time of the EIT data.

    Attributes:
        start_times (dict[str, float]): The start time in seconds of each
            recording on the shared clock, set by
            `M3Session.synchronize_raw_modalities`. A missing entry means
            0 s, so an empty dict means that all recordings started at the
            same moment.
        sync_methods (dict[str, str]): How each recording was put on the
            shared clock (``"manual"``, ``"none"``). A recording missing here
            was never synchronized.
    """

    def __init__(self, session: M3Session) -> None:
        self._session = session
        self.start_times: dict[str, float] = {}
        self.sync_methods: dict[str, str] = {}

    def __repr__(self) -> str:
        return (
            f"SessionClock(start_times={self.start_times!r}, "
            f"sync_methods={self.sync_methods!r})"
        )

    # ---- start times ----

    def loaded_modalities(self) -> list[str]:
        """Return the modalities that have a recording loaded in the session.

        Returns:
            list[str]: ``"eit"``, ``"emg"`` and ``"ventilator"``, in this
                order, for each modality with a loaded recording.
        """

        session = self._session
        loaded = []
        if session.eit is not None:
            loaded.append("eit")
        if session.emg is not None:
            loaded.append("emg")
        if ventilator_recordings(session):
            loaded.append(VENTILATOR)
        return loaded

    def recording_start_time(self, modality: str, name: str | None = None) -> float:
        """Return the start time that applies to a recording.

        EIT and EMG use their own entry. A ventilator recording that came
        inside the EIT or EMG file uses the entry of that modality. A
        standalone ventilator recording uses its own ``"ventilator:<name>"``
        entry when there is one, and the ``"ventilator"`` entry otherwise.

        Args:
            modality (str): ``"eit"``, ``"emg"`` or ``"ventilator"``.
            name (str | None): The ventilator recording; None means the
                primary one.

        Returns:
            float: The start time in seconds. A missing entry gives 0.0.
        """

        modality = normalize_modality(modality)
        if modality != VENTILATOR:
            return float(self.start_times.get(modality, 0.0))
        recording, name = ventilator_recording(self._session, name)
        clock = ventilator_clock(recording) if recording is not None else VENTILATOR
        if clock != VENTILATOR:
            return float(self.start_times.get(clock, 0.0))
        own_key = ventilator_start_key(name)
        if own_key in self.start_times:
            return float(self.start_times[own_key])
        return float(self.start_times.get(VENTILATOR, 0.0))

    def move_start(
        self, modality: str, seconds: float, name: str | None = None
    ) -> None:
        """Move the start time of a recording later by `seconds`.

        The slice methods of the session call this after they cut `seconds`
        off the start of a recording, so the samples that are left keep
        their time on the shared clock. A standalone ventilator recording
        gets its own ``"ventilator:<name>"`` entry.

        Args:
            modality (str): ``"eit"``, ``"emg"`` or ``"ventilator"``.
            seconds (float): The time cut off the start of the recording.
            name (str | None): The ventilator recording; None means the
                primary one.
        """

        new_start = self.recording_start_time(modality, name) + float(seconds)
        self.start_times[self.clock_key(modality, name)] = new_start

    def own_first_time(self, modality: str, name: str | None = None) -> float:
        """Return the time of the first sample of a recording, on its own clock.

        For EIT, the first value of the loaded time axis, which is often the
        time of day. For EMG, ``metadata["first_time"]`` of the recording: 0 s
        for a loaded file, later after a cut (`M3Session.slice_emg`). For a
        standalone ventilator recording, the first value of the time axis
        that the reader gave in ``metadata["time"]``; without such times the
        samples are counted from 0 s, so the first time is 0.0. Ventilator
        data that came inside the EIT or EMG file is on the clock of that
        file, so it uses the first time of that recording.

        Args:
            modality (str): ``"eit"``, ``"emg"`` or ``"ventilator"``.
            name (str | None): The ventilator recording; None means the
                primary one.

        Returns:
            float: The time of the first sample in seconds.
        """

        session = self._session
        modality = normalize_modality(modality)
        if modality == "eit":
            if session.eit is None:
                return 0.0
            for obj in (session.eit.pixel_impedance, *session.eit.signals.values()):
                first = _first_time(getattr(obj, "time", None))
                if first is not None:
                    return first
            return 0.0
        if modality == "emg":
            return first_sample_time(getattr(session.emg, "data", None))
        recording, _ = ventilator_recording(session, name)
        clock = ventilator_clock(recording) if recording is not None else VENTILATOR
        if clock != VENTILATOR:
            return self.own_first_time(clock)
        payload = ventilator_payload(recording) if recording is not None else None
        metadata = (payload or {}).get("metadata") or {}
        first = _first_time(metadata.get("time"))
        return 0.0 if first is None else first

    # ---- shifts ----

    def shared_clock_shift(self, modality: str, name: str | None = None) -> float:
        """Return the seconds to add to the times of a recording to put them on the shared clock.

        The shift is the start time of the recording (`recording_start_time`)
        minus its own first time. Without a call to
        `M3Session.synchronize_raw_modalities` every start time is 0, so all
        recordings are taken to have started together.

        Args:
            modality (str): ``"eit"``, ``"emg"`` or ``"ventilator"``.
            name (str | None): The ventilator recording; None means the
                primary one.

        Returns:
            float: The shift in seconds.
        """

        start = self.recording_start_time(modality, name)
        return start - self.own_first_time(modality, name)

    def signal_clock_shift(self, signal: Any) -> float:
        """Return the seconds to add to the times of a signal to put them on the shared clock.

        The shift is `shared_clock_shift` of the recording the signal came
        from: its modality, and for a ventilator signal the recording named in
        its metadata under ``"recording"``.

        Args:
            signal (Signal): A signal with its times on the clock of its own
                recording.

        Returns:
            float: The shift in seconds.

        Raises:
            ValueError: If the modality of the signal is not EIT, EMG or
                ventilator.
        """

        modality = normalize_modality(getattr(signal, "modality", None) or "")
        if modality not in MODALITIES:
            msg = (
                f"The signal {getattr(signal, 'name', None)!r} has modality "
                f"{getattr(signal, 'modality', None)!r}, so its clock is unknown; "
                "only EIT, EMG and ventilator signals can be put on the shared "
                "clock."
            )
            raise ValueError(msg)
        name = None
        if modality == VENTILATOR:
            name = (getattr(signal, "metadata", None) or {}).get(RECORDING_KEY)
            if name not in (getattr(self._session, "ventilators", {}) or {}):
                name = None
        return self.shared_clock_shift(modality, name)

    def shared_clock_shifts(self) -> dict[str, float]:
        """Return `shared_clock_shift` for every modality.

        Returns:
            dict[str, float]: The shift in seconds, by modality name.
        """

        return {modality: self.shared_clock_shift(modality) for modality in MODALITIES}

    def event_clock_shift(self, event: Event | Interval) -> float:
        """Return `shared_clock_shift` of the recording that `event` came from.

        For a ventilator event, the recording is the one named in its metadata
        under ``"recording"``. Without a name, or when no recording with that
        name is loaded, it is the primary ventilator recording. A ventilator
        event with ``"times_from_zero"`` set in its metadata has times that
        count from 0 s, so its shift is the start time of the recording.

        Args:
            event (Event | Interval): An event, interval or breath on the
                clock of its own recording.

        Returns:
            float: Seconds to add to the times of `event` to put them on the
                shared clock.

        Raises:
            TypeError: If `event` is other than an ``Event`` or ``Interval``.
        """

        modality = normalize_modality(_event_modality(event))
        name = None
        if modality == VENTILATOR:
            metadata = event.metadata or {}
            name = metadata.get(RECORDING_KEY)
            if name not in (getattr(self._session, "ventilators", {}) or {}):
                name = None
            if metadata.get(TIMES_FROM_ZERO_KEY):
                return self.recording_start_time(modality, name)
        return self.shared_clock_shift(modality, name)

    def on_shared_clock(
        self,
        events: Sequence[Event | Interval],
        offsets_seconds: Mapping[str, float] | None = None,
    ) -> list[Any]:
        """Return copies of events or intervals with their times on the shared clock.

        Each copy is moved by `event_clock_shift`, plus the offset of its
        modality in `offsets_seconds`.

        Args:
            events (Sequence[Event | Interval]): Events, intervals or breaths,
                each on the clock of its own recording.
            offsets_seconds (Mapping[str, float] | None): Extra seconds to add,
                by modality. A missing modality adds 0 s.

        Returns:
            list[Any]: One copy per event, in input order, with its times in
                seconds on the shared clock.

        Raises:
            TypeError: If an item is other than an ``Event`` or ``Interval``.
        """

        offsets = {
            normalize_modality(modality): float(offset)
            for modality, offset in (offsets_seconds or {}).items()
        }
        moved: list[Any] = []
        for event in events:
            modality = normalize_modality(_event_modality(event))
            shift = self.event_clock_shift(event) + offsets.get(modality, 0.0)
            moved.extend(align_events_manual_offset([event], shift))
        return moved

    def on_clock_of(self, events: Sequence[Interval], modality: str) -> list[Any]:
        """Return copies of intervals or breaths with their times on the clock of `modality`.

        Each interval has its times on the clock of its own recording. The
        shift of an interval is ``event_clock_shift(interval) -
        shared_clock_shift(modality)``, so intervals of `modality` keep their
        times. A ventilator interval uses the shift of the recording named in
        its metadata (see `event_clock_shift`).

        Args:
            events (Sequence[Interval]): Intervals or breaths, each on the
                clock of its own recording.
            modality (str): The modality whose clock the times are moved to,
                for example ``"eit"``.

        Returns:
            list[Any]: One copy per interval, in input order, with start, end
                and any extremum time in seconds on the clock of `modality`.
        """

        target = self.shared_clock_shift(modality)
        return self.on_shared_clock(
            events,
            {own: -target for own in {_event_modality(event) for event in events}},
        )

    # ---- synchronization records ----

    def recording_keys(self) -> list[str]:
        """Return the `sync_methods` keys of every loaded recording with a clock of its own.

        Returns:
            list[str]: ``"eit"``, ``"emg"``, and ``"ventilator:<name>"`` for
                each standalone ventilator recording.
        """

        session = self._session
        keys = []
        if session.eit is not None:
            keys.append("eit")
        if session.emg is not None:
            keys.append("emg")
        named = session.ventilators or (
            {DEFAULT_VENTILATOR_NAME: ventilator_raw(session)}
            if ventilator_raw(session) is not None
            else {}
        )
        for name, recording in named.items():
            if ventilator_clock(recording) == VENTILATOR:
                keys.append(ventilator_start_key(name))
        return keys

    def clock_key(self, modality: str, name: str | None = None) -> str:
        """Return the key of the clock that a recording of `modality` is on.

        Ventilator data from the EIT or EMG file gives the key of that
        modality. A standalone ventilator recording gives
        ``"ventilator:<name>"``.

        Args:
            modality (str): ``"eit"``, ``"emg"`` or ``"ventilator"``.
            name (str | None): The ventilator recording; None means the
                primary one.

        Returns:
            str: The key in `sync_methods` (and in `start_times` for EIT, EMG
                and a ventilator recording with a start time of its own).
        """

        modality = normalize_modality(modality)
        if modality != VENTILATOR:
            return modality
        recording, name = ventilator_recording(self._session, name)
        clock = ventilator_clock(recording) if recording is not None else VENTILATOR
        return clock if clock != VENTILATOR else ventilator_start_key(name)

    def forget(self, key: str) -> None:
        """Remove the start time and the synchronization record of a recording.

        The session calls this when it loads a recording again.

        Args:
            key (str): The key of the recording, for example ``"eit"`` or
                ``"ventilator:monitor"``.
        """

        self.start_times.pop(key, None)
        self.sync_methods.pop(key, None)

    def warn_if_not_synchronized(
        self, modalities: Iterable[str], *, action: str
    ) -> None:
        """Warn when `action` compares recordings that were never synchronized.

        No warning is given when all the recordings share one clock (for
        example EMG and the airway pressure recorded in the same file), or
        when every recording has a record in `sync_methods`, ``"none"`` from
        `M3Session.skip_synchronization` included.

        Args:
            modalities (Iterable[str]): The modalities whose data `action`
                compares.
            action (str): The name of the step or method, for the message.

        Warns:
            UnsynchronizedDataWarning: When at least two clocks are compared
                and one of them has no record in `sync_methods`.
        """

        keys = sorted({self.clock_key(modality) for modality in modalities})
        if len(keys) < 2:
            return
        missing = [key for key in keys if key not in self.sync_methods]
        if not missing:
            return
        if missing == keys:
            not_synchronized = "they were never synchronized"
        else:
            verb = "was" if len(missing) == 1 else "were"
            not_synchronized = f"{_describe(missing)} {verb} never synchronized"
        warnings.warn(
            f"{action} compares {_describe(keys)} as if they started at the same "
            f"moment, but {not_synchronized}. Set their start times with "
            "session.synchronize_raw_modalities(...), or call "
            "session.skip_synchronization() if they really did start together.",
            UnsynchronizedDataWarning,
            stacklevel=3,
        )


def _first_time(time: Any) -> float | None:
    """Return the first value of a time axis, or None when there is none."""

    if time is None:
        return None
    values = np.asarray(time, dtype=float)
    return float(values.flat[0]) if values.size else None


def _describe(keys: list[str]) -> str:
    """Return the recordings of `keys` in words, for a warning message."""

    labels = []
    for key in keys:
        if key.startswith(ventilator_start_key("")):
            labels.append(f"ventilator recording {key.split(':', 1)[1]!r}")
        else:
            labels.append(f"the {key.upper()} recording")
    if len(labels) == 1:
        return labels[0]
    return ", ".join(labels[:-1]) + " and " + labels[-1]
