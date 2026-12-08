"""Sequences: named time windows of the recordings of one session.

A sequence is a part of a measurement that is analysed on its own, for
example one PEEP step of a PEEP trial. It holds:

- a name,
- its time windows, each a start and an end in seconds,
- the clock of those times (``"shared"``: the shared clock of the session),
- the modalities it covers (``"eit"``, ``"emg"``, ``"ventilator"``),
- the start times and synchronization methods of the session
  (`m3resp.synchronization.clock.SessionClock`), so a saved sequence puts the
  recordings on the shared clock when they are loaded again.

`M3Session.cut_sequence` gives a new session with the recordings cut to the
window of a sequence. In a workflow, ``sync.read_sequence`` reads a sequence
file, and the load steps (``eit.load``, ``emg.load``, ``ventilator.load``)
take it as their ``sequence`` input.

A window keeps the samples with ``start <= t < end``, so two sequences that
meet at one time share no sample. A sequence can store several windows:
`M3Session.cut_windows` gives one new session for each window.
"""

from __future__ import annotations

import itertools
import json
import math
import os
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import yaml

from m3resp.modalities.names import VENTILATOR, normalize_modality
from m3resp.processing.slicing import SLICE_CLOCKS

if TYPE_CHECKING:
    from m3resp.core.session import M3Session
    from m3resp.processing.slicing import SliceClock

#: The modalities a sequence can cover.
SEQUENCE_MODALITIES = ("eit", "emg", VENTILATOR)

_KEYS = ("name", "windows", "modalities", "clock", "start_times", "sync_methods")


@dataclass(frozen=True)
class RecordingSequence:
    """Named time windows of the recordings of one session.

    Args:
        name (str): Name of the sequence, for example ``"PEEP 12"``.
        windows (tuple[tuple[float, float], ...]): The time windows as
            (start, end) pairs in seconds, in time order. Each window keeps
            the samples with ``start <= t < end``.
        modalities (tuple[str, ...]): The modalities the sequence covers:
            ``"eit"``, ``"emg"`` and ``"ventilator"``.
        clock (str): The clock of the window times: ``"shared"`` for the
            shared clock of the session, or ``"own"`` for the clock of the
            one recording of a sequence with one modality.
        start_times (dict[str, float]): The start time of each recording on
            the shared clock, in seconds, with the keys of
            ``session.clock.start_times``.
        sync_methods (dict[str, str]): How each recording was put on the
            shared clock, with the keys of ``session.clock.sync_methods``.

    Raises:
        ValueError: If the name is empty, there is no window, a window has
            its start at or after its end, the windows overlap or are out of
            time order, a modality is unknown or given twice, or the clock is
            unknown or ``"own"`` with more than one modality.
    """

    name: str
    windows: tuple[tuple[float, float], ...]
    modalities: tuple[str, ...]
    clock: SliceClock = "shared"
    start_times: dict[str, float] = field(default_factory=dict)
    sync_methods: dict[str, str] = field(default_factory=dict)

    def __hash__(self) -> int:
        """Return a hash of all fields, with the start times and methods as sorted pairs."""

        return hash(
            (
                self.name,
                self.windows,
                self.modalities,
                self.clock,
                tuple(sorted(self.start_times.items())),
                tuple(sorted(self.sync_methods.items())),
            )
        )

    def __post_init__(self) -> None:
        name = str(self.name).strip()
        if not name:
            msg = "A sequence needs a name."
            raise ValueError(msg)
        windows = tuple(_window(name, window) for window in self.windows)
        if not windows:
            msg = f"Sequence {name!r} has no time window."
            raise ValueError(msg)
        for (_, end), (start, _) in itertools.pairwise(windows):
            if start < end:
                msg = (
                    f"Sequence {name!r}: the windows overlap or are out of "
                    f"time order (a window starts at {start} s, before the end "
                    f"of the window before it at {end} s)."
                )
                raise ValueError(msg)
        modalities = tuple(normalize_modality(item) for item in self.modalities)
        unknown = [item for item in modalities if item not in SEQUENCE_MODALITIES]
        if unknown or not modalities or len(set(modalities)) != len(modalities):
            choices = ", ".join(repr(item) for item in SEQUENCE_MODALITIES)
            msg = (
                f"Sequence {name!r}: the modalities must be one or more of "
                f"{choices}, each once; got {list(self.modalities)}."
            )
            raise ValueError(msg)
        if self.clock not in SLICE_CLOCKS:
            choices = " or ".join(repr(choice) for choice in SLICE_CLOCKS)
            msg = f"Sequence {name!r}: clock must be {choices}; got {self.clock!r}."
            raise ValueError(msg)
        if self.clock == "own" and len(modalities) > 1:
            msg = (
                f"Sequence {name!r}: the times of a sequence with several "
                "modalities are on the shared clock (clock='shared'), because "
                "each recording has a clock of its own."
            )
            raise ValueError(msg)
        object.__setattr__(self, "name", name)
        object.__setattr__(self, "windows", windows)
        object.__setattr__(self, "modalities", modalities)
        object.__setattr__(
            self,
            "start_times",
            {str(key): float(value) for key, value in self.start_times.items()},
        )
        object.__setattr__(
            self,
            "sync_methods",
            {str(key): str(value) for key, value in self.sync_methods.items()},
        )

    @classmethod
    def from_session(
        cls,
        session: M3Session,
        name: str,
        windows: Iterable[Iterable[float]],
        *,
        modalities: Iterable[str] | None = None,
        clock: SliceClock = "shared",
    ) -> RecordingSequence:
        """Make a sequence with the start times of a session.

        Args:
            session (M3Session): The session whose recordings the sequence
                covers. Its start times and synchronization methods are
                copied.
            name (str): Name of the sequence.
            windows (Iterable[Iterable[float]]): The (start, end) pairs in
                seconds.
            modalities (Iterable[str] | None): The modalities to cover. None
                takes every modality with a loaded recording.
            clock (str): ``"shared"`` or ``"own"``: the clock of the window
                times.

        Returns:
            RecordingSequence: The new sequence.
        """

        chosen = session.clock.loaded_modalities() if modalities is None else modalities
        return cls(
            name=name,
            windows=tuple(_window(name, window) for window in windows),
            modalities=tuple(chosen),
            clock=clock,
            start_times=dict(session.clock.start_times),
            sync_methods=dict(session.clock.sync_methods),
        )

    @property
    def window(self) -> tuple[float, float]:
        """The one time window of the sequence, as (start, end) in seconds.

        Raises:
            ValueError: If the sequence has more than one window.
        """

        if len(self.windows) > 1:
            msg = (
                f"Sequence {self.name!r} has {len(self.windows)} windows. A cut "
                "takes one window: use M3Session.cut_windows for one session "
                "for each window."
            )
            raise ValueError(msg)
        return self.windows[0]

    @property
    def duration(self) -> float:
        """The total length of the windows, in seconds."""

        return sum(end - start for start, end in self.windows)

    def start_times_of(
        self, modality: str, name: str | None = None
    ) -> dict[str, float]:
        """Return the start times that belong to one recording.

        Args:
            modality (str): ``"eit"``, ``"emg"`` or ``"ventilator"``.
            name (str | None): The name of a ventilator recording.

        Returns:
            dict[str, float]: The entries of `start_times` for that
                recording: ``"eit"`` or ``"emg"``, or ``"ventilator"`` and
                ``"ventilator:<name>"``.
        """

        keys = _clock_keys(modality, name)
        return {key: value for key, value in self.start_times.items() if key in keys}

    def sync_methods_of(self, modality: str, name: str | None = None) -> dict[str, str]:
        """Return the synchronization methods that belong to one recording.

        Args:
            modality (str): ``"eit"``, ``"emg"`` or ``"ventilator"``.
            name (str | None): The name of a ventilator recording.

        Returns:
            dict[str, str]: The entries of `sync_methods` for that recording.
        """

        keys = _clock_keys(modality, name)
        return {key: value for key, value in self.sync_methods.items() if key in keys}

    def to_dict(self) -> dict[str, Any]:
        """Return the sequence as a dictionary of plain values.

        Returns:
            dict[str, Any]: ``name``, ``windows`` (a list of [start, end]
                lists), ``modalities``, ``clock``, ``start_times`` and
                ``sync_methods``.
        """

        return {
            "name": self.name,
            "windows": [[start, end] for start, end in self.windows],
            "modalities": list(self.modalities),
            "clock": self.clock,
            "start_times": dict(self.start_times),
            "sync_methods": dict(self.sync_methods),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> RecordingSequence:
        """Make a sequence from the dictionary of `to_dict`.

        Args:
            data (Mapping[str, Any]): ``name``, ``windows`` and
                ``modalities``, and optionally ``clock`` (default
                ``"shared"``), ``start_times`` and ``sync_methods``.

        Returns:
            RecordingSequence: The sequence.

        Raises:
            TypeError: If the windows are not a list.
            ValueError: If a key is missing or unknown, or a value is wrong.
        """

        unknown = sorted(set(data) - set(_KEYS))
        missing = [key for key in ("name", "windows", "modalities") if key not in data]
        if unknown or missing:
            problems = []
            if missing:
                problems.append(f"missing {missing}")
            if unknown:
                problems.append(f"unknown {unknown}")
            msg = f"A sequence has the keys {list(_KEYS)}: {', '.join(problems)}."
            raise ValueError(msg)
        windows = data["windows"]
        modalities = data["modalities"]
        if isinstance(modalities, str):
            modalities = [modalities]
        if not isinstance(windows, list | tuple):
            msg = "The windows of a sequence are a list of [start, end] pairs."
            raise TypeError(msg)
        return cls(
            name=data["name"],
            windows=tuple(_window(str(data["name"]), window) for window in windows),
            modalities=tuple(modalities),
            clock=data.get("clock", "shared"),
            start_times=dict(data.get("start_times") or {}),
            sync_methods=dict(data.get("sync_methods") or {}),
        )

    def save(self, path: str | os.PathLike[str]) -> Path:
        """Write the sequence to a YAML or JSON file.

        Args:
            path (str | os.PathLike[str]): The file to write. A ``.json``
                suffix writes JSON, every other suffix YAML.

        Returns:
            Path: The path of the written file.
        """

        return _write(Path(path), self.to_dict())


def read_sequences(path: str | os.PathLike[str]) -> dict[str, RecordingSequence]:
    """Read the sequences of a YAML or JSON file.

    The file holds one sequence (the dictionary of `RecordingSequence.to_dict`),
    or a ``sequences`` list of them (as written by `save_sequences`).

    Args:
        path (str | os.PathLike[str]): The file to read.

    Returns:
        dict[str, RecordingSequence]: The sequences by name, in file order.

    Raises:
        OSError: If the file cannot be read.
        TypeError: If the file holds no mapping, or ``sequences`` is no list.
        ValueError: If a sequence has a missing or unknown key or a wrong
            value, or two sequences have the same name.
    """

    source = Path(path)
    text = source.read_text(encoding="utf-8")
    data = (
        json.loads(text) if source.suffix.lower() == ".json" else yaml.safe_load(text)
    )
    if not isinstance(data, Mapping):
        msg = f"{source} does not hold a sequence (a mapping with a name and windows)."
        raise TypeError(msg)
    if set(data) != {"sequences"}:
        sequence = RecordingSequence.from_dict(data)
        return {sequence.name: sequence}
    items = data["sequences"]
    if not isinstance(items, list):
        msg = f"{source}: 'sequences' is a list of sequences."
        raise TypeError(msg)
    sequences: dict[str, RecordingSequence] = {}
    for item in items:
        if not isinstance(item, Mapping):
            msg = f"{source}: each item of 'sequences' is a mapping."
            raise TypeError(msg)
        sequence = RecordingSequence.from_dict(item)
        if sequence.name in sequences:
            msg = f"{source}: two sequences are named {sequence.name!r}."
            raise ValueError(msg)
        sequences[sequence.name] = sequence
    return sequences


def read_sequence(
    path: str | os.PathLike[str], name: str | None = None
) -> RecordingSequence:
    """Read one sequence from a YAML or JSON file.

    Args:
        path (str | os.PathLike[str]): The file to read (see
            `read_sequences`).
        name (str | None): The name of the sequence. None takes the only
            sequence of the file.

    Returns:
        RecordingSequence: The sequence.

    Raises:
        OSError: If the file cannot be read.
        TypeError: If the file holds no mapping, or ``sequences`` is no list.
        ValueError: If no sequence has this name, ``name`` is None and the
            file holds several sequences, or a sequence is wrong.
    """

    sequences = read_sequences(path)
    if name is None:
        if len(sequences) > 1:
            msg = (
                f"{Path(path)} holds {len(sequences)} sequences; choose one "
                f"by name: {list(sequences)}."
            )
            raise ValueError(msg)
        return next(iter(sequences.values()))
    if name not in sequences:
        msg = f"{Path(path)} has no sequence named {name!r}: {list(sequences)}."
        raise ValueError(msg)
    return sequences[name]


def save_sequences(
    sequences: Iterable[RecordingSequence], path: str | os.PathLike[str]
) -> Path:
    """Write several sequences to one YAML or JSON file.

    Args:
        sequences (Iterable[RecordingSequence]): The sequences, each with
            its own name.
        path (str | os.PathLike[str]): The file to write. A ``.json`` suffix
            writes JSON, every other suffix YAML.

    Returns:
        Path: The path of the written file.

    Raises:
        ValueError: If two sequences have the same name.
    """

    items = list(sequences)
    names = [sequence.name for sequence in items]
    if len(set(names)) != len(names):
        msg = f"Each sequence needs its own name; got {names}."
        raise ValueError(msg)
    return _write(Path(path), {"sequences": [item.to_dict() for item in items]})


def _write(target: Path, data: Mapping[str, Any]) -> Path:
    """Write `data` as JSON (``.json`` suffix) or YAML."""

    if target.suffix.lower() == ".json":
        text = json.dumps(data, indent=2) + "\n"
    else:
        text = yaml.safe_dump(dict(data), sort_keys=False, default_flow_style=None)
    target.write_text(text, encoding="utf-8")
    return target


def _clock_keys(modality: str, name: str | None) -> set[str]:
    """Return the clock keys of one recording, as in ``session.clock.start_times``."""

    modality = normalize_modality(modality)
    keys = {modality}
    if modality == VENTILATOR and name is not None:
        keys.add(f"{VENTILATOR}:{name}")
    return keys


def _window(name: str, window: Any) -> tuple[float, float]:
    """Return one window as two floats, after a check of its values."""

    try:
        start, end = (float(value) for value in window)
    except (TypeError, ValueError):
        msg = (
            f"Sequence {name!r}: each window is a pair [start, end] of times "
            f"in seconds; got {window!r}."
        )
        raise ValueError(msg) from None
    if not (math.isfinite(start) and math.isfinite(end)) or start >= end:
        msg = (
            f"Sequence {name!r}: a window needs a start before its end; got "
            f"[{start}, {end}]."
        )
        raise ValueError(msg)
    return start, end
