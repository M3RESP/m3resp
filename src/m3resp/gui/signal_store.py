"""The signals of the open session that the interface can plot.

Each signal is an engine :class:`~m3resp.data.signals.Signal` and has a
name of three parts: its modality, its recording and its own name. The
signal plots of the interface ask for the points of one signal at a time.
"""

from __future__ import annotations

import threading
from typing import get_args

import numpy as np

from m3resp.data.signals import Signal
from m3resp.gui.errors import ServiceError
from m3resp.gui.models import PlotModality, SignalInfo

PLOT_MODALITIES: tuple[str, ...] = get_args(PlotModality)
"""Modalities that the interface plots."""


class SignalStore:
    """The signals that the interface can plot, kept in memory.

    The store is safe to use from more than one thread.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._signals: dict[tuple[str, str, str], tuple[Signal, SignalInfo]] = {}

    def add(self, recording: str, signal: Signal) -> SignalInfo:
        """Add a signal, or replace the signal with the same name.

        Args:
            recording (str): Name of the recording that holds the signal.
            signal (Signal): The signal. Its ``modality`` must be ``"eit"``,
                ``"emg"`` or ``"ventilator"``, its ``name`` must be set, its
                values must have one dimension, and its time must be in
                seconds, finite and strictly increasing.

        Returns:
            SignalInfo: The description of the signal for the interface.

        Raises:
            ValueError: If the signal has another modality, no name, fewer
                than two samples, values with more than one dimension, or a
                time that is not finite and strictly increasing.
        """

        if signal.modality not in PLOT_MODALITIES:
            msg = (
                f"The interface plots signals of the modalities "
                f"{', '.join(PLOT_MODALITIES)}; this signal has modality "
                f"{signal.modality!r}."
            )
            raise ValueError(msg)
        if not signal.name:
            msg = "A signal for the interface must have a name."
            raise ValueError(msg)
        time = np.asarray(signal.time, dtype=float)
        if time.size < 2:
            msg = f"Signal {signal.name!r} has {time.size} samples; a plot needs at least two."
            raise ValueError(msg)
        if np.ndim(signal.values) != 1:
            msg = (
                f"Signal {signal.name!r} has values with shape "
                f"{np.shape(signal.values)}; a plot needs one value per time."
            )
            raise ValueError(msg)
        if not (np.all(np.isfinite(time)) and np.all(np.diff(time) > 0)):
            msg = f"The time of signal {signal.name!r} must be finite and strictly increasing."
            raise ValueError(msg)
        info = signal_info(recording, signal)
        with self._lock:
            self._signals[(signal.modality, recording, signal.name)] = (signal, info)
        return info

    def get(
        self, modality: str, recording: str, name: str
    ) -> tuple[Signal, SignalInfo]:
        """Return one signal and its description.

        Args:
            modality (str): Modality of the signal.
            recording (str): Name of its recording.
            name (str): Name of the signal.

        Returns:
            tuple[Signal, SignalInfo]: The signal and its description.

        Raises:
            ServiceError: ``signal_not_found`` (status 404) when the open
                session has no such signal.
        """

        with self._lock:
            stored = self._signals.get((modality, recording, name))
        if stored is None:
            raise ServiceError(
                "signal_not_found",
                f"The open session has no {modality} signal {name!r} "
                f"in recording {recording!r}.",
                status_code=404,
                hint="Load the file of this recording on 1 · Prepare.",
            )
        return stored

    def infos(self) -> list[SignalInfo]:
        """Return the description of every signal, in the order they were added."""

        with self._lock:
            return [info for _, info in self._signals.values()]

    def clear(self) -> None:
        """Remove all signals."""

        with self._lock:
            self._signals.clear()


def signal_info(recording: str, signal: Signal) -> SignalInfo:
    """Describe a signal for the interface.

    Args:
        recording (str): Name of the recording that holds the signal.
        signal (Signal): The signal, with its time in seconds.

    Returns:
        SignalInfo: Name, unit, sample frequency and time range of the signal.
    """

    time = np.asarray(signal.time, dtype=float)
    name = signal.name or ""
    return SignalInfo.model_validate(
        {
            "modality": signal.modality,
            "recording": recording,
            "signal": name,
            "label": str(signal.metadata.get("label", name)),
            "unit": signal.unit or "",
            "sample_frequency": signal.sample_frequency,
            "start": float(time[0]),
            "end": float(time[-1]),
            "samples": int(time.size),
        }
    )
