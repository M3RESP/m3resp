"""Synthetic signals to try the signal plots of the interface.

With the environment variable ``M3RESP_GUI_DEMO=1``, ``m3resp gui`` puts
these signals in the open session, so that the plots can be checked before
any file is loaded. Simple formulas make them: their shapes look like a
diaphragm EMG and an airway pressure.
"""

from __future__ import annotations

import numpy as np

from m3resp.data.signals import Signal

DEMO_RECORDING = "demo"
"""Name of the recording that holds the demo signals."""

DEMO_ENV_VAR = "M3RESP_GUI_DEMO"
"""Environment variable that adds the demo signals when it is ``"1"``."""


def demo_signals(
    duration: float = 1800.0,
    emg_sample_frequency: float = 2048.0,
    pressure_sample_frequency: float = 100.0,
    seed: int = 0,
) -> list[Signal]:
    """Make a synthetic diaphragm EMG and a synthetic airway pressure.

    Both signals start at 0 s and share one breathing pattern: 18 breaths
    per minute, with the inspiration in the first third of each breath.

    Args:
        duration (float): Length of the signals, in seconds.
        emg_sample_frequency (float): Sample frequency of the EMG, in Hz.
        pressure_sample_frequency (float): Sample frequency of the pressure,
            in Hz.
        seed (int): Seed of the random noise, so that each call gives the
            same signals.

    Returns:
        list[Signal]: The EMG (``"EMGdi"``, µV) and the airway pressure
        (``"Paw"``, cmH2O).
    """

    rng = np.random.default_rng(seed)

    emg_time = np.arange(round(duration * emg_sample_frequency)) / emg_sample_frequency
    activity = _inspiration(emg_time) ** 1.6
    heart_phase = (emg_time * 72.0 / 60.0) % 1.0
    ecg = 380.0 * np.exp(-(((heart_phase - 0.12) / 0.006) ** 2)) - 120.0 * np.exp(
        -(((heart_phase - 0.135) / 0.005) ** 2)
    )
    drift = 15.0 * np.sin(2.0 * np.pi * 0.03 * emg_time)
    emg = (3.0 + 40.0 * activity) * rng.standard_normal(emg_time.size) + ecg + drift

    pressure_time = (
        np.arange(round(duration * pressure_sample_frequency))
        / pressure_sample_frequency
    )
    pressure = (
        5.0
        + 8.0 * _inspiration(pressure_time) ** 0.5
        + 0.1 * rng.standard_normal(pressure_time.size)
    )

    return [
        Signal(
            values=emg,
            time=emg_time,
            sample_frequency=emg_sample_frequency,
            unit="µV",
            name="EMGdi",
            modality="emg",
            category="electrical_potential",
            channel="ch 1",
            source="m3resp.gui.demo",
            metadata={"label": "EMGdi · diaphragm (synthetic)"},
        ),
        Signal(
            values=pressure,
            time=pressure_time,
            sample_frequency=pressure_sample_frequency,
            unit="cmH2O",
            name="Paw",
            modality="ventilator",
            category="airway_pressure",
            channel="Paw",
            source="m3resp.gui.demo",
            metadata={"label": "Paw · airway pressure (synthetic)"},
        ),
    ]


def _inspiration(time: np.ndarray, rate_per_minute: float = 18.0) -> np.ndarray:
    """Return 0 to 1: a half sine wave in the first third of each breath, else 0."""

    phase = (time * rate_per_minute / 60.0) % 1.0
    return np.where(phase < 1.0 / 3.0, np.sin(3.0 * np.pi * phase), 0.0)
