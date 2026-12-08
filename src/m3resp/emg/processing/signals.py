"""Standalone signal-shaping helpers used by the ReSurfEMG and by
EMG pipeline steps that need the same ventilator-channel/event-index shaping.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from m3resp.adapters.ventilator_adapter import DEFAULT_CHANNELS, split_channels

if TYPE_CHECKING:
    from collections.abc import Sequence

    from m3resp.data.events import BreathEvent


# TODO
def ventilator_signals(
    ventilator: Any | None,
    *,
    airway_pressure_channel: int | None = None,
    flow_channel: int | None = None,
    volume_channel: int | None = None,
    channels: Any = DEFAULT_CHANNELS,
    fs: float | None = None,
) -> dict[str, Any] | None:
    """Extract the ventilator channels used for EMG postprocessing.

    Args:
        ventilator (Any | None): Dict with array and metadata, or a numeric array
            with shape (channels, samples). None indicates unavailable data.
        airway_pressure_channel (int | None): Explicit zero-based pressure index.
        flow_channel (int | None): Explicit zero-based flow index.
        volume_channel (int | None): Explicit zero-based volume index.
        channels (Any): Names to extract; defaults to airway_pressure, flow and
            volume. Labels and fallback positions follow `split_channels`.
        fs (float | None): Sampling rate in Hz; overrides metadata fs.

    Returns:
        dict[str, Any] | None: Channel bundle from `split_channels`, including
            per-channel units and fs in Hz, or None when ventilator is None.

    Raises:
        TypeError: If the array or sampling rate is missing.
        ValueError: If a channel name or index selection is invalid.
        UnresolvedChannelError: If a requested channel cannot be identified.
        IndexError: If a resolved index exceeds the available channels.
    """
    if ventilator is None:
        return None

    metadata = ventilator.get("metadata", {}) if isinstance(ventilator, dict) else {}
    array = ventilator.get("array") if isinstance(ventilator, dict) else ventilator
    if array is None:
        msg = "Ventilator postprocessing input needs an array."
        raise TypeError(msg)

    if fs is None and not metadata.get("fs"):
        msg = "Ventilator postprocessing input needs a sampling rate."
        raise TypeError(msg)

    return split_channels(
        {"array": array, "metadata": metadata},
        channels=channels,
        airway_pressure_channel=airway_pressure_channel,
        flow_channel=flow_channel,
        volume_channel=volume_channel,
        fs=fs,
    )


def peak_indices_from_events(
    events: Sequence[BreathEvent] | None, fs: float, first_time: float = 0.0
) -> list[int]:
    """Get the sample indices of the peak times of `events`.

    Sample ``i`` is at ``first_time + i / fs``. A peak time that lies within
    1e-6 of a sample interval below a sample counts as that sample.

    Args:
        events (Sequence[BreathEvent] | None): The breaths.
        fs (float): Sampling rate of the signal, in Hz.
        first_time (float): Time of the first sample, in seconds (see
            `m3resp.modalities.emg.first_sample_time`).

    Returns:
        list[int]: One sample index for each breath with a peak time.
    """
    if events is None:
        return []
    return [
        _sample_index(event.extremum_time - first_time, fs)
        for event in events
        if event.extremum_time is not None
    ]


def _sample_index(seconds: float, fs: float) -> int:
    """Return the last sample at or before `seconds`, with a 1e-6 sample tolerance."""
    samples = seconds * fs
    nearest = round(samples)
    if abs(samples - nearest) <= 1e-6:
        return int(nearest)
    return int(samples)
