"""Shared helpers for the registered ventilator workflow step modules.

The ventilator steps pass m3resp data between each other, as the EMG and EIT
steps do: a mapping of channel key to ``Signal`` for the split recording
(``ventilator_signals``), a list of ``BreathEvent``s for the ventilator breaths
and for the occlusion (Pocc) manoeuvres, an ``IntervalData`` for each
per-breath value and a list of ``QualityFlag``s for each check. The array math
is done by ``m3resp.processing`` and ``m3resp.emg.processing``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from m3resp.core.exceptions import MissingModalityDataError
from m3resp.data.events import BreathEvent
from m3resp.data.signals import Signal
from m3resp.modalities.names import VENTILATOR
from m3resp.ventilator import CHANNEL_CATEGORIES
from m3resp.ventilator.processing.core import to_signals
from m3resp.workflows.registry import StepArtifact

# The EMG steps' input checks and session helpers apply unchanged.
from m3resp.workflows.steps.emg._shared import (  # noqa: F401 (re-exported)
    _SESSION_ARTIFACT,
    _as_breaths,
    _as_interval_data,
    _as_signal,
    _step_provenance,
    _store_flags,
    _store_interval_data,
    _store_parameter,
    _tag_flags,
)

#: Artifact type of the split ventilator recording: channel key -> ``Signal``.
VENTILATOR_SIGNALS = "ventilator_signal_map"

_SIGNALS_INPUT = StepArtifact(
    name="ventilator_signals",
    artifact_type=VENTILATOR_SIGNALS,
    default_context_key="ventilator_signals",
    description="Ventilator channels from 'ventilator.channels': channel key -> Signal.",
)

_BREATHS_INPUT = StepArtifact(
    name="ventilator_breath_events",
    artifact_type="breath_event_list",
    default_context_key="ventilator_breath_events",
    description="Ventilator breaths from 'ventilator.detect_breaths' or 'ventilator.detect_pressure_breaths'.",
)

_POCC_INPUT = StepArtifact(
    name="pocc_events",
    artifact_type="breath_event_list",
    default_context_key="pocc_events",
    description="Occlusion (Pocc) manoeuvres from 'ventilator.find_occluded_breaths', with their start and end once 'ventilator.pocc_intervals' has run.",
)


def _provenance(
    step: str, function: str, parameters: dict[str, Any], *, module: str
) -> dict[str, Any]:
    """The ``_provenance`` of a ventilator step computed by ``module.function``."""

    return _step_provenance(
        source_function=f"{module}.{function}",
        operation=step,
        parameters=parameters,
        implementation=module,
    )


def _bundle_signals(bundle: Mapping[str, Any]) -> dict[str, Signal]:
    """The channels of a `split_channels` bundle as ``Signal``s, by channel key.

    Each signal carries the channel's physical quantity in ``category``, its
    key in ``channel``, its recorded unit, and the file label and column in
    ``metadata``. The first channel of each quantity comes first, so it is
    the one `_channel` picks.
    """

    signals = to_signals({**bundle, "raw": bundle["channels"]})
    labels = bundle.get("labels") or {}
    indices = bundle.get("channel_indices") or {}
    by_key: dict[str, Signal] = {}
    for signal in signals:
        key = str(signal.channel)
        signal.metadata.update(
            {"label": labels.get(key), "channel_index": indices.get(key)}
        )
        by_key[key] = signal
    primary = bundle.get("primary") or {}
    # Primary channels first, in the order of `bundle["primary"]`.
    ordered = [key for key in primary.values() if key in by_key]
    ordered += [key for key in by_key if key not in ordered]
    return {key: by_key[key] for key in ordered}


def _as_ventilator_signals(value: Any, *, step: str) -> dict[str, Signal]:
    """Return the ``ventilator_signals`` input: a mapping of key to ``Signal``.

    Raises:
        TypeError: If ``value`` is not such a mapping.
    """

    if not isinstance(value, Mapping) or not all(
        isinstance(signal, Signal) for signal in value.values()
    ):
        msg = (
            f"{step}: 'ventilator_signals' must map channel keys to m3resp "
            f"Signals (the output of 'ventilator.channels'), got "
            f"{type(value).__name__}."
        )
        raise TypeError(msg)
    return dict(value)


def _find_channel(signals: Mapping[str, Signal], quantity: str) -> Signal | None:
    """The main signal of a quantity ("airway_pressure", "flow", "volume", ...).

    The channel with that exact key, else the first one of the quantity's
    category (e.g. "airway_pressure__pod" when only a pod pressure was split).
    """

    if quantity in signals:
        return signals[quantity]
    category = CHANNEL_CATEGORIES.get(quantity)
    for signal in signals.values():
        if category is not None and signal.category == category:
            return signal
    return None


def _channel(signals: Mapping[str, Signal], quantity: str, *, step: str) -> Signal:
    """Like `_find_channel`, but raise when the quantity is missing.

    Raises:
        MissingModalityDataError: If no channel of the quantity was split.
    """

    signal = _find_channel(signals, quantity)
    if signal is None:
        msg = (
            f"{step} needs a {quantity!r} channel; ask 'ventilator.channels' "
            f"for it (channels: [..., {quantity}]). Split channels: "
            f"{list(signals)}."
        )
        raise MissingModalityDataError(msg)
    return signal


def _sample_frequency(signal: Signal) -> float:
    """The sampling rate of ``signal``, in Hz.

    Raises:
        ValueError: If the channel has no sampling rate.
    """

    if signal.sample_frequency is None:
        msg = (
            f"Ventilator channel {signal.name!r} has no sampling rate; give "
            "the recording one (e.g. `fs=` when splitting the channels)."
        )
        raise ValueError(msg)
    return float(signal.sample_frequency)


def _duration_seconds(signal: Signal) -> float:
    """Length of the recording, in seconds."""

    return len(signal.values) / _sample_frequency(signal)


def _point_breaths(
    indices: Sequence[int] | np.ndarray,
    signal: Signal,
    *,
    source: str,
    metadata: dict[str, Any] | None = None,
) -> list[BreathEvent]:
    """Zero-width ventilator ``BreathEvent``s at the given samples of ``signal``.

    Start, extremum and end are all at the sample, as for the EMG breaths of
    ``emg.detect_breaths``, until a step measures the boundaries.
    """

    fs = _sample_frequency(signal)
    return [
        BreathEvent(
            modality=VENTILATOR,
            start_time=int(index) / fs,
            end_time=int(index) / fs,
            extremum_time=int(index) / fs,
            start_index=int(index),
            extremum_index=int(index),
            end_index=int(index),
            sample_frequency=fs,
            signal_name=signal.name,
            source=source,
            metadata={"boundaries_measured": False, **(metadata or {})},
        )
        for index in np.asarray(indices, dtype=int)
    ]


def _extremum_indices(breaths: Sequence[BreathEvent], *, step: str) -> np.ndarray:
    """The ``extremum_index`` of each breath.

    Raises:
        ValueError: If a breath has none.
    """

    indices = [breath.extremum_index for breath in breaths]
    if any(index is None for index in indices):
        msg = f"{step} needs breaths with an extremum_index (sample of the peak)."
        raise ValueError(msg)
    return np.asarray(indices, dtype=int)
