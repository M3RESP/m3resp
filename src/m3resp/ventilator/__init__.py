"""M3resp-native ventilator module.

Ventilator channels are processed with m3resp code
(`m3resp.processing.filters` and `m3resp.processing.peaks`); no upstream
library is wrapped.

`Ventilator.load` reads ventilator channels from three sources:

- the multi-channel file that also holds the sEMG, read with the m3resp EMG
  loader (`m3resp.emg.io.loaders.load`);
- the EIT `*.bin` file, where the device stores the ventilator channels next
  to the impedance frames, read with the m3resp EIT loader (see
  `m3resp.ventilator.io.eit_source`);
- a file in another format, read by a function registered with
  `register_ventilator_loader`. The docs guide "How to read a ventilator
  file in another format" shows such a function for a CSV file.

The file extension selects the source. A `loader=`/`eit_loader=` passed to
`Ventilator.load` replaces the built-in loader for that call; a registered
loader applies everywhere.

The layout mirrors `m3resp.emg`: `io` reads files, `processing` holds the
mixins `Ventilator` is assembled from.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from .io import (
    DEFAULT_EIT_CHANNELS,
    EIT_ORIGIN,
    SENTINEL_CUTOFF,
    available_ventilator_channels,
    register_ventilator_loader,
    reset_ventilator_loaders,
    resolve_ventilator_source,
    unregister_ventilator_loader,
    ventilator_loaders,
    ventilator_payload_from_eit,
)

# `processing` must be imported before `io`: `processing.core` imports
# `io.eit_source`, which imports `processing.channels`. Loading `io` first
# leaves `eit_source` half-initialized when `core` asks it for names.
from .processing import (
    CHANNEL_CATEGORIES,
    DEFAULT_CHANNEL_POSITIONS,
    DEFAULT_CHANNEL_UNITS,
    DEFAULT_CHANNELS,
    DEFAULT_FILTER_ORDER,
    SUGGESTED_LOWPASS_HZ,
    ChannelSpec,
    _CoreMixin,
    _DefaultsMixin,
    channel_aliases,
    infer_ventilator_duration,
    infer_ventilator_fs,
    iter_ventilator_detections,
    load_channel_aliases,
    normalize_channel_label,
    normalize_ventilator_breath,
    primary_channel,
    recording_payload,
    register_channel_alias,
    reset_channel_aliases,
    resolve_channel_name,
    resolve_channels,
    save_channel_aliases,
    split_channels,
)

__all__ = [
    "CHANNEL_CATEGORIES",
    "DEFAULT_CHANNELS",
    "DEFAULT_CHANNEL_POSITIONS",
    "DEFAULT_CHANNEL_UNITS",
    "DEFAULT_EIT_CHANNELS",
    "DEFAULT_FILTER_ORDER",
    "EIT_ORIGIN",
    "SENTINEL_CUTOFF",
    "SUGGESTED_LOWPASS_HZ",
    "ChannelSpec",
    "_CoreMixin",
    "_DefaultsMixin",
    "available_ventilator_channels",
    "channel_aliases",
    "infer_ventilator_duration",
    "infer_ventilator_fs",
    "iter_ventilator_detections",
    "load_channel_aliases",
    "normalize_channel_label",
    "normalize_ventilator_breath",
    "primary_channel",
    "recording_payload",
    "register_channel_alias",
    "register_ventilator_loader",
    "reset_channel_aliases",
    "reset_ventilator_loaders",
    "resolve_channel_name",
    "resolve_channels",
    "resolve_ventilator_source",
    "save_channel_aliases",
    "split_channels",
    "unregister_ventilator_loader",
    "ventilator_loaders",
    "ventilator_payload_from_eit",
]


class Ventilator(_CoreMixin, _DefaultsMixin):
    """Native ventilator pressure/flow/volume loading and processing."""

    def __init__(
        self,
        loader: Callable[..., Any] | None = None,
        *,
        eit_loader: Callable[..., Any] | None = None,
    ) -> None:
        """Create a ventilator adapter.

        Args:
            loader: Reads the multi-channel file shared with the sEMG.
                ``None`` uses the m3resp EMG file loader.
            eit_loader: Reads an EIT ``*.bin``. ``None`` uses the m3resp
                EIT loader.

        A ``loader=``/``eit_loader=`` passed to `load` itself still wins.
        """
        self._loader = loader
        self._eit_loader = eit_loader
