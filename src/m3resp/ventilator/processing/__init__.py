"""M3resp-native ventilator processing module."""

from __future__ import annotations

from .breaths import (
    infer_ventilator_duration,
    infer_ventilator_fs,
    iter_ventilator_detections,
    normalize_ventilator_breath,
)
from .channels import (
    CHANNEL_CATEGORIES,
    DEFAULT_CHANNEL_POSITIONS,
    DEFAULT_CHANNEL_UNITS,
    DEFAULT_CHANNELS,
    ChannelSpec,
    channel_aliases,
    load_channel_aliases,
    normalize_channel_label,
    primary_channel,
    recording_payload,
    register_channel_alias,
    reset_channel_aliases,
    resolve_channel_name,
    resolve_channels,
    save_channel_aliases,
    split_channels,
)
from .core import _CoreMixin
from .defaults import DEFAULT_FILTER_ORDER, SUGGESTED_LOWPASS_HZ, _DefaultsMixin

__all__ = [
    "CHANNEL_CATEGORIES",
    "DEFAULT_CHANNELS",
    "DEFAULT_CHANNEL_POSITIONS",
    "DEFAULT_CHANNEL_UNITS",
    "DEFAULT_FILTER_ORDER",
    "SUGGESTED_LOWPASS_HZ",
    "ChannelSpec",
    "_CoreMixin",
    "_DefaultsMixin",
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
    "reset_channel_aliases",
    "resolve_channel_name",
    "resolve_channels",
    "save_channel_aliases",
    "split_channels",
]
