"""M3resp-native ventilator I/O module."""

from __future__ import annotations

from .eit_source import (
    DEFAULT_EIT_CHANNELS,
    EIT_ORIGIN,
    SENTINEL_CUTOFF,
    available_ventilator_channels,
    ventilator_payload_from_eit,
)
from .loaders import (
    load,
    register_ventilator_loader,
    registered_ventilator_loader,
    reset_ventilator_loaders,
    resolve_ventilator_source,
    unregister_ventilator_loader,
    ventilator_loaders,
)

__all__ = [
    "DEFAULT_EIT_CHANNELS",
    "EIT_ORIGIN",
    "SENTINEL_CUTOFF",
    "available_ventilator_channels",
    "load",
    "register_ventilator_loader",
    "registered_ventilator_loader",
    "reset_ventilator_loaders",
    "resolve_ventilator_source",
    "unregister_ventilator_loader",
    "ventilator_loaders",
    "ventilator_payload_from_eit",
]
