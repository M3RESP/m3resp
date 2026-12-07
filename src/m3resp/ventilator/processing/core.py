"""Load/preprocess/detect orchestration and Layer 1 conversions."""

from __future__ import annotations

from typing import Any

import numpy as np

from m3resp.core.exceptions import UnsupportedWorkflowError
from m3resp.data import ParameterResult, QualityFlag, Signal
from m3resp.data.events import BreathEvent
from m3resp.data.signals import ProcessingState
from m3resp.ventilator.io.loaders import load

from .breaths import iter_ventilator_detections, normalize_ventilator_breath
from .channels import CHANNEL_CATEGORIES
from .defaults import _detect_breaths_default, _preprocess_default


def preprocess(recording: Any, **kwargs: Any) -> Any:
    """Split into channels and filter, or defer to a provided callable."""

    preprocess = kwargs.pop("preprocess", None)
    if preprocess is not None:
        return preprocess(recording, **kwargs)

    return _preprocess_default(recording, **kwargs)


def detect_breaths(processed: Any, **kwargs: Any) -> list[BreathEvent]:
    """Detect ventilator breaths and normalize them into `BreathEvent`s."""

    detector = kwargs.pop("detector", None)
    breath_width_seconds = kwargs.pop("breath_width_seconds", 0.5)
    if detector is not None:
        detections = detector(processed, **kwargs)
        sample_frequency = _sample_frequency(processed)
    else:
        detections = _detect_breaths_default(
            processed, breath_width_seconds=breath_width_seconds, **kwargs
        )
        sample_frequency = _sample_frequency(processed)

    return [
        normalize_ventilator_breath(
            detection,
            fs=sample_frequency,
            width_seconds=breath_width_seconds,
        )
        for detection in iter_ventilator_detections(detections)
    ]


def to_signals(processed_ventilator: Any) -> list[Signal]:
    """Convert a preprocessed ventilator bundle into `Signal` objects.

    One signal per resolved channel per processing state. Preprocessing
    does not filter unless asked, so by default that is one ``"raw"``
    signal per channel; when a cutoff was requested the filtered version
    is emitted alongside it as ``"processed"``. Each
    carries ``modality="ventilator"``, the channel's physical quantity in
    ``category``, its unique key in ``channel``, and the instrument it came
    from in ``source``.

    Those three axes are what let one session hold several pressures at
    once, including two airway pressures measured by different devices:
    they share a ``category`` and differ in ``channel``/``source``, so
    `SignalCollection.for_category("airway_pressure")` returns both instead
    of one overwriting the other.

    Units are passed through exactly as the vendor reported them and are
    never converted, so comparing two channels of one quantity has to
    account for their units (Draeger reports volume in mL, Timpel in L).
    """

    if not isinstance(processed_ventilator, dict) or "fs" not in processed_ventilator:
        msg = "to_signals expects the bundle from preprocess_ventilator()."
        raise UnsupportedWorkflowError(msg)

    sample_frequency = float(processed_ventilator["fs"])
    units = processed_ventilator.get("units") or {}
    raw = processed_ventilator.get("raw") or {}
    filtered = processed_ventilator.get("filtered") or {}
    cutoff = (processed_ventilator.get("filter") or {}).get("lowpass_hz")
    method = (
        f"m3resp.processing.filters.lowpass_filter(cutoff_frequency={cutoff})"
        if cutoff is not None
        else None
    )

    specs = processed_ventilator.get("specs") or {}
    # Every channel the recording actually yielded, not a fixed three, so
    # an esophageal or a second airway pressure reaches `session.signals`.
    keys = list(processed_ventilator.get("channels") or raw or filtered)

    signals: list[Signal] = []
    for key in keys:
        spec = specs.get(key)
        category = (
            spec.category
            if spec is not None
            else CHANNEL_CATEGORIES.get(key.split("__", 1)[0])
        )
        channel_sources: tuple[tuple[Any, ProcessingState], ...] = (
            (raw.get(key), "raw"),
            (filtered.get(key), "processed"),
        )
        for values, processing_state in channel_sources:
            if values is None:
                continue
            values = np.asarray(values, dtype=float)
            signals.append(
                Signal(
                    values=values,
                    time=np.arange(values.shape[0], dtype=float) / sample_frequency,
                    sample_frequency=sample_frequency,
                    unit=units.get(key),
                    name=f"ventilator_{key}",
                    modality="ventilator",
                    category=category,
                    channel=key,
                    source=(spec.origin if spec is not None else None) or "m3resp",
                    processing_state=processing_state,
                    method=method if processing_state == "processed" else None,
                )
            )
    return signals


def to_parameters(processed_ventilator: Any) -> list[ParameterResult]:
    """No parameters are computed during ventilator preprocessing.

    Ventilator-derived metrics (Pocc time products, breath timing) come from
    the dedicated detection/quality steps, not from preprocessing. Present
    so the adapter surface matches the EIT and EMG adapters.
    """

    return []


def to_quality_flags(processed_ventilator: Any) -> list[QualityFlag]:
    """No quality checks run during ventilator preprocessing (see
    `to_parameters`).
    """

    return []


def _sample_frequency(processed: Any) -> float | None:
    if isinstance(processed, dict) and processed.get("fs") is not None:
        return float(processed["fs"])
    return None


class _CoreMixin:
    """Core ventilator adapter methods, shared by the default and custom adapters."""

    # load = staticmethod(load)
    preprocess = staticmethod(preprocess)
    detect_breaths = staticmethod(detect_breaths)
    to_signals = staticmethod(to_signals)
    to_parameters = staticmethod(to_parameters)
    to_quality_flags = staticmethod(to_quality_flags)

    def load(self, path: str, **kwargs: Any) -> Any:
        """Load a ventilator recording with this adapter's readers.

        A ``loader=``/``eit_loader=`` passed here wins over the ones the
        adapter was built with. See `m3resp.ventilator.io.loaders.load` for how
        the reader is chosen.
        """
        injected_loader = getattr(self, "_loader", None)
        injected_eit_loader = getattr(self, "_eit_loader", None)
        if injected_loader is not None:
            kwargs.setdefault("loader", injected_loader)
        if injected_eit_loader is not None:
            kwargs.setdefault("eit_loader", injected_eit_loader)
        return load(path, **kwargs)
