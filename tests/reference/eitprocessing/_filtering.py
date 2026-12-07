"""Butterworth filter of EIT images, with the eitprocessing fields of the result."""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence
from typing import Any

from m3resp.data.signals import Signal
from m3resp.processing.filters import ButterworthFilterType, butterworth_filter

from ._signals import EITPROCESSING_FIELDS, eitprocessing_fields


def butterworth_filter_pixels(
    images: Signal,
    *,
    mode: ButterworthFilterType,
    cutoff_frequency: float | Sequence[float],
    order: int,
    label: str,
) -> tuple[Signal, dict[str, Any]]:
    """Filter EIT images with ``m3resp.processing.filters.butterworth_filter``.

    The result is that of ``butterworth_filter``, named
    ``"<Mode>-filtered EIT data"``, with the label, name and description for an eitprocessing ``Sequence`` added
    to ``metadata["eitprocessing_fields"]`` of the filtered images.

    Args:
        images (Signal): EIT images (frames, rows, columns), time along the
            first axis, frames per second in ``sample_frequency``.
        mode (ButterworthFilterType): ``"lowpass"``, ``"highpass"``,
            ``"bandpass"`` or ``"bandstop"``.
        cutoff_frequency (float | Sequence[float]): One cutoff in Hz for
            ``"lowpass"`` and ``"highpass"``; (low, high) in Hz for the two
            band modes.
        order (int): Butterworth order, 1 or more. Above 10 gives a warning.
        label (str): Label of the filtered images in an eitprocessing
            ``Sequence``.

    Returns:
        tuple[Signal, dict[str, Any]]: The filtered images and the captures;
            ``captures["filtered_data"]`` holds the same filtered images.

    Raises:
        ValueError: If the order is below 1, if a pixel has gaps
            among otherwise present samples, or if the cutoffs are invalid.
    """

    captures: dict[str, Any] = {}
    filtered = butterworth_filter(
        images,
        filter_type=mode,
        cutoff_frequency=cutoff_frequency,
        order=order,
        name=f"{mode.title()}-filtered EIT data",
        captures=captures,
    )
    fields = {
        **eitprocessing_fields(images),
        "type": "EITData",
        "label": label,
        "name": filtered.name,
        "description": f"EIT data filtered with a {mode} Butterworth filter.",
    }
    filtered = dataclasses.replace(
        filtered, metadata={**filtered.metadata, EITPROCESSING_FIELDS: fields}
    )
    captures["filtered_data"] = filtered
    return filtered, captures
