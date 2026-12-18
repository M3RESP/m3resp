"""Restore sections of one signal to their original sample positions."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import replace
from typing import Any

import numpy as np

from m3resp.data import Signal


def _bounds(reference: Signal, piece: Signal, name: str) -> tuple[int, int]:
    """Find the exact sample range of a section on the reference clock."""
    if not isinstance(piece, Signal):
        raise TypeError(f"{name}: expected a Signal.")
    if not len(piece) or piece.metadata.get("for_plots_only"):
        raise ValueError(f"{name}: use a nonempty section from one window.")
    if piece._sample_origin != reference._sample_origin:
        raise ValueError(
            f"{name}: the signal comes from a different recording or channel."
        )
    for key in (
        "source",
        "modality",
        "channel",
        "category",
        "unit",
        "sample_frequency",
    ):
        if getattr(piece, key) != getattr(reference, key):
            raise ValueError(f"{name}: {key} differs from the reference.")
    for key in ("channels", "labels", "channel_names", "units"):
        if not np.array_equal(
            np.asarray(piece.metadata.get(key)), np.asarray(reference.metadata.get(key))
        ):
            raise ValueError(f"{name}: {key} differ from the reference.")
    if piece.values.shape[1:] != reference.values.shape[1:]:
        raise ValueError(f"{name}: sample shape differs from the reference.")
    start = piece.metadata.get("sample_offset", 0) - reference.metadata.get(
        "sample_offset", 0
    )
    stop = start + len(piece)
    if (
        start < 0
        or stop > len(reference)
        or not np.array_equal(piece.time, reference.time[start:stop])
    ):
        raise ValueError(
            f"{name}: timestamps differ at reference samples [{start}, {stop})."
        )
    return start, stop


def recombine_signal(
    reference: Signal,
    signals: Mapping[str, Signal] | Sequence[Signal],
    *,
    fill: Signal | None = None,
) -> Signal:
    """Place processed sections on the sample grid of one recording.

    Make sections with `slice_by_time` or `slice_by_index`. Filters must keep
    the original sample positions, times in seconds, channels and units.
    The input order is free. Each reference sample must occur once, unless
    a full-length signal from the same recording supplies uncovered samples
    via ``fill``. Section boundaries can retain filter edge effects.

    Returns a new signal. Its ``metadata["recombination"]`` gives the source
    sections, processing methods and half-open sample ranges relative to
    ``reference``. Incompatible, overlapping or missing data raise ValueError.
    """
    if not isinstance(reference, Signal):
        raise TypeError("The reference must be a Signal.")
    if (
        not len(reference)
        or reference.metadata.get("for_plots_only")
        or not np.isfinite(reference.time).all()
        or np.any(np.diff(reference.time) <= 0)
    ):
        raise ValueError(
            "Use a reference with finite, strictly increasing sample times."
        )
    if isinstance(signals, Signal):
        raise TypeError("Connect a collection of sections to signals.")
    entries = (
        list(signals.items())
        if isinstance(signals, Mapping)
        else [(str(i), item) for i, item in enumerate(signals, 1)]
    )
    if not entries:
        raise ValueError("Give at least one processed section.")
    if fill is not None and _bounds(reference, fill, "fill") != (0, len(reference)):
        raise ValueError("The fill signal must cover the whole reference.")
    pieces = sorted(
        [(*_bounds(reference, piece, name), name, piece) for name, piece in entries],
        key=lambda item: item[0],
    )
    gaps: list[tuple[int, int]] = []
    sections: list[dict[str, Any]] = []
    cursor = 0
    for start, stop, name, piece in pieces:
        if start < cursor:
            raise ValueError(
                f"{name} and {sections[-1]['name']} overlap at samples [{start}, {min(stop, cursor)})."
            )
        if start > cursor:
            gaps.append((cursor, start))
        sections.append(
            {
                "name": name,
                "start_index": start,
                "end_index": stop,
                "signal": piece.name,
                "method": piece.method,
                **{
                    key: deepcopy(piece.metadata[key])
                    for key in ("selection", "parameters", "operation", "recombination")
                    if key in piece.metadata
                },
            }
        )
        cursor = stop
    if cursor < len(reference):
        gaps.append((cursor, len(reference)))
    if gaps and fill is None:
        raise ValueError(
            f"Uncovered reference sample ranges {gaps}. Supply a full-length fill signal."
        )
    template = pieces[0][3]
    sources = [item[3] for item in pieces]
    if fill is not None and gaps:
        sources.append(fill)
    dtype = np.result_type(*(item.values.dtype for item in sources))
    for item in sources:
        if (
            np.issubdtype(item.values.dtype, np.integer)
            and np.issubdtype(dtype, np.floating)
            and not np.array_equal(
                item.values, item.values.astype(dtype).astype(item.values.dtype)
            )
        ):
            raise ValueError("Combining these sections would lose integer precision.")
    values = np.empty(reference.values.shape, dtype=dtype)
    if fill is not None:
        for start, stop in gaps:
            values[start:stop] = fill.values[start:stop]
    for start, stop, _, piece in pieces:
        values[start:stop] = piece.values
    metadata = deepcopy(reference.metadata)
    for key in ("operation", "parameters", "label"):
        metadata.pop(key, None)
    if (
        all(
            item.metadata.get("label") == template.metadata.get("label")
            for item in sources
        )
        and "label" in template.metadata
    ):
        metadata["label"] = template.metadata["label"]
    metadata["recombination"] = {
        "reference": reference.name,
        "sections": sections,
        "fill": fill.name if fill is not None else None,
        "filled_ranges": gaps,
        "fill_method": fill.method if fill is not None else None,
        "fill_parameters": deepcopy(fill.metadata.get("parameters"))
        if fill is not None
        else None,
    }
    uniform = all(
        (item.method, item.processing_state)
        == (template.method, template.processing_state)
        for item in sources
    )
    return replace(
        template,
        values=values,
        time=reference.time.copy(),
        metadata=metadata,
        method=template.method if uniform else "recombine_signal",
        processing_state=template.processing_state if uniform else "derived",
        name=template.name if uniform else f"{reference.name}_recombined",
    )
