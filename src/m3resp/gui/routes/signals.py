"""Calls for the signal plots: the list of signals and the points to draw."""

from __future__ import annotations

import math
from typing import Annotated

import numpy as np
from fastapi import APIRouter, Depends, Query, Request

from m3resp.gui.access import require_token
from m3resp.gui.errors import ServiceError
from m3resp.gui.models import PlotModality, SignalInfo, SignalTrace
from m3resp.gui.signal_store import SignalStore
from m3resp.visualization import downsample_min_max

MAX_WIDTH = 10_000
"""Largest plot width, in pixel columns, that a call can ask for."""

router = APIRouter(prefix="/signals", dependencies=[Depends(require_token)])


def get_signals(request: Request) -> SignalStore:
    """Return the signal store of the application."""

    store: SignalStore = request.app.state.signals
    return store


Signals = Annotated[SignalStore, Depends(get_signals)]


@router.get("", tags=["signals"])
def list_signals(signals: Signals) -> list[SignalInfo]:
    """List the signals of the open session that the interface can plot."""

    return signals.infos()


# The points have their own tag: a new or loaded session reloads the list of
# signals, and the plots of signals that are gone close before they ask again.
@router.get("/{modality}/{recording}/{signal}", tags=["signal_points"])
def read_signal(
    modality: PlotModality,
    recording: str,
    signal: str,
    signals: Signals,
    width: Annotated[
        int, Query(ge=1, le=MAX_WIDTH, description="Plot width in pixel columns.")
    ],
    start: Annotated[
        float | None,
        Query(allow_inf_nan=False, description="Start of the time range, in seconds."),
    ] = None,
    end: Annotated[
        float | None,
        Query(allow_inf_nan=False, description="End of the time range, in seconds."),
    ] = None,
) -> SignalTrace:
    """Return the points to draw for one signal and one time range.

    The answer has at most two points per pixel column: the smallest and the
    largest value (see :func:`m3resp.visualization.downsample_min_max`).
    """

    stored, info = signals.get(modality, recording, signal)
    range_start = info.start if start is None else start
    range_end = info.end if end is None else end
    if range_end <= range_start:
        raise ServiceError(
            "invalid_time_range",
            f"The time range ends at {range_end} s, which is not after its "
            f"start at {range_start} s.",
            hint="Choose an end time after the start time.",
        )

    points = downsample_min_max(
        stored.time, stored.values, width, start=range_start, end=range_end
    )
    return SignalTrace(
        info=info,
        start=range_start,
        end=range_end,
        time=points.time.tolist(),
        values=_with_gaps(points.values),
        downsampled=points.downsampled,
    )


def _with_gaps(values: np.ndarray) -> list[float | None]:
    """Return the values as a list, with None in place of NaN and infinity."""

    return [value if math.isfinite(value) else None for value in values.tolist()]
