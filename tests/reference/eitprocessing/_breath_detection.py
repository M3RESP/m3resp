"""The edge valley removal of the reference ``BreathDetection``, in a loop.

``use_edge_valley_loop`` makes the reference ``BreathDetection`` remove the
valleys at each edge until the first and the last valley are real valleys,
the same as ``m3resp.eit.processing.breath_detection.remove_edge_cases``.
This also holds for the breath detection inside the reference ``TIV`` and
``PixelBreath``.

Provenance
----------
Portions of this module are derived from eitprocessing.
Source: https://github.com/EIT-ALIVE/eitprocessing
Revision: m3resp-integration (6d6da6a825a08201ad01c0a7b68f4de07d4501f3).
Original: features/breath_detection.py::BreathDetection._remove_edge_cases.
Copyright (c) Netherlands eScience Center and Erasmus MC.
License: Apache License, Version 2.0. See top-level NOTICE.md.
Modified for m3resp: both loops stop when no valley is left.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest


def _remove_edge_cases_in_a_loop(
    self: Any,
    data: np.ndarray,
    peak_indices: np.ndarray,
    valley_indices: np.ndarray,
    moving_average: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Remove valleys at each edge until the data next to the valley goes
    above the moving average, then the peaks outside the valleys.

    Raises:
        IndexError: If no valley is left.
    """
    while len(valley_indices) and (
        max(data[: valley_indices[0]]) < moving_average[valley_indices[0]]
    ):
        valley_indices = np.delete(valley_indices, 0)
    while len(valley_indices) and (
        max(data[valley_indices[-1] :]) < moving_average[valley_indices[-1]]
    ):
        valley_indices = np.delete(valley_indices, -1)

    peak_indices = peak_indices[peak_indices > valley_indices[0]]
    peak_indices = peak_indices[peak_indices < valley_indices[-1]]
    return peak_indices, valley_indices


def use_edge_valley_loop(monkeypatch: pytest.MonkeyPatch) -> None:
    """Give the reference ``BreathDetection`` the edge valley loop for one test.

    Nothing changes when the reference package is not installed.

    Args:
        monkeypatch (pytest.MonkeyPatch): The pytest fixture that puts the
            original method back after the test.
    """
    try:
        from eitprocessing.features.breath_detection import BreathDetection
    except ImportError:
        return
    monkeypatch.setattr(
        BreathDetection, "_remove_edge_cases", _remove_edge_cases_in_a_loop
    )
