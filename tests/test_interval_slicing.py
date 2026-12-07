"""Cutting intervals and breaths to a time window
(`m3resp.processing.slicing.interval_indices`, `slice_interval_list` and
`slice_intervals`)."""

from __future__ import annotations

import numpy as np
import pytest

from m3resp.data import BreathEvent, IntervalData
from m3resp.processing.slicing import (
    interval_indices,
    slice_interval_list,
    slice_intervals,
)


def _breaths() -> list[BreathEvent]:
    # Breaths of 2 s; the window 3 s to 7 s cuts the first and the last.
    return [
        BreathEvent("ventilator", start, start + 2.0, extremum_time=start + 1.0)
        for start in (2.0, 4.0, 6.0)
    ]


@pytest.mark.parametrize(
    ("partial", "expected"),
    [("drop", [1]), ("keep", [0, 1, 2]), ("cut", [0, 1, 2])],
)
def test_partial_chooses_the_intervals(partial, expected):
    assert interval_indices(_breaths(), 3.0, 7.0, partial=partial) == expected


def test_a_breath_may_end_exactly_at_the_end_of_the_window():
    assert interval_indices(_breaths(), 4.0, 6.0) == [1]


def test_breaths_that_only_touch_the_window_are_not_partly_inside():
    # The first breath ends at 4 s and the last starts at 6 s.
    assert interval_indices(_breaths(), 4.0, 6.0, partial="keep") == [1]


def test_zero_seconds_is_a_bound_like_any_other():
    breaths = [BreathEvent("emg", 0.0, 1.0), BreathEvent("emg", 1.0, 2.0)]
    assert interval_indices(breaths, 0.0, 1.0) == [0]
    assert interval_indices(breaths, None, None) == [0, 1]


def test_cut_moves_the_ends_to_the_window_and_keeps_the_rest():
    breaths = _breaths()
    kept = slice_interval_list(breaths, 3.0, 7.0, partial="cut")

    assert [(b.start_time, b.end_time) for b in kept] == [
        (3.0, 4.0),
        (4.0, 6.0),
        (6.0, 7.0),
    ]
    assert [b.extremum_time for b in kept] == [3.0, 5.0, 7.0]
    assert [b.id for b in kept] == [b.id for b in breaths]
    assert breaths[0].start_time == 2.0


def test_keep_returns_whole_copies():
    breaths = _breaths()
    kept = slice_interval_list(breaths, 3.0, 7.0, partial="keep")

    assert [(b.start_time, b.end_time) for b in kept] == [
        (2.0, 4.0),
        (4.0, 6.0),
        (6.0, 8.0),
    ]
    assert kept[0] is not breaths[0]


def test_values_follow_the_kept_intervals():
    data = IntervalData(
        name="peep",
        modality="ventilator",
        intervals=_breaths(),
        values=np.array([5.0, 10.0, 15.0]),
        metadata={"partial": "cut"},
    )

    assert slice_intervals(data, 3.0, 7.0).values.tolist() == [5.0, 10.0, 15.0]
    assert slice_intervals(data, 3.0, 7.0, partial="drop").values.tolist() == [10.0]


def test_an_unknown_choice_is_refused():
    with pytest.raises(ValueError, match="partial must be one of"):
        interval_indices(_breaths(), 3.0, 7.0, partial="trim")
