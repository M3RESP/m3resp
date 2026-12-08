"""Native EIT slicing, device events and frozen time-boundary results."""

from __future__ import annotations

import itertools
import json
import os
from pathlib import Path

import numpy as np
import pytest

from m3resp.data import BreathEvent, Event, EventData, IntervalData, Signal
from m3resp.eit.io import EITFileData, read_eit_file
from m3resp.eit.processing.slicing import slice_file_data
from m3resp.processing.slicing import slice_by_time, time_slice_indices

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GOLDEN = os.path.join(ROOT, "tests", "regression", "golden", "eit")
with open(os.path.join(GOLDEN, "manifest.json"), encoding="utf-8") as handle:
    MANIFEST = json.load(handle)


@pytest.fixture(scope="module", params=sorted(MANIFEST["inputs"]))
def recording(request):
    entry = MANIFEST["inputs"][request.param]
    data = read_eit_file(os.path.join(ROOT, entry["file"]), entry["vendor"])
    return request.param, data


def test_native_time_slices_match_all_golden_windows_and_flags(recording):
    dataset, data = recording
    pixels = data.pixel_impedance
    with np.load(os.path.join(GOLDEN, dataset, "slicing.npz")) as golden:
        for key in golden.files:
            _, window, flags = key.split("/")
            start, end = map(float, window.split("-"))
            first_time = pixels.time[
                np.searchsorted(pixels.time, pixels.time[0] + start)
            ]
            last_time = pixels.time[np.searchsorted(pixels.time, pixels.time[0] + end)]
            # Both bounds are frame times, so eitprocessing's start flag
            # changes nothing, and its end flag keeps the frame at the end.
            selected = slice_by_time(
                pixels,
                start_time=first_time,
                end_time=last_time,
                end_inclusive=flags[1] == "1",
                allow_empty=True,
            )
            expected = golden[key]
            indices = [
                int(np.searchsorted(pixels.time, selected.time[0]))
                if len(selected)
                else -1,
                int(np.searchsorted(pixels.time, selected.time[-1]))
                if len(selected)
                else -1,
                len(selected),
            ]
            np.testing.assert_array_equal(indices, expected, err_msg=key)
            if len(selected):
                np.testing.assert_array_equal(
                    selected.values, pixels.values[expected[0] : expected[1] + 1]
                )
            assert not np.shares_memory(selected.time, pixels.time)
            assert not np.shares_memory(selected.values, pixels.values)


def test_between_sample_bounds_without_flags_match_eitprocessing():
    pytest.importorskip("eitprocessing")
    from eitprocessing.datahandling.continuousdata import ContinuousData

    time = np.array([10.0, 11.0, 12.0, 14.0, 15.0, 16.0])
    upstream = ContinuousData(
        label="wave",
        name="wave",
        unit="AU",
        category="impedance",
        time=time,
        values=np.arange(6.0),
        sample_frequency=1.0,
    )
    expected = upstream.select_by_time(11.3, 14.2)
    first, last = time_slice_indices(time, start_time=11.3, end_time=14.2)
    np.testing.assert_array_equal(time[first:last], expected.time)


@pytest.mark.parametrize(
    ("start", "end", "end_inclusive", "kept"),
    [
        (11.3, 14.2, False, [12.0, 14.0]),
        (11.3, 14.2, True, [12.0, 14.0]),
        (11.0, 14.0, False, [11.0, 12.0]),
        (11.0, 14.0, True, [11.0, 12.0, 14.0]),
        (12.5, 13.5, False, []),
    ],
)
def test_a_window_keeps_the_samples_from_start_up_to_end(
    start, end, end_inclusive, kept
):
    time = np.array([10.0, 11.0, 12.0, 14.0, 15.0, 16.0])
    first, last = time_slice_indices(
        time, start_time=start, end_time=end, end_inclusive=end_inclusive
    )
    np.testing.assert_array_equal(time[first:last], kept)


def test_neighbouring_windows_share_no_sample_and_miss_none():
    time = np.arange(0.0, 10.0, 0.05)
    bounds = [0.0, 1.234, 4.0, 4.01, 9.99]
    pieces = [
        time_slice_indices(time, start_time=a, end_time=b)
        for a, b in zip(bounds, [*bounds[1:], None], strict=True)
    ]
    assert pieces[0][0] == 0
    assert pieces[-1][1] == len(time)
    for (_, end), (start, _) in itertools.pairwise(pieces):
        assert end == start


def test_a_bound_within_rounding_of_a_sample_counts_as_that_sample():
    time = np.arange(100) / 3.0
    first, last = time_slice_indices(
        time, start_time=10.0 + 1e-12, end_time=20.0 - 1e-12, end_inclusive=True
    )
    assert time[first] == pytest.approx(10.0)
    assert time[last - 1] == pytest.approx(20.0)


@pytest.mark.parametrize(
    "time",
    [
        [0.0, 2.0, 1.0],
        np.array([0, 2, 1], dtype=np.uint64),
        [0.0, np.nan],
        [0.0, np.inf],
        [[0.0, 1.0]],
    ],
)
def test_invalid_time_axis_is_refused(time):
    with pytest.raises(ValueError, match="sorted, finite, one-dimensional"):
        time_slice_indices(np.asarray(time))


def _device_data():
    time = np.arange(7.0)
    return EITFileData(
        vendor="timpel",
        paths=(Path("recording.txt"),),
        sample_frequency=1.0,
        pixel_impedance=Signal(
            time=time, values=np.ones((7, 2, 2)), source="timpel", sample_frequency=1.0
        ),
        signals={
            "pressure": Signal(
                time=time, values=time, unit="cmH2O", sample_frequency=1.0
            )
        },
        events={
            "marks": EventData(
                name="marks",
                modality="eit",
                events=[
                    Event("mark", "eit", t, label=str(t))
                    for t in [0.0, 1.0, 3.9, 4.0, 6.0]
                ],
                values=[0, 1, 2, 3, 4],
            )
        },
        intervals={
            "breaths": IntervalData(
                name="breaths",
                modality="eit",
                intervals=[
                    BreathEvent("eit", a, b, extremum_time=(a + b) / 2)
                    for a, b in [(0.0, 2.0), (1.0, 4.0), (2.0, 5.0)]
                ],
            )
        },
    )


def test_recording_slice_has_distinct_mark_and_breath_end_rules():
    original = _device_data()

    selected = slice_file_data(original, 1, 5)

    np.testing.assert_array_equal(selected.pixel_impedance.time, [1.0, 2.0, 3.0, 4.0])
    # A mark is kept from the first kept frame (1 s) up to the first frame
    # after the cut (5 s), so the mark on the last kept frame (4 s) stays.
    assert [mark.time for mark in selected.events["marks"].events] == [1.0, 3.9, 4.0]
    assert selected.events["marks"].values == [1, 2, 3]
    assert [mark.label for mark in selected.events["marks"].events] == [
        "1.0",
        "3.9",
        "4.0",
    ]
    assert (
        selected.events["marks"].events[0].id == original.events["marks"].events[1].id
    )
    breaths = selected.intervals["breaths"].intervals
    assert breaths == [original.intervals["breaths"].intervals[1]]
    assert breaths[0].id == original.intervals["breaths"].intervals[1].id
    assert len(original.pixel_impedance) == 7
    assert selected.signals["pressure"].unit == "cmH2O"


def test_one_frame_keeps_its_mark_and_no_complete_breaths():
    selected = slice_file_data(_device_data(), 1, 2)
    assert [mark.time for mark in selected.events["marks"].events] == [1.0]
    assert selected.events["marks"].values == [1]
    assert selected.intervals["breaths"].intervals == []


def test_the_marks_of_neighbouring_slices_add_up_to_all_marks():
    original = _device_data()
    pieces = [slice_file_data(original, a, b) for a, b in [(0, 2), (2, 4), (4, 7)]]
    times = [mark.time for piece in pieces for mark in piece.events["marks"].events]
    assert times == [mark.time for mark in original.events["marks"].events]


def test_partial_intervals_follow_the_choice_stored_with_the_data():
    original = _device_data()
    original.intervals["breaths"].metadata["partial"] = "cut"
    selected = slice_file_data(original, 1, 5)
    assert [
        (b.start_time, b.end_time) for b in selected.intervals["breaths"].intervals
    ] == [(1.0, 2.0), (1.0, 4.0), (2.0, 4.0)]


@pytest.mark.parametrize(
    ("partial", "expected"),
    [
        ("drop", [(1.0, 4.0)]),
        ("keep", [(0.0, 2.0), (1.0, 4.0), (2.0, 5.0)]),
        ("cut", [(1.0, 2.0), (1.0, 4.0), (2.0, 4.0)]),
    ],
)
def test_partial_argument_overrides_the_stored_choice(partial, expected):
    original = _device_data()
    original.intervals["breaths"].metadata["partial"] = "cut"
    selected = slice_file_data(original, 1, 5, partial=partial)
    assert [
        (b.start_time, b.end_time) for b in selected.intervals["breaths"].intervals
    ] == expected


def test_a_slice_at_zero_seconds_keeps_only_its_own_breaths():
    selected = slice_file_data(_device_data(), 0, 1)
    assert selected.intervals["breaths"].intervals == []


def test_waveforms_with_a_different_sample_count_are_refused():
    original = _device_data()
    original.signals["pressure"] = Signal(time=[0.0], values=[1.0])
    with pytest.raises(ValueError, match="samples; the pixel impedance"):
        slice_file_data(original, 1, 5)


@pytest.mark.parametrize("start,end", [(0, 1), (20, 201), (100, 400)])
def test_recording_slice_equals_upstream_index_slice(recording, start, end):
    pytest.importorskip("eitprocessing")
    from reference.eitprocessing import file_data_to_sequence
    from reference.eitprocessing._slicing import (
        sequence_from_sliced_data,
    )

    from m3resp import M3Session
    from m3resp.modalities.eit import keep_frames

    _, data = recording
    session = M3Session()
    session.load_eit(data.paths[0], vendor=data.vendor)
    original = session.eit.to_file_data()
    sequence = file_data_to_sequence(original)
    expected = sequence.select_by_index(start, end)

    keep_frames(session.eit, start, end)
    rebuilt = sequence_from_sliced_data(
        sequence, original, session.eit.to_file_data(), start, end
    )

    assert rebuilt == expected
    assert rebuilt.name == expected.name
    assert rebuilt.description == expected.description
    np.testing.assert_array_equal(
        session.eit.pixel_impedance.values, expected.eit_data["raw"].pixel_impedance
    )
    for key, waveform in expected.continuous_data.items():
        assert rebuilt.continuous_data[key].description == waveform.description
        assert rebuilt.continuous_data[key].locked == waveform.locked


def test_session_device_marks_and_breaths_match_reader_golden(recording):
    from reference.eitprocessing._file_data import _upstream_key

    from m3resp import M3Session

    dataset, data = recording
    session = M3Session()
    session.load_eit(data.paths[0], vendor=data.vendor)
    with np.load(os.path.join(GOLDEN, dataset, "reader.npz")) as golden:
        for key, marks in session.eit.events.items():
            if key == "timing_errors_draeger":
                # The golden reader results have no timing error events.
                assert marks.events == []
                continue
            np.testing.assert_array_equal(
                [e.time for e in marks.events],
                golden[f"sparse/{_upstream_key(key)}/time"],
            )
            if marks.values is not None:
                np.testing.assert_array_equal(
                    marks.values, golden[f"sparse/{_upstream_key(key)}/marker"]
                )
                np.testing.assert_array_equal(
                    [e.label for e in marks.events],
                    golden[f"sparse/{_upstream_key(key)}/text"],
                )
        for key, data in session.eit.intervals.items():
            breaths = data.intervals
            np.testing.assert_array_equal(
                [(b.start_time, b.end_time) for b in breaths],
                golden[f"interval/{_upstream_key(key)}/start_end"],
            )
            np.testing.assert_array_equal(
                [(b.start_time, b.extremum_time, b.end_time) for b in breaths],
                golden[f"interval/{_upstream_key(key)}/breaths"],
            )


def test_workflow_raw_signals_record_the_vendor_source(recording):
    from m3resp import M3Session
    from m3resp.workflows.steps.eit.loading import _loaded_recording_outputs

    _, data = recording
    session = M3Session()
    session.load_eit(data.paths[0], vendor=data.vendor)
    outputs = _loaded_recording_outputs(session)
    assert outputs["raw_eit"].source == data.vendor
    assert set(outputs) == {"raw_eit"}


def test_sentec_loading_sums_native_pixels(monkeypatch):
    pytest.importorskip("eitprocessing")
    from eitprocessing.datahandling.eitdata import EITData

    from m3resp import M3Session

    entry = MANIFEST["inputs"]["sentec_healthy_volunteer_1b"]

    def upstream_sum_was_called(*args, **kwargs):
        pytest.fail("Loading Sentec called the upstream pixel sum")

    monkeypatch.setattr(EITData, "get_summed_impedance", upstream_sum_was_called)
    session = M3Session()
    session.load_eit(os.path.join(ROOT, entry["file"]), vendor="sentec")
    np.testing.assert_array_equal(
        session.eit.raw_global_impedance.values,
        np.nansum(session.eit.pixel_impedance.values, axis=(1, 2)),
    )


def test_custom_sequence_keeps_interval_values_extra_pixels_and_waveforms():
    pytest.importorskip("eitprocessing")
    from dataclasses import replace

    from eitprocessing.datahandling.intervaldata import (
        IntervalData as UpstreamIntervals,
    )
    from reference.eitprocessing import (
        EITProcessingAdapter,
        file_data_to_sequence,
        sequence_to_file_data,
    )

    sequence = file_data_to_sequence(_device_data())
    sequence.eit_data.add(replace(sequence.eit_data["raw"], label="extra"))
    waveform = sequence.continuous_data["pressure"]
    sequence.continuous_data.add(
        replace(waveform, label="extra_wave", parameters={"setting": 1})
    )
    sequence.interval_data.add(
        UpstreamIntervals(
            label="settings",
            name="settings",
            unit="cmH2O",
            category="pressure",
            intervals=[(0.0, 2.0), (2.0, 6.0)],
            values=[5.0, 10.0],
            default_partial_inclusion=True,
        )
    )
    expected = sequence.select_by_index(1, 5)
    native = sequence_to_file_data(sequence)
    np.testing.assert_array_equal(native.intervals["settings"].values, [5.0, 10.0])

    selected = EITProcessingAdapter().slice_sequence(sequence, 1, 5)

    assert selected == expected
    assert selected.continuous_data["extra_wave"].parameters == {}
    np.testing.assert_array_equal(
        selected.interval_data["settings"].values, [5.0, 10.0]
    )


def test_repeated_recording_slices_match_upstream(recording):
    pytest.importorskip("eitprocessing")
    from reference.eitprocessing import file_data_to_sequence
    from reference.eitprocessing._slicing import (
        sequence_from_sliced_data,
    )

    from m3resp import M3Session
    from m3resp.modalities.eit import keep_frames

    _, data = recording
    session = M3Session()
    session.load_eit(data.paths[0], vendor=data.vendor)
    original = session.eit.to_file_data()
    sequence = file_data_to_sequence(original)
    expected = sequence.select_by_index(10, 400).select_by_index(5, 100)

    keep_frames(session.eit, 10, 400)
    once = session.eit.to_file_data()
    keep_frames(session.eit, 5, 100)
    rebuilt = sequence_from_sliced_data(
        sequence_from_sliced_data(sequence, original, once, 10, 400),
        once,
        session.eit.to_file_data(),
        5,
        100,
    )
    assert rebuilt == expected
