"""`read_draeger` reads a Draeger `.bin` file the same way as eitprocessing 1.8.7."""

from __future__ import annotations

import os
import struct
import warnings
from pathlib import Path

import numpy as np
import pytest
from reference.eitprocessing._file_data import _m3resp_key

from m3resp.core.exceptions import DeviceFileWarning, TimingErrorWarning
from m3resp.eit.io.draeger import TIMING_ERRORS_KEY, read_draeger
from m3resp.eit.processing import breaths_from_device_marks, global_impedance

TESTS_DIR = Path(__file__).resolve().parent
DRAEGER_FILE = TESTS_DIR / "data" / "draeger_synthetic_draeger_20Hz.bin"
GOLDEN_READER = (
    TESTS_DIR
    / "regression"
    / "golden"
    / "eit"
    / "draeger_synthetic_20Hz"
    / "reader.npz"
)

SECONDS_PER_DAY = 24 * 60 * 60
N_MEDIBUS = {"original": 52, "pressure_pod": 58}


#: The reference package gives the sum of all pixels as a waveform under this
#: key. m3resp gives it on request, with `global_impedance`.
RAW_SUM_KEY = "global_impedance_(raw)"


def _assert_is_the_sum_of_the_pixels(ours, values, time) -> None:
    summed = global_impedance(ours.pixel_impedance)
    np.testing.assert_array_equal(summed.time, time)
    np.testing.assert_array_equal(summed.values, values)


def _frame(
    time_s: float,
    *,
    n_medibus: int,
    pixel: float = 1.0,
    min_max_flag: int = 0,
    marker: int = 0,
    text: str = "",
    timing_error: int = 0,
    medibus: float = 2.0,
) -> bytes:
    """Pack one Draeger frame (little endian, no padding)."""

    pixels = np.full(1024, pixel, dtype="<f4")
    pixels[0] = pixel + time_s  # one pixel changes from frame to frame
    medibus_values = np.full(n_medibus, medibus, dtype="<f4")
    return b"".join(
        [
            struct.pack("<d", time_s / SECONDS_PER_DAY),
            struct.pack("<f", 0.0),
            pixels.tobytes(),
            struct.pack("<ii", min_max_flag, marker),
            text.encode("ascii").ljust(30, b" "),
            struct.pack("<i", timing_error),
            medibus_values.tobytes(),
        ]
    )


def _write(path, frames: list[bytes]) -> str:
    path = os.fspath(path)
    with open(path, "wb") as handle:
        handle.write(b"".join(frames))
    return path


def _regular_file(tmp_path, *, n_frames=40, fs=20.0, fmt="original", **kwargs):
    n_medibus = N_MEDIBUS[fmt]
    frames = [
        _frame(1000.0 + index / fs, n_medibus=n_medibus, **kwargs)
        for index in range(n_frames)
    ]
    return _write(tmp_path / f"{fmt}.bin", frames)


def _marked_file(tmp_path) -> str:
    """A file with breath flags, event markers, a NaN Medibus value and a midnight."""

    frames = []
    for index in range(30):
        time_s = SECONDS_PER_DAY - 0.5 + index * 0.05  # crosses midnight
        if time_s >= SECONDS_PER_DAY:
            time_s -= SECONDS_PER_DAY
        marker = 1 if index < 10 else (2 if index < 20 else 3)
        frames.append(
            _frame(
                time_s,
                n_medibus=52,
                min_max_flag=(-1, 0, 1)[index % 3],
                marker=marker,
                text=f"event {marker}",
                medibus=-1e31 if index == 5 else 2.0,
            )
        )
    return _write(tmp_path / "marked.bin", frames)


def _upstream_load(path, **kwargs):
    loading = pytest.importorskip("eitprocessing.datahandling.loading")
    if "max_n_frames" in kwargs:
        kwargs["max_frames"] = kwargs.pop("max_n_frames")
    return loading.load_eit_data(path, vendor="draeger", **kwargs)


def _frame_times(event_times, raw_time) -> np.ndarray:
    """Return the frame time of each reference event time.

    The reference reader gives the breath flags and the event markers the
    time of day. ``read_draeger`` gives them the time of their frame, which
    has one day added after midnight.
    """

    time_of_day = np.mod(raw_time, SECONDS_PER_DAY)
    indices = [
        int(np.flatnonzero(np.isclose(time_of_day, t, rtol=0, atol=1e-6))[0])
        for t in np.mod(event_times, SECONDS_PER_DAY)
    ]
    return np.asarray(raw_time)[indices]


def _assert_same_as_upstream(ours, sequence) -> None:
    raw = sequence.eit_data["raw"]
    assert ours.sample_frequency == raw.sample_frequency
    np.testing.assert_array_equal(ours.pixel_impedance.time, raw.time)
    np.testing.assert_array_equal(ours.pixel_impedance.values, raw.pixel_impedance)
    assert list(ours.signals) == [
        _m3resp_key(label) for label in sequence.continuous_data if label != RAW_SUM_KEY
    ]
    raw_sum = sequence.continuous_data[RAW_SUM_KEY]
    _assert_is_the_sum_of_the_pixels(ours, raw_sum.values, raw_sum.time)
    for label, data in sequence.continuous_data.items():
        if label == RAW_SUM_KEY:
            continue
        signal = ours.signals[_m3resp_key(label)]
        assert signal.unit == data.unit
        assert signal.values.dtype == np.asarray(data.values).dtype
        np.testing.assert_array_equal(signal.time, data.time)
        np.testing.assert_array_equal(signal.values, data.values)
    # The reference package has no timing error events.
    assert ours.events[TIMING_ERRORS_KEY].events == []
    assert [key for key in ours.events if key != TIMING_ERRORS_KEY] == [
        _m3resp_key(label) for label in sequence.sparse_data
    ]
    for label, data in sequence.sparse_data.items():
        marks = ours.events[_m3resp_key(label)]
        np.testing.assert_array_equal(
            [e.time for e in marks.events], _frame_times(data.time, raw.time)
        )
        if data.values is None:
            assert marks.values is None
        else:
            assert list(marks.values) == [e.marker for e in data.values]
            assert [e.label for e in marks.events] == [e.text for e in data.values]
    assert ours.intervals == {}
    assert len(sequence.interval_data) == 0


class TestGoldenFile:
    """The Draeger test file against the saved eitprocessing 1.8.7 results."""

    @pytest.fixture(scope="class")
    def golden(self):
        with np.load(GOLDEN_READER) as stored:
            return dict(stored)

    @pytest.fixture(scope="class")
    def ours(self):
        return read_draeger(DRAEGER_FILE)

    def test_pixels_time_and_sample_frequency(self, ours, golden):
        assert ours.vendor == str(golden["vendor"])
        assert ours.sample_frequency == float(golden["sample_frequency"])
        np.testing.assert_array_equal(ours.pixel_impedance.time, golden["time"])
        np.testing.assert_array_equal(
            ours.pixel_impedance.values, golden["pixel_impedance"]
        )

    def test_waveforms(self, ours, golden):
        labels = sorted(
            {key.split("/")[1] for key in golden if key.startswith("continuous/")}
        )
        assert sorted(ours.signals) == [
            _m3resp_key(label) for label in labels if label != RAW_SUM_KEY
        ]
        _assert_is_the_sum_of_the_pixels(
            ours,
            golden[f"continuous/{RAW_SUM_KEY}/values"],
            golden[f"continuous/{RAW_SUM_KEY}/time"],
        )
        for label in labels:
            if label == RAW_SUM_KEY:
                continue
            signal = ours.signals[_m3resp_key(label)]
            assert signal.unit == str(golden[f"continuous/{label}/unit"])
            np.testing.assert_array_equal(
                signal.time, golden[f"continuous/{label}/time"]
            )
            np.testing.assert_array_equal(
                signal.values, golden[f"continuous/{label}/values"]
            )

    def test_breath_flags_and_event_markers(self, ours, golden):
        labels = sorted(
            {key.split("/")[1] for key in golden if key.startswith("sparse/")}
        )
        assert sorted(ours.events) == sorted(
            [*(_m3resp_key(label) for label in labels), TIMING_ERRORS_KEY]
        )
        assert ours.events[TIMING_ERRORS_KEY].events == []
        for label in labels:
            marks = ours.events[_m3resp_key(label)]
            np.testing.assert_array_equal(
                [e.time for e in marks.events], golden[f"sparse/{label}/time"]
            )
            if f"sparse/{label}/marker" in golden:
                assert list(marks.values) == golden[f"sparse/{label}/marker"].tolist()
                # A NumPy text array drops the "\x00" bytes at the end of each
                # text, so the texts go through the same conversion as in the
                # golden file.
                texts = np.asarray([e.label for e in marks.events])
                assert texts.tolist() == golden[f"sparse/{label}/text"].tolist()

    def test_no_intervals(self, ours, golden):
        assert ours.intervals == {}
        assert not any(key.startswith("interval/") for key in golden)


class TestSameAsEitprocessing:
    """Small written files, read by both readers."""

    @pytest.mark.parametrize("fmt", ["original", "pressure_pod"])
    def test_both_file_formats(self, tmp_path, fmt):
        path = _regular_file(tmp_path, fmt=fmt)

        ours = read_draeger(path)

        _assert_same_as_upstream(ours, _upstream_load(path))
        n_waveforms = 6 if fmt == "original" else 10
        assert len(ours.signals) == n_waveforms

    def test_flags_markers_nan_and_midnight(self, tmp_path):
        path = _marked_file(tmp_path)

        ours = read_draeger(path)

        _assert_same_as_upstream(ours, _upstream_load(path))
        assert np.all(np.diff(ours.pixel_impedance.time) > 0)
        assert np.isnan(ours.signals["airway pressure"].values[5])
        assert [e.label for e in ours.events["events_draeger"].events] == [
            "event 1",
            "event 2",
            "event 3",
        ]

    def test_flags_and_markers_after_midnight_have_the_frame_time(self, tmp_path):
        path = _marked_file(tmp_path)

        ours = read_draeger(path)

        time = ours.pixel_impedance.time
        assert time[-1] > SECONDS_PER_DAY
        events = ours.events["events_draeger"].events
        minima = ours.events["minvalues_draeger"].events
        maxima = ours.events["maxvalues_draeger"].events
        np.testing.assert_array_equal([e.time for e in events], time[[0, 10, 20]])
        np.testing.assert_array_equal([e.time for e in minima], time[0::3])
        np.testing.assert_array_equal([e.time for e in maxima], time[2::3])

    @pytest.mark.parametrize(
        ("first_frame", "max_n_frames"), [(0, 5), (10, None), (11, 9), (25, None)]
    )
    def test_first_frame_and_max_n_frames(self, tmp_path, first_frame, max_n_frames):
        path = _marked_file(tmp_path)
        options = {"first_frame": first_frame, "max_n_frames": max_n_frames}

        ours = read_draeger(path, **options)

        _assert_same_as_upstream(ours, _upstream_load(path, **options))

    @pytest.mark.parametrize(("fs", "expected"), [(20.0, 20.0), (50.8626272, 50.8626)])
    def test_sample_frequency_comes_from_the_frame_times(self, tmp_path, fs, expected):
        path = _regular_file(tmp_path, fs=fs)

        ours = read_draeger(path)

        assert ours.sample_frequency == expected
        assert ours.pixel_impedance.sample_frequency == expected


class TestChecks:
    def test_unknown_file_size_raises(self, tmp_path):
        path = _write(tmp_path / "short.bin", [b"\x00" * 100])

        with pytest.raises(OSError, match="does not match the supported") as error:
            read_draeger(path)

        assert "Files exported using SW 1.2 and SW 1.3 are supported." in str(
            error.value
        )

    def test_first_frame_after_the_end_raises(self, tmp_path):
        path = _regular_file(tmp_path, n_frames=4)

        with pytest.raises(ValueError, match="larger than the total number"):
            read_draeger(path, first_frame=5)
        with pytest.raises(ValueError, match="No frames to load"):
            read_draeger(path, first_frame=4)

    def test_too_many_frames_warns(self, tmp_path):
        path = _regular_file(tmp_path, n_frames=4)

        with pytest.warns(DeviceFileWarning, match="4 frames will be loaded"):
            ours = read_draeger(path, max_n_frames=10)

        assert ours.pixel_impedance.n_samples == 4

    def test_timing_errors_are_kept_as_events_with_one_warning(self, tmp_path):
        errors = [0, 1, 0, 0, 1, 1]
        frames = [
            _frame(1000.0 + index / 20, n_medibus=52, timing_error=error)
            for index, error in enumerate(errors)
        ]
        path = _write(tmp_path / "timing.bin", frames)

        with pytest.warns(TimingErrorWarning) as record:
            ours = read_draeger(path)

        messages = [str(w.message) for w in record]
        assert messages == [
            (
                "3 frames in timing.bin have a timing error. Their times are in "
                "the events 'timing_errors_draeger'."
            )
        ]
        marks = ours.events[TIMING_ERRORS_KEY]
        assert marks.category == "timing_error"
        np.testing.assert_array_equal(
            [e.time for e in marks.events], ours.pixel_impedance.time[[1, 4, 5]]
        )

    def test_one_timing_error_is_singular(self, tmp_path):
        frames = [
            _frame(1000.0 + index / 20, n_medibus=52, timing_error=int(index == 2))
            for index in range(4)
        ]
        path = _write(tmp_path / "one.bin", frames)

        with pytest.warns(TimingErrorWarning, match="^1 frame in one.bin has a timing"):
            ours = read_draeger(path)

        assert len(ours.events[TIMING_ERRORS_KEY].events) == 1

    def test_a_file_without_timing_errors_has_an_empty_list(self, tmp_path):
        path = _regular_file(tmp_path, n_frames=4)

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            ours = read_draeger(path)

        assert ours.events[TIMING_ERRORS_KEY].events == []

    def test_unknown_breath_flag_warns_once(self, tmp_path):
        flags = [-1, 0, 2, 1, 0, 2, -3, 0, 1]
        frames = [
            _frame(1000.0 + index / 20, n_medibus=52, min_max_flag=flag)
            for index, flag in enumerate(flags)
        ]
        path = _write(tmp_path / "flags.bin", frames)

        with pytest.warns(DeviceFileWarning) as record:
            ours = read_draeger(path)

        messages = [str(w.message) for w in record]
        assert len(messages) == 1
        assert messages[0].startswith(
            "Unknown breath minimum/maximum flag values in flags.bin: "
            "-3 (1 frame), 2 (2 frames)."
        )
        time = ours.pixel_impedance.time
        minima = ours.events["minvalues_draeger"].events
        maxima = ours.events["maxvalues_draeger"].events
        np.testing.assert_array_equal([e.time for e in minima], time[[0]])
        np.testing.assert_array_equal([e.time for e in maxima], time[[3, 8]])

    def test_known_breath_flags_give_no_warning(self, tmp_path):
        path = _marked_file(tmp_path)

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            ours = read_draeger(path)

        assert len(ours.events["minvalues_draeger"].events) == 10
        assert len(ours.events["maxvalues_draeger"].events) == 10

    def test_time_that_goes_back_raises(self, tmp_path):
        frames = [_frame(t, n_medibus=52) for t in (10.0, 10.05, 10.02)]
        path = _write(tmp_path / "back.bin", frames)

        with pytest.raises(ValueError, match="not strictly monotonically"):
            read_draeger(path)

    def test_one_frame_gives_no_sample_frequency(self, tmp_path):
        path = _regular_file(tmp_path, n_frames=1)

        with pytest.raises(ValueError, match="needs at least 2 samples"):
            read_draeger(path)


def test_signals_are_tagged():
    ours = read_draeger(DRAEGER_FILE)

    assert ours.pixel_impedance.channel == "pixel_impedance"
    assert ours.pixel_impedance.modality == "eit"
    assert RAW_SUM_KEY not in ours.signals
    assert ours.signals["airway pressure"].modality == "ventilator"
    assert {s.source for s in ours.signals.values()} == {"draeger"}


def test_breaths_from_the_draeger_marks():
    ours = read_draeger(DRAEGER_FILE)
    minima = ours.events["minvalues_draeger"]
    maxima = ours.events["maxvalues_draeger"]

    breaths = breaths_from_device_marks(
        minima, maxima, global_impedance(ours.pixel_impedance)
    )

    # The test file marks every local minimum and maximum, one after the other.
    assert len(minima.events) == len(maxima.events) == 233
    assert len(breaths) == 232
    minimum_times = [e.time for e in minima.events]
    maximum_times = [e.time for e in maxima.events]
    assert [b.start_time for b in breaths] == minimum_times[:-1]
    assert [b.end_time for b in breaths] == minimum_times[1:]
    assert [b.extremum_time for b in breaths] == maximum_times[1:]
