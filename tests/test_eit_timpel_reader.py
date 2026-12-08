"""`read_timpel` reads a Timpel `.txt` file the same way as eitprocessing 1.8.7."""

from __future__ import annotations

import os

import numpy as np
import pytest
from reference.eitprocessing._file_data import _m3resp_key

from m3resp.core.exceptions import DeviceFileWarning
from m3resp.data import EventData, Signal
from m3resp.data.events import Event
from m3resp.eit.io.timpel import read_timpel
from m3resp.eit.processing import breaths_from_device_marks, global_impedance

TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
TIMPEL_FILE = os.path.join(TESTS_DIR, "data", "timpel_healthy_volunteer_1_60-120s.txt")
GOLDEN_READER = os.path.join(
    TESTS_DIR,
    "regression",
    "golden",
    "eit",
    "timpel_healthy_volunteer_1_60-120s",
    "reader.npz",
)

#: Breath minima and maxima of the written test files, as frame numbers.
MINIMA = (5, 25, 45, 65)
MAXIMA = (2, 15, 35, 55, 60)


#: The reference package gives the sum of all pixels as a waveform under this
#: key. m3resp gives it on request, with `global_impedance`.
RAW_SUM_KEY = "global_impedance_(raw)"


def _assert_is_the_sum_of_the_pixels(ours, values, time) -> None:
    summed = global_impedance(ours.pixel_impedance)
    np.testing.assert_array_equal(summed.time, time)
    np.testing.assert_array_equal(summed.values, values)


def _write_txt(tmp_path, *, n_frames: int = 80, name: str = "test.txt") -> str:
    """Write a small Timpel file with images, waveforms and device marks.

    One pixel is -1000 (no value) in every frame. The minima and maxima
    follow ``MINIMA`` and ``MAXIMA``; every 10th frame has a QRS mark.
    """

    rng = np.random.default_rng(7)
    rows = []
    for index in range(n_frames):
        pixels = rng.normal(100.0, 5.0, 1024).round(4)
        pixels[3] = -1000
        row = [
            *pixels,
            round(5 + np.sin(index / 5), 4),
            round(np.cos(index / 5), 4),
            round(0.4 + 0.1 * np.sin(index / 5), 4),
            1 if index in MINIMA else 0,
            1 if index in MAXIMA else 0,
            1 if index % 10 == 0 else 0,
        ]
        rows.append(",".join(f"{value:g}" for value in row))
    path = os.fspath(tmp_path / name)
    with open(path, "w", encoding="ascii") as handle:
        handle.write("\n".join(rows) + "\n")
    return path


def _upstream():
    return pytest.importorskip("eitprocessing.datahandling.loading.timpel")


def _reference_breaths(time, min_indices, max_indices, gi):
    """The reference `_make_breaths`, given only the maxima between the minima.

    The reference takes the values of all maxima, then leaves out the maxima
    before the first and after the last minimum. When it leaves out a maximum
    before the first minimum, its values and frames of the maxima go out of
    step, and it can remove the higher of two maxima. With those maxima left
    out first, it gives the breaths of `breaths_from_device_marks`.
    """

    min_indices = np.asarray(min_indices, dtype=int)
    max_indices = np.asarray(max_indices, dtype=int)
    if len(min_indices):
        max_indices = max_indices[
            (max_indices > min_indices[0]) & (max_indices < min_indices[-1])
        ]
    _, theirs = _upstream()._make_breaths(time, min_indices, max_indices, gi)
    return theirs


def _upstream_load(path, **kwargs):
    loading = pytest.importorskip("eitprocessing.datahandling.loading")
    if "max_n_frames" in kwargs:
        kwargs["max_frames"] = kwargs.pop("max_n_frames")
    return loading.load_eit_data(path, vendor="timpel", **kwargs)


def _device_breaths(ours):
    """The breaths that m3resp makes from the Timpel minima and maxima."""

    return breaths_from_device_marks(
        ours.events["minvalues_timpel"],
        ours.events["maxvalues_timpel"],
        global_impedance(ours.pixel_impedance),
    )


def _breath_rows(breaths) -> list[tuple[float, float, float]]:
    return [(b.start_time, b.extremum_time, b.end_time) for b in breaths]


def _upstream_breath_rows(breaths) -> list[tuple[float, float, float]]:
    return [(b.start_time, b.middle_time, b.end_time) for b in breaths]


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
        np.testing.assert_array_equal(signal.time, data.time)
        np.testing.assert_array_equal(signal.values, data.values)
    assert list(ours.events) == [_m3resp_key(label) for label in sequence.sparse_data]
    for label, data in sequence.sparse_data.items():
        times = [e.time for e in ours.events[_m3resp_key(label)].events]
        np.testing.assert_array_equal(times, data.time)
    # The reference reader makes breaths from the device marks; m3resp makes
    # them with `breaths_from_device_marks`. The start and end of each breath
    # are those of the reference reader; the maxima are those of the
    # reference function with the maxima outside the minima left out first.
    assert ours.intervals == {}
    assert list(sequence.interval_data) == ["breaths_(timpel)"]
    theirs = sequence.interval_data["breaths_(timpel)"]
    breaths = _device_breaths(ours)
    assert [(b.start_time, b.end_time) for b in breaths] == [
        (b.start_time, b.end_time) for b in theirs.values
    ]
    time = ours.pixel_impedance.time
    expected = _reference_breaths(
        time,
        np.searchsorted(time, [e.time for e in ours.events["minvalues_timpel"].events]),
        np.searchsorted(time, [e.time for e in ours.events["maxvalues_timpel"].events]),
        global_impedance(ours.pixel_impedance).values,
    )
    assert _breath_rows(breaths) == _upstream_breath_rows(expected)


class TestGoldenFile:
    """The Timpel test file against the saved eitprocessing 1.8.7 results."""

    @pytest.fixture(scope="class")
    def golden(self):
        with np.load(GOLDEN_READER) as stored:
            return dict(stored)

    @pytest.fixture(scope="class")
    def ours(self):
        return read_timpel(TIMPEL_FILE)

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

    def test_device_marks(self, ours, golden):
        labels = sorted(
            {key.split("/")[1] for key in golden if key.startswith("sparse/")}
        )
        assert sorted(ours.events) == [_m3resp_key(label) for label in labels]
        for label in labels:
            np.testing.assert_array_equal(
                [e.time for e in ours.events[_m3resp_key(label)].events],
                golden[f"sparse/{label}/time"],
            )

    def test_device_breaths(self, ours, golden):
        breaths = _device_breaths(ours)

        assert ours.intervals == {}
        np.testing.assert_array_equal(
            [(b.start_time, b.end_time) for b in breaths],
            golden["interval/breaths_(timpel)/start_end"],
        )
        np.testing.assert_array_equal(
            _breath_rows(breaths), golden["interval/breaths_(timpel)/breaths"]
        )
        assert len(breaths) == 9


class TestSameAsEitprocessing:
    """Small written files, read by both readers."""

    def test_whole_file(self, tmp_path):
        path = _write_txt(tmp_path)

        ours = read_timpel(path)

        _assert_same_as_upstream(ours, _upstream_load(path))
        assert np.isnan(ours.pixel_impedance.values[:, 0, 3]).all()
        assert len(_device_breaths(ours)) == 3

    @pytest.mark.parametrize(
        ("first_frame", "max_n_frames"), [(0, 30), (10, None), (20, 40), (50, 100)]
    )
    def test_first_frame_and_max_n_frames(self, tmp_path, first_frame, max_n_frames):
        path = _write_txt(tmp_path)
        options = {"first_frame": first_frame, "max_n_frames": max_n_frames}

        ours = read_timpel(path, **options)

        _assert_same_as_upstream(ours, _upstream_load(path, **options))
        n_frames = ours.pixel_impedance.n_samples
        expected_time = np.arange(first_frame, first_frame + n_frames) / 50
        np.testing.assert_array_equal(ours.pixel_impedance.time, expected_time)

    @pytest.mark.parametrize("sample_frequency", [20.0, 0, None])
    def test_sample_frequency(self, tmp_path, sample_frequency):
        path = _write_txt(tmp_path)

        ours = read_timpel(path, sample_frequency=sample_frequency)

        expected = sample_frequency or 50.0
        assert ours.sample_frequency == expected
        _assert_same_as_upstream(
            ours, _upstream_load(path, sample_frequency=sample_frequency)
        )

    def test_too_many_frames_warns(self, tmp_path):
        path = _write_txt(tmp_path)

        with pytest.warns(DeviceFileWarning, match="70 frames have been loaded"):
            ours = read_timpel(path, first_frame=10, max_n_frames=100)

        assert ours.pixel_impedance.n_samples == 70


def _marks(indices, time, category: str) -> EventData:
    return EventData(
        name=f"{category}s",
        modality="eit",
        events=[
            Event(name=category, modality="eit", time=float(time[index]))
            for index in indices
        ],
        category=category,
    )


def _make_breaths(time, min_indices, max_indices, gi):
    """m3resp's breaths, with the arguments of the reference `_make_breaths`."""

    signal = Signal(values=gi, time=time, sample_frequency=50.0, name="gi")
    return breaths_from_device_marks(
        _marks(min_indices, time, "minvalue"),
        _marks(max_indices, time, "maxvalue"),
        signal,
    )


class TestBreathsFromDeviceMarks:
    """`breaths_from_device_marks` against eitprocessing's `_make_breaths`."""

    @pytest.mark.parametrize("seed", range(40))
    def test_random_minima_and_maxima(self, seed):
        rng = np.random.default_rng(seed)
        n_frames = 200
        time = np.arange(n_frames) / 50
        gi = rng.normal(0.0, 1.0, n_frames)
        flags = rng.choice(3, size=n_frames, p=[0.9, 0.05, 0.05])
        min_indices = np.nonzero(flags == 1)[0]
        max_indices = np.nonzero(flags == 2)[0]

        ours = _make_breaths(time, min_indices, max_indices, gi)
        try:
            theirs = _reference_breaths(time, min_indices, max_indices, gi)
        except ValueError:
            # eitprocessing fails when fewer than 2 minima are left; m3resp
            # gives no breaths there (see the Provenance block of
            # device_breaths.py).
            assert ours == []
        else:
            assert _breath_rows(ours) == _upstream_breath_rows(theirs)

    def test_maximum_between_minima_only_after_cleaning(self):
        upstream = _upstream()
        time = np.arange(10) / 50
        gi = np.array([0, 0, 5, 1, 0, 0, 0, 0, 0, 0], dtype=float)

        ours = _make_breaths(time, np.array([1, 3, 6]), np.array([2, 4]), gi)
        _, theirs = upstream._make_breaths(
            time, np.array([1, 3, 6]), np.array([2, 4]), gi
        )

        assert _breath_rows(ours) == _upstream_breath_rows(theirs)

    def test_the_higher_of_two_maxima_is_kept_after_a_maximum_before_the_first_minimum(
        self,
    ):
        upstream = _upstream()
        time = np.arange(10) / 50
        # Frame 1 (a maximum before the first minimum) is low, frame 4 is the
        # higher and frame 6 the lower of the two maxima between the minima.
        gi = np.array([0, 0, 0, 0, 5, 0, 1, 0, 0, 0], dtype=float)
        minima, maxima = np.array([2, 8]), np.array([1, 4, 6])

        ours = _make_breaths(time, minima, maxima, gi)
        _, theirs = upstream._make_breaths(time, minima, maxima, gi)

        assert _breath_rows(ours) == [(time[2], time[4], time[8])]
        # The reference compares the values of frames 1 and 4 for the maxima
        # at frames 4 and 6, and keeps frame 6.
        assert _upstream_breath_rows(theirs) == [(time[2], time[6], time[8])]

    def test_draeger_marks_on_a_signal_with_other_times(self):
        time = 36000.0 + np.arange(10) / 20
        gi = np.array([0, 2, 5, 2, 0, 1, 4, 1, 0, 0], dtype=float)
        signal = Signal(values=gi, time=time, sample_frequency=20.0, name="gi")
        # Marks a little off the frame times, and one mark after the signal.
        minima = _marks([0, 4, 8], time + 0.001, "minvalue")
        maxima = _marks([2, 6], time - 0.001, "maxvalue")
        maxima.events.append(Event(name="maxvalue", modality="eit", time=36001.0))

        breaths = breaths_from_device_marks(minima, maxima, signal)

        assert _breath_rows(breaths) == [
            (time[0], time[2], time[4]),
            (time[4], time[6], time[8]),
        ]
        assert all(breath.modality == "eit" for breath in breaths)

    def test_a_frame_that_is_both_minimum_and_maximum_raises(self):
        time = np.arange(10) / 50
        gi = np.array([0, 3, 0, 3, 0, 3, 0, 0, 0, 0], dtype=float)

        with pytest.raises(ValueError, match="both a minimum and a maximum"):
            _make_breaths(time, np.array([0, 2, 4, 6]), np.array([1, 2, 3, 5]), gi)

    def test_pixel_values_raise(self):
        signal = Signal(
            values=np.zeros((5, 2, 2)), time=np.arange(5) / 20, name="pixels"
        )
        marks = _marks([0, 2, 4], np.arange(5) / 20, "minvalue")

        with pytest.raises(ValueError, match="one value per sample"):
            breaths_from_device_marks(marks, marks, signal)

    def test_fewer_than_two_minima_left_gives_no_breaths(self):
        upstream = _upstream()
        time = np.arange(10) / 50
        gi = np.zeros(10)
        minima, maxima = np.array([2, 5]), np.array([8])

        assert _make_breaths(time, minima, maxima, gi) == []
        with pytest.raises(ValueError, match="not enough values to unpack"):
            upstream._make_breaths(time, minima, maxima, gi)

    def test_too_few_marks_give_no_breaths(self):
        time = np.arange(10) / 50

        assert _make_breaths(time, np.array([2]), np.array([4]), np.zeros(10)) == []
        assert _make_breaths(time, np.array([2, 6]), np.array([]), np.zeros(10)) == []


class TestFewFrames:
    """Bug fix: eitprocessing 1.8.7 raises IndexError with 0 or 1 frames left."""

    def test_no_frame_left_raises_value_error(self, tmp_path):
        path = _write_txt(tmp_path, n_frames=10)

        with pytest.raises(ValueError, match="larger than the total number"):
            read_timpel(path, first_frame=10)
        with pytest.raises(IndexError):
            _upstream_load(path, first_frame=10)

    @pytest.mark.parametrize(
        ("first_frame", "max_n_frames"), [(9, None), (0, 1), (4, 1)]
    )
    def test_one_frame_is_read(self, tmp_path, first_frame, max_n_frames):
        path = _write_txt(tmp_path, n_frames=10)
        whole = read_timpel(path)

        ours = read_timpel(path, first_frame=first_frame, max_n_frames=max_n_frames)

        assert ours.pixel_impedance.n_samples == 1
        np.testing.assert_array_equal(
            ours.pixel_impedance.values, whole.pixel_impedance.values[[first_frame]]
        )
        assert ours.pixel_impedance.time[0] == whole.pixel_impedance.time[first_frame]
        assert ours.intervals == {}
        assert _device_breaths(ours) == []
        with pytest.raises(IndexError):
            _upstream_load(path, first_frame=first_frame, max_n_frames=max_n_frames)


class TestChecks:
    def test_wrong_number_of_columns_raises(self, tmp_path):
        path = os.fspath(tmp_path / "narrow.txt")
        with open(path, "w", encoding="ascii") as handle:
            handle.write("1,2,3\n4,5,6\n")

        with pytest.raises(OSError, match="width of 1030 columns"):
            read_timpel(path)

    def test_binary_file_raises(self, tmp_path):
        path = os.fspath(tmp_path / "binary.txt")
        with open(path, "wb") as handle:
            handle.write(b"\xff\xfe\x00\x81" * 100)

        with pytest.raises(OSError, match="could not be read as Timpel data"):
            read_timpel(path)


def test_signals_are_tagged():
    ours = read_timpel(TIMPEL_FILE)

    assert ours.pixel_impedance.channel == "pixel_impedance"
    assert RAW_SUM_KEY not in ours.signals
    assert ours.signals["airway_pressure_timpel"].category == "airway_pressure"
    assert ours.signals["flow_timpel"].category == "airflow"
    assert ours.signals["volume_timpel"].modality == "ventilator"
    assert {s.source for s in ours.signals.values()} == {"timpel"}
