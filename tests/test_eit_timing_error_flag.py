"""The quality flag for frames of an EIT file with a timing error."""

from __future__ import annotations

import struct
from pathlib import Path

import pytest

from m3resp import M3Session
from m3resp.core.exceptions import TimingErrorWarning
from m3resp.data import Event, EventData
from m3resp.eit.io.draeger import TIMING_ERRORS_KEY
from m3resp.eit.processing import timing_error_flag

DATA_DIR = Path(__file__).parent / "data"
DRAEGER_FILE = DATA_DIR / "draeger_synthetic_draeger_20Hz.bin"
# Bytes per frame of the Draeger test file, and the place of the timing error
# number in a frame: time (8), unused (4), pixels (4096), breath flag (4),
# event marker (4), event text (30).
DRAEGER_FRAME_SIZE = 4358
TIMING_ERROR_OFFSET = 8 + 4 + 4096 + 4 + 4 + 30


def _timing_errors(*times: float) -> EventData:
    return EventData(
        name=TIMING_ERRORS_KEY,
        modality="eit",
        events=[
            Event(name="timing_error", modality="eit", time=time) for time in times
        ],
        category="timing_error",
    )


def _draeger_file_with_timing_errors(target: Path, frames: list[int]) -> Path:
    data = bytearray(DRAEGER_FILE.read_bytes())
    for frame in frames:
        start = frame * DRAEGER_FRAME_SIZE + TIMING_ERROR_OFFSET
        data[start : start + 4] = struct.pack("<i", 1)
    target.write_bytes(bytes(data))
    return target


class TestTimingErrorFlag:
    def test_no_timing_errors_passes(self):
        flag = timing_error_flag({TIMING_ERRORS_KEY: _timing_errors()})

        assert flag is not None
        assert flag.name == "no_timing_errors"
        assert flag.passed
        assert flag.severity == "warning"
        assert flag.modality == "eit"
        assert flag.value == 0.0
        assert flag.threshold == 0.0
        assert flag.message == "No frame has a timing error."
        assert flag.metadata == {"times": []}

    def test_timing_errors_fail_with_count_and_times(self):
        flag = timing_error_flag({TIMING_ERRORS_KEY: _timing_errors(12.5, 30.25)})

        assert flag is not None
        assert not flag.passed
        assert flag.value == 2.0
        assert flag.message == "2 frames have a timing error, the first at 12.5 s."
        assert flag.metadata == {"times": [12.5, 30.25]}

    def test_one_timing_error_is_singular(self):
        flag = timing_error_flag({TIMING_ERRORS_KEY: _timing_errors(3.0)})

        assert flag is not None
        assert flag.message == "1 frame has a timing error, the first at 3 s."

    def test_no_flag_without_timing_error_data(self):
        minima = EventData(
            name="minvalues_(timpel)", modality="eit", events=[], category="minvalue"
        )

        assert timing_error_flag({"minvalues_(timpel)": minima}) is None
        assert timing_error_flag({}) is None


class TestSession:
    def _preprocess(self, path: Path, vendor: str) -> M3Session:
        session = M3Session()
        session.load_eit(path, vendor=vendor)
        session.preprocess_eit(filter_mode="lowpass", compute_pixel_tiv=False)
        return session

    def test_a_draeger_file_without_timing_errors_passes(self):
        session = self._preprocess(DRAEGER_FILE, "draeger")

        flags = [f for f in session.quality if f.name == "no_timing_errors"]
        assert len(flags) == 1
        assert flags[0].passed

    def test_a_draeger_file_with_timing_errors_fails(self, tmp_path):
        path = _draeger_file_with_timing_errors(tmp_path / "errors.bin", [100, 700])

        with pytest.warns(TimingErrorWarning, match="2 frames in errors.bin have"):
            session = self._preprocess(path, "draeger")

        flags = [f for f in session.quality if f.name == "no_timing_errors"]
        assert len(flags) == 1
        assert not flags[0].passed
        time = session.eit.pixel_impedance.time
        assert flags[0].metadata["times"] == [float(time[100]), float(time[700])]

    def test_each_preprocessing_run_keeps_one_flag(self, tmp_path):
        path = _draeger_file_with_timing_errors(tmp_path / "errors.bin", [100])
        with pytest.warns(TimingErrorWarning, match="timing error"):
            session = self._preprocess(path, "draeger")

        session.preprocess_eit(
            variant="b", filter_mode="lowpass", compute_pixel_tiv=False
        )
        session.preprocess_eit(
            filter_mode="lowpass", compute_pixel_tiv=False, overwrite=True
        )

        flags = [f for f in session.quality if f.name == "no_timing_errors"]
        assert len(flags) == 1
        assert not flags[0].passed

    def test_cutting_the_recording_keeps_the_timing_errors_inside(self, tmp_path):
        path = _draeger_file_with_timing_errors(tmp_path / "errors.bin", [100, 700])
        session = M3Session()
        with pytest.warns(TimingErrorWarning, match="timing error"):
            session.load_eit(path, vendor="draeger")

        session.slice_eit(start_time=20.0, end_time=50.0)

        times = [e.time for e in session.eit.events[TIMING_ERRORS_KEY].events]
        assert times == [pytest.approx(35.0)]

    def test_a_sentec_file_gets_no_timing_error_flag(self):
        session = self._preprocess(
            DATA_DIR / "sentec_healthy_volunteer_1b.zri", "sentec"
        )

        assert "no_timing_errors" not in session.quality.names
