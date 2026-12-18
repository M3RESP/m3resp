"""``cut_sequence(..., keep_results=True)``: process the whole recording, then cut.

The part gets the results of the whole session inside its window: signals,
values per breath, breaths and pixel masks, with their sample positions
counted from the start of the cut signals.
"""

from __future__ import annotations

import dataclasses
import warnings
from pathlib import Path

import numpy as np
import pytest
from test_sequences import _sequence, _session

from m3resp import M3Session, RecordingSequence
from m3resp.data import Signal
from m3resp.data.collections import IntervalDataCollection
from m3resp.data.event_data import IntervalData
from m3resp.data.events import BreathEvent
from m3resp.modalities.emg import first_sample_time

SENTEC_FILE = Path(__file__).parent / "data" / "sentec_healthy_volunteer_1b.zri"


def _with_results(session: M3Session) -> M3Session:
    """Add an EIT signal, breaths with TIV values and an EMG signal to a session.

    The EIT signal ``gi`` has the times of the pixel impedance (own clock).
    A breath starts every 3 s, lasts 3 s and counts its samples in ``gi``.
    """

    eit_time = session.eit.pixel_impedance.time
    session.signals.add(
        Signal(
            values=np.arange(len(eit_time), dtype=float),
            time=eit_time.copy(),
            sample_frequency=20.0,
            name="gi",
            modality="eit",
        )
    )
    breaths = [
        BreathEvent(
            "eit",
            float(eit_time[60 * k]),
            float(eit_time[60 * k] + 3.0),
            extremum_time=float(eit_time[60 * k + 30]),
            start_index=60 * k,
            end_index=60 * k + 60,
            extremum_index=60 * k + 30,
            signal_name="gi",
        )
        for k in range(len(eit_time) // 60 - 1)
    ]
    session.interval_data.add(
        IntervalData(
            "continuous_tivs",
            "eit",
            breaths,
            values=np.arange(len(breaths), dtype=float),
            unit="AU",
        )
    )
    session.add_events("eit_breaths", breaths)
    emg_time = np.arange(6000) / 100.0
    session.signals.add(
        Signal(
            values=emg_time.copy(),
            time=emg_time,
            sample_frequency=100.0,
            name="envelope",
            modality="emg",
        )
    )
    return session


def _signal(session: M3Session, name: str) -> Signal:
    return next(signal for signal in session.signals if signal.name == name)


class TestKeepResults:
    def test_signals_keep_the_samples_inside_the_window(self):
        session = _with_results(_session())

        part = session.cut_sequence(_sequence(10.0, 20.0), keep_results=True)

        for name in ("gi", "envelope"):
            whole = _signal(session, name)
            shared = whole.time + session.clock.signal_clock_shift(whole)
            inside = (shared >= 10.0) & (shared < 20.0)
            cut = _signal(part, name)
            np.testing.assert_array_equal(cut.time, whole.time[inside])
            np.testing.assert_array_equal(cut.values, whole.values[inside])

    def test_the_results_are_cut_on_the_start_times_of_the_sequence(self):
        session = _with_results(_session())
        sequence = _sequence(10.0, 20.0)
        sequence = dataclasses.replace(
            sequence, start_times={**sequence.start_times, "emg": -1.0}
        )

        part = session.cut_sequence(sequence, keep_results=True)

        envelope = _signal(part, "envelope")
        assert envelope.time[0] == first_sample_time(part.emg.data)
        assert len(envelope.time) == 1000

    def test_values_per_breath_keep_the_breaths_inside_the_window(self):
        session = _with_results(_session())
        whole = session.interval_data.for_name("continuous_tivs")[0]
        shift = session.clock.signal_clock_shift(whole)

        part = session.cut_sequence(_sequence(10.0, 20.0), keep_results=True)

        cut = part.interval_data.for_name("continuous_tivs")[0]
        expected = [
            (breath.start_time, value)
            for breath, value in zip(whole.intervals, whole.values, strict=True)
            if breath.start_time + shift >= 10.0 and breath.end_time + shift <= 20.0
        ]
        assert len(expected) == 2
        assert [
            (breath.start_time, value)
            for breath, value in zip(cut.intervals, cut.values, strict=True)
        ] == expected

    def test_the_stored_partial_choice_is_used(self):
        session = _with_results(_session())
        whole = session.interval_data.for_name("continuous_tivs")[0]
        session.interval_data = IntervalDataCollection()
        session.interval_data.add(
            dataclasses.replace(whole, metadata={**whole.metadata, "partial": "cut"})
        )

        part = session.cut_sequence(_sequence(10.5, 19.5), keep_results=True)

        cut = part.interval_data.for_name("continuous_tivs")[0]
        shift = session.clock.signal_clock_shift(whole)
        assert cut.intervals[0].start_time + shift == pytest.approx(10.5)
        assert cut.intervals[-1].end_time + shift == pytest.approx(19.5)

    def test_sample_positions_count_from_the_start_of_the_cut_signal(self):
        session = _with_results(_session())

        part = session.cut_sequence(_sequence(10.0, 20.0), keep_results=True)

        signal = _signal(part, "gi")
        assert part.events["eit_breaths"]
        for breath in part.events["eit_breaths"]:
            assert signal.time[breath.start_index] == breath.start_time
            assert signal.time[breath.extremum_index] == breath.extremum_time

    def test_the_breaths_are_the_objects_of_the_values_per_breath(self):
        session = _with_results(_session())

        part = session.cut_sequence(_sequence(10.0, 20.0), keep_results=True)

        stored = part.interval_data.for_name("continuous_tivs")[0].intervals
        assert len(part.events["eit_breaths"]) == len(stored)
        assert all(
            a is b for a, b in zip(part.events["eit_breaths"], stored, strict=True)
        )

    def test_results_of_other_modalities_are_left_out(self):
        session = _with_results(_session())
        sequence = dataclasses.replace(_sequence(10.0, 20.0), modalities=("emg",))

        part = session.cut_sequence(sequence, keep_results=True)

        assert [signal.name for signal in part.signals] == ["envelope"]
        assert list(part.interval_data) == []
        assert part.events == {}
        assert part.parameters["kept_results"] == {
            "signals": ["envelope"],
            "interval_data": [],
            "events": [],
            "pixel_masks": [],
        }

    def test_without_keep_results_the_part_has_no_results(self):
        session = _with_results(_session())

        part = session.cut_sequence(_sequence(10.0, 20.0))

        assert list(part.signals) == []
        assert list(part.interval_data) == []
        assert part.events == {}
        assert "kept_results" not in part.parameters

    def test_the_record_of_the_cut_names_the_kept_results(self):
        session = _with_results(_session())

        part = session.cut_sequence(_sequence(10.0, 20.0), keep_results=True)

        record = part.provenance[-1]
        assert record.action == "cut_sequence"
        assert record.parameters["kept_results"]["interval_data"] == ["continuous_tivs"]

    def test_cut_windows_gives_each_window_its_results(self):
        session = _with_results(_session())
        sequence = dataclasses.replace(
            _sequence(), windows=((10.0, 20.0), (30.0, 40.0))
        )

        windows = session.cut_windows(sequence, keep_results=True)

        assert [
            len(item.interval_data.for_name("continuous_tivs")[0].intervals)
            for item in windows
        ] == [2, 3]

    def test_a_position_in_an_unknown_signal_warns_and_stays(self):
        session = _session()
        time = session.eit.pixel_impedance.time
        breath = BreathEvent(
            "eit",
            float(time[300]),
            float(time[330]),
            extremum_index=315,
            signal_name="not stored",
        )
        session.add_events("eit_breaths", [breath])

        with pytest.warns(UserWarning, match="not stored"):
            part = session.cut_sequence(_sequence(10.0, 20.0), keep_results=True)

        assert part.events["eit_breaths"][0].extremum_index == 315


def test_the_whole_recording_cut_after_preprocessing() -> None:
    session = M3Session()
    session.load_eit(SENTEC_FILE, vendor="sentec")
    session.skip_synchronization()
    session.preprocess_eit()
    session.detect_eit_breaths()
    first = float(session.eit.pixel_impedance.time[0])
    sequence = RecordingSequence(
        name="20-40 s",
        windows=((first + 20.0, first + 40.0),),
        modalities=("eit",),
        clock="own",
        start_times=dict(session.clock.start_times),
        sync_methods=dict(session.clock.sync_methods),
    )

    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        part = session.cut_sequence(sequence, keep_results=True)

    whole = session.interval_data.for_name("continuous_tivs")[0]
    inside = [
        value
        for breath, value in zip(whole.intervals, whole.values, strict=True)
        if breath.start_time >= first + 20.0 and breath.end_time <= first + 40.0
    ]
    cut = part.interval_data.for_name("continuous_tivs")[0]
    np.testing.assert_array_equal(cut.values, inside)
    assert len(inside) == 8
    assert "preprocess_eit" in [item.action for item in part.provenance]
    table = session.sequence_table("continuous_tivs")
    assert list(table["sequence"].unique()) == ["20-40 s"]
    assert len(table) == 8


def test_the_export_writes_one_table_per_result_with_numbers(tmp_path: Path) -> None:
    session = _with_results(_session())
    maps = session.interval_data.for_name("continuous_tivs")[0]
    session.interval_data.add(
        dataclasses.replace(
            maps, name="pixel_tivs", values=np.zeros((len(maps.intervals), 2, 2))
        )
    )
    session.cut_sequence(_sequence(10.0, 20.0), keep_results=True)
    session.cut_sequence(_sequence(30.0, 40.0, name="PEEP 8"), keep_results=True)

    output = session.export_summary(tmp_path / "export")

    tables = sorted(path.name for path in (output / "sequences").glob("*.csv"))
    assert tables == ["continuous_tivs.csv"]
    rows = (output / "sequences" / "continuous_tivs.csv").read_text().splitlines()
    assert rows[0].startswith("sequence,window,")
    assert [row.split(",")[0] for row in rows[1:]] == ["PEEP 10"] * 2 + ["PEEP 8"] * 3
