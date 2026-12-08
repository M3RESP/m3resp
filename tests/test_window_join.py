"""Join the results of the windows of one sequence (`m3resp.synchronization.window_join`)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from m3resp import M3Session
from m3resp.data import Signal
from m3resp.data.event_data import IntervalData
from m3resp.data.events import BreathEvent, Event
from m3resp.data.parameters import ParameterResult
from m3resp.data.quality import QualityFlag
from m3resp.synchronization.window_join import (
    join_window_sessions,
    join_window_values,
    window_numbers,
)


def _breaths(starts: list[float]) -> list[BreathEvent]:
    return [
        BreathEvent("eit", start, start + 3.0, extremum_time=start + 1.5)
        for start in starts
    ]


def _signal(start: float, n_samples: int, fs: float = 10.0) -> Signal:
    time = start + np.arange(n_samples) / fs
    return Signal(
        values=time.copy(), time=time, sample_frequency=fs, name="gi", modality="eit"
    )


def _window_session(number: int, starts: list[float]) -> M3Session:
    session = M3Session()
    breaths = _breaths(starts)
    session.events["eit_breaths"] = breaths
    session.interval_data.add(
        IntervalData(
            "tiv", "eit", breaths, values=np.arange(len(breaths), dtype=float) + number
        )
    )
    session.parameter_results.add(
        ParameterResult("amplitude", np.full(len(breaths), float(number)), "emg")
    )
    session.parameter_results.add(
        ParameterResult("respiratory_rate", 0.25 * number, "eit")
    )
    session.signals.add(_signal(starts[0], 50))
    session.quality.add(QualityFlag("breaths_detected", passed=True, severity="info"))
    session.clock.start_times["eit"] = 0.0
    session.parameters["sequence_window"] = {
        "sequence": "PEEP 12",
        "window": number,
        "windows": 2,
        "start_time": starts[0],
        "end_time": starts[-1] + 5.0,
    }
    return session


class TestJoinWindowValues:
    def test_events_are_put_one_after_the_other_with_their_window(self):
        first, second = _breaths([0.0, 4.0]), _breaths([20.0])

        joined = join_window_values([first, second], [1, 2])

        assert [item.start_time for item in joined] == [0.0, 4.0, 20.0]
        assert [item.metadata["window"] for item in joined] == [1, 1, 2]
        assert "window" not in first[0].metadata

    def test_interval_data_joins_intervals_and_values(self):
        first = IntervalData(
            "tiv", "eit", _breaths([0.0, 4.0]), values=np.array([1.0, 2.0])
        )
        second = IntervalData("tiv", "eit", _breaths([20.0]), values=np.array([3.0]))

        joined = join_window_values([first, second], [1, 2])

        np.testing.assert_array_equal(joined.values, [1.0, 2.0, 3.0])
        assert [item.metadata["window"] for item in joined.intervals] == [1, 1, 2]
        assert joined.metadata["windows"] == [1, 2]
        assert joined.metadata["window_lengths"] == [2, 1]

    def test_interval_data_with_other_names_stay_one_per_window(self):
        first = IntervalData("tiv", "eit", _breaths([0.0]), values=[1.0])
        second = IntervalData("eeli", "eit", _breaths([20.0]), values=[3.0])

        joined = join_window_values([first, second], [1, 2])

        assert [item.name for item in joined] == ["tiv", "eeli"]
        assert [item.metadata["window"] for item in joined] == [1, 2]

    def test_signals_are_joined_with_a_gap_in_the_time_axis(self):
        joined = join_window_values([_signal(0.0, 50), _signal(20.0, 30)], [1, 2])

        assert joined.values.shape == (80,)
        assert joined.time[49] == pytest.approx(4.9)
        assert joined.time[50] == pytest.approx(20.0)
        assert joined.metadata["window_lengths"] == [50, 30]
        assert joined.metadata["for_plots_only"] is True

    def test_signals_with_other_sample_frequencies_stay_one_per_window(self):
        joined = join_window_values(
            [_signal(0.0, 50), _signal(20.0, 30, fs=20.0)], [1, 2]
        )

        assert isinstance(joined, list)
        assert [item.metadata["window"] for item in joined] == [1, 2]

    def test_lists_of_signals_are_joined_signal_by_signal(self):
        joined = join_window_values(
            [[_signal(0.0, 5), _signal(0.0, 5)], [_signal(20.0, 5), _signal(20.0, 5)]],
            [1, 2],
        )

        assert [item.values.shape for item in joined] == [(10,), (10,)]

    def test_per_breath_parameters_are_joined_and_others_kept_per_window(self):
        amplitude = join_window_values(
            [
                ParameterResult("amplitude", np.array([1.0, 2.0]), "emg"),
                ParameterResult("amplitude", np.array([3.0]), "emg"),
            ],
            [1, 2],
        )
        rate = join_window_values(
            [
                ParameterResult("respiratory_rate", 0.2, "eit"),
                ParameterResult("respiratory_rate", 0.3, "eit"),
            ],
            [1, 2],
        )

        np.testing.assert_array_equal(amplitude.value, [1.0, 2.0, 3.0])
        assert [item.value for item in rate] == [0.2, 0.3]
        assert [item.metadata["window"] for item in rate] == [1, 2]

    def test_tables_get_a_window_column(self):
        joined = join_window_values(
            [pd.DataFrame({"tiv": [1.0, 2.0]}), pd.DataFrame({"tiv": [3.0]})], [1, 2]
        )

        assert joined["tiv"].tolist() == [1.0, 2.0, 3.0]
        assert joined["window"].tolist() == [1, 1, 2]

    def test_other_values_give_one_item_per_window(self):
        assert join_window_values([{"a": 1}, {"a": 2}], [1, 2]) == [{"a": 1}, {"a": 2}]

    def test_values_and_numbers_must_match(self):
        with pytest.raises(ValueError, match="2 values and 1 window numbers"):
            join_window_values([1, 2], [1])


class TestJoinWindowSessions:
    def test_the_results_of_all_windows_are_joined(self):
        sessions = [
            _window_session(1, [0.0, 4.0, 8.0]),
            _window_session(2, [30.0, 34.0]),
        ]

        joined = join_window_sessions(sessions)

        breaths = joined.events["eit_breaths"]
        assert [item.start_time for item in breaths] == [0.0, 4.0, 8.0, 30.0, 34.0]
        assert [item.metadata["window"] for item in breaths] == [1, 1, 1, 2, 2]
        (tiv,) = joined.interval_data.for_name("tiv")
        np.testing.assert_array_equal(tiv.values, [1.0, 2.0, 3.0, 2.0, 3.0])
        assert tiv.intervals[3] is breaths[3]
        (amplitude,) = joined.parameter_results.for_name("amplitude")
        assert amplitude.value.tolist() == [1.0, 1.0, 1.0, 2.0, 2.0]
        assert np.mean(amplitude.value) == pytest.approx(1.4)
        rates = joined.parameter_results.for_name("respiratory_rate")
        assert [(item.value, item.metadata["window"]) for item in rates] == [
            (0.25, 1),
            (0.5, 2),
        ]
        (signal,) = joined.signals
        assert signal.metadata["window_lengths"] == [50, 50]
        assert [flag.metadata["window"] for flag in joined.quality] == [1, 2]
        assert joined.clock.start_times == {"eit": 0.0}
        assert [item["window"] for item in joined.parameters["windows"]] == [1, 2]
        assert joined.provenance[-1].action == "join_windows"

    def test_the_window_sessions_stay_as_they_are(self):
        sessions = [_window_session(1, [0.0]), _window_session(2, [30.0])]

        join_window_sessions(sessions)

        assert "window" not in sessions[0].events["eit_breaths"][0].metadata
        assert len(sessions[1].signals) == 1

    def test_into_adds_to_the_results_of_a_session(self):
        session = M3Session()
        session.events["markers"] = [Event("marker", "eit", 1.0)]

        joined = join_window_sessions(
            [_window_session(1, [0.0]), _window_session(2, [30.0])], into=session
        )

        assert joined is session
        assert set(session.events) == {"markers", "eit_breaths"}

    def test_into_replaces_events_of_the_same_name(self):
        session = M3Session()
        session.events["eit_breaths"] = _breaths([100.0])

        join_window_sessions(
            [_window_session(1, [0.0]), _window_session(2, [30.0])], into=session
        )

        assert [item.start_time for item in session.events["eit_breaths"]] == [
            0.0,
            30.0,
        ]

    def test_a_window_without_values_gets_nan_values(self):
        first, second = _window_session(1, [0.0, 4.0]), _window_session(2, [30.0])
        (tiv,) = first.interval_data.for_name("tiv")
        tiv.values = None

        joined = join_window_sessions([first, second])

        (joined_tiv,) = joined.interval_data.for_name("tiv")
        assert len(joined_tiv.intervals) == 3
        np.testing.assert_array_equal(joined_tiv.values, [np.nan, np.nan, 2.0])

    def test_a_window_without_values_gets_none_in_a_list(self):
        first, second = _window_session(1, [0.0, 4.0]), _window_session(2, [30.0])
        (tiv,) = first.interval_data.for_name("tiv")
        tiv.values = None
        (other,) = second.interval_data.for_name("tiv")
        other.values = ["high"]

        joined = join_window_sessions([first, second])

        (joined_tiv,) = joined.interval_data.for_name("tiv")
        assert joined_tiv.values == [None, None, "high"]

    def test_the_history_of_each_window_is_added(self):
        sessions = [_window_session(1, [0.0]), _window_session(2, [30.0])]
        for session in sessions:
            session.processing_history.record("eit.detect_breaths")
            session._record("detect_eit_breaths", "eit", parameters={"n": 1})

        joined = join_window_sessions(sessions)

        assert [
            (step.name, step.parameters["window"]) for step in joined.processing_history
        ] == [("eit.detect_breaths", 1), ("eit.detect_breaths", 2)]
        assert [(item.action, item.parameters) for item in joined.provenance[:-1]] == [
            ("detect_eit_breaths", {"n": 1, "window": 1}),
            ("detect_eit_breaths", {"n": 1, "window": 2}),
        ]
        assert sessions[0].provenance[0].parameters == {"n": 1}

    def test_window_numbers_come_from_the_cut(self):
        sessions = [M3Session(), _window_session(2, [30.0])]

        assert window_numbers(sessions) == [1, 2]

    def test_no_session_is_refused(self):
        with pytest.raises(ValueError, match="one or more window sessions"):
            join_window_sessions([])
