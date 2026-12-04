"""Breaths of any modality in the forms of ``m3resp.data.breaths``."""

from __future__ import annotations

import numpy as np
import pytest

from m3resp.data import BreathEvent, IntervalData
from m3resp.data.breaths import (
    as_breath_events,
    breaths_to_interval_data,
    check_breath_modality,
    check_breaths,
    sample_intervals_to_breath_events,
)


def _breaths(modality: str = "eit") -> list[BreathEvent]:
    return [
        BreathEvent(start_time=0.0, end_time=2.0, extremum_time=1.0, modality=modality),
        BreathEvent(start_time=2.0, end_time=4.5, extremum_time=3.0, modality=modality),
    ]


class TestBreathsToIntervalData:
    @pytest.mark.parametrize("modality", ["eit", "emg", "ventilator"])
    def test_the_modality_and_the_method_are_kept(self, modality):
        held = breaths_to_interval_data(
            _breaths(modality), modality=modality, method="a detector"
        )

        assert held.name == f"{modality}_breaths"
        assert held.modality == modality
        assert held.method == "a detector"
        assert held.category == "breath"
        assert held.intervals == _breaths(modality)

    def test_a_name_can_be_given(self):
        held = breaths_to_interval_data(
            _breaths(), modality="eit", method=None, name="global_breaths"
        )

        assert held.name == "global_breaths"


class TestAsBreathEvents:
    def test_an_interval_data_a_list_and_a_tuple_give_the_same_breaths(self):
        breaths = _breaths("emg")
        held = breaths_to_interval_data(breaths, modality="emg", method=None)

        for form in (held, breaths, tuple(breaths)):
            assert as_breath_events(form, function="test") == breaths
            assert as_breath_events(form, modality="emg", function="test") == breaths

    def test_with_a_modality_a_breath_without_one_gets_it(self):
        items = [{"start_time": 0.0, "end_time": 2.0}]

        (breath,) = as_breath_events(items, modality="ventilator", function="test")

        assert breath.modality == "ventilator"
        assert (breath.start_time, breath.end_time) == (0.0, 2.0)

    @pytest.mark.parametrize("value", [None, 3.0, {"start_time": 0.0}, np.zeros(3)])
    def test_other_forms_are_refused(self, value):
        with pytest.raises(TypeError, match="eit.tiv needs a list of BreathEvent"):
            as_breath_events(value, function="eit.tiv")
        with pytest.raises(TypeError, match="needs a list of BreathEvent"):
            as_breath_events(value, modality="eit", function="eit.tiv")

    def test_without_a_modality_an_item_that_is_not_a_breath_is_refused(self):
        with pytest.raises(TypeError, match="eit.eeli needs BreathEvent objects"):
            as_breath_events([_breaths()[0], (0.0, 1.0)], function="eit.eeli")


class TestChecks:
    def test_check_breaths_returns_a_list(self):
        assert check_breaths(tuple(_breaths()), function="test") == _breaths()

    def test_breaths_of_the_modality_pass(self):
        check_breath_modality(_breaths("emg"), modality="emg", function="test")

    def test_breaths_of_another_modality_raise_with_the_reason(self):
        with pytest.raises(
            ValueError,
            match=r"^test needs EIT breaths only; got breaths of emg\. A reason\.$",
        ):
            check_breath_modality(
                _breaths("emg"), modality="eit", function="test", reason="A reason."
            )

    def test_the_names_of_the_modalities_are_normalized(self):
        check_breath_modality(_breaths("EIT"), modality="eit", function="test")


class TestSampleIntervals:
    def test_times_from_the_sample_frequency(self):
        breaths = sample_intervals_to_breath_events(
            start_indices=[10, 30],
            extremum_indices=[20, 40],
            end_indices=[25, 45],
            sample_frequency=10.0,
            modality="emg",
            source="test",
        )

        assert [(b.start_time, b.extremum_time, b.end_time) for b in breaths] == [
            (1.0, 2.0, 2.5),
            (3.0, 4.0, 4.5),
        ]
        assert breaths[0].start_index == 10

    def test_times_from_a_time_axis(self):
        time = 100.0 + np.arange(50) / 10.0

        (breath,) = sample_intervals_to_breath_events(
            start_indices=[10], end_indices=[25], time=time, modality="ventilator"
        )

        assert (breath.start_time, breath.end_time) == (101.0, 102.5)
        assert breath.extremum_time is None

    def test_no_time_and_no_sample_frequency_raise(self):
        with pytest.raises(ValueError, match="sample_frequency or time"):
            sample_intervals_to_breath_events(
                start_indices=[1], end_indices=[2], modality="emg"
            )


def test_an_interval_data_of_breaths_reads_back():
    held = breaths_to_interval_data(_breaths(), modality="eit", method=None)

    assert isinstance(held, IntervalData)
    assert as_breath_events(held, modality="eit", function="test") == _breaths()
