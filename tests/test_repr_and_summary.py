"""One-line ``repr`` strings, ``names`` and ``summary()`` of the m3resp objects."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from m3resp import M3Session
from m3resp.data import (
    BreathEvent,
    Event,
    EventData,
    Interval,
    IntervalData,
    IntervalDataCollection,
    LinkedBreath,
    ParameterResult,
    ParameterResultCollection,
    PixelMap,
    PixelMask,
    PixelMaskCollection,
    QualityFlag,
    QualityReport,
    Signal,
    SignalCollection,
    TimeSeries,
)
from m3resp.data._display import MAX_REPR_LENGTH
from m3resp.modalities.ventilator import VentilatorRecording

DRAEGER_FILE = Path(__file__).parent / "data" / "draeger_synthetic_draeger_20Hz.bin"


def _signal(name: str = "Global impedance (raw)", n: int = 1200) -> Signal:
    return Signal(
        values=np.zeros(n),
        time=np.arange(n) / 20.0,
        sample_frequency=20.0,
        name=name,
        modality="eit",
    )


def _breaths(n: int = 13) -> list[BreathEvent]:
    return [
        BreathEvent(
            modality="eit",
            start_time=4.0 * i + 0.05,
            end_time=4.0 * i + 4.05,
            extremum_time=4.0 * i + 1.15,
        )
        for i in range(n)
    ]


def _assert_one_short_line(text: str) -> None:
    assert "\n" not in text
    assert len(text) <= MAX_REPR_LENGTH


OBJECTS = {
    "time series": (
        TimeSeries(values=np.zeros(3), time=np.arange(3) / 10, name="t"),
        "<TimeSeries('t', 3 samples, 0 to 0.2 s)>",
    ),
    "signal": (
        _signal(),
        "<Signal('Global impedance (raw)', eit, 1200 samples, 20 Hz, 0 to 59.95 s)>",
    ),
    "pixel signal": (
        Signal(
            values=np.zeros((5, 32, 32)),
            time=np.arange(5) / 20.0,
            sample_frequency=20.0,
            name="raw",
            modality="eit",
        ),
        "<Signal('raw', eit, 5x32x32, 20 Hz, 0 to 0.2 s)>",
    ),
    "event": (
        Event(name="event", modality="eit", time=12.5, label="PEEP 10"),
        "<Event('event', eit, 12.5 s, label 'PEEP 10')>",
    ),
    "interval": (
        Interval("ventilator", 0.0, 2.0, name="inspiration"),
        "<Interval('inspiration', ventilator, 0 to 2 s)>",
    ),
    "breath": (
        BreathEvent(
            modality="eit",
            start_time=4.050000000000001,
            end_time=8.0,
            extremum_time=5.1499999999999995,
        ),
        "<BreathEvent(eit, 4.05 to 8 s, extremum 5.15 s)>",
    ),
    "interval data": (
        IntervalData(
            name="continuous_tivs",
            modality="eit",
            intervals=_breaths(),
            values=np.ones(13),
        ),
        "<IntervalData('continuous_tivs', eit, 13 intervals, 13 values)>",
    ),
    "event data": (
        EventData(name="events_(draeger)", modality="eit", events=[]),
        "<EventData('events_(draeger)', eit, 0 events)>",
    ),
    "pixel map": (
        PixelMap(name="pixel_tivs", values=np.ones((32, 32))),
        "<PixelMap('pixel_tivs', 32x32)>",
    ),
    "pixel mask": (
        PixelMask(name="lung", values=np.where(np.eye(4) > 0, 1.0, np.nan)),
        "<PixelMask('lung', 4x4, 4 pixels)>",
    ),
    "weighted mask": (
        PixelMask(name="weights", values=np.full((2, 2), 0.5)),
        "<PixelMask('weights', 2x2, 4 pixels, weighted)>",
    ),
    "parameter": (
        ParameterResult(name="respiratory_rate", value=0.25, modality="eit", unit="Hz"),
        "<ParameterResult('respiratory_rate', 0.25 Hz, eit)>",
    ),
    "quality flag": (
        QualityFlag(name="breaths_found", passed=False, severity="warning"),
        "<QualityFlag('breaths_found', failed, warning)>",
    ),
    "linked breath": (
        LinkedBreath(breaths={"eit": _breaths(1)[0]}, confidence=0.8),
        "<LinkedBreath(eit, confidence 0.8)>",
    ),
}


@pytest.mark.parametrize("kind", list(OBJECTS))
def test_each_object_has_a_short_repr(kind):
    item, expected = OBJECTS[kind]

    assert repr(item) == expected
    _assert_one_short_line(repr(item))


def test_a_long_name_is_cut():
    text = repr(_signal(name="a very long name of a signal, longer than the limit"))

    _assert_one_short_line(text)
    assert "'a very long name of a signal,...'" in text


def test_a_long_repr_ends_in_dots():
    collection = SignalCollection()
    for index in range(20):
        collection.add(_signal(name=f"signal number {index}"))

    text = repr(collection)

    _assert_one_short_line(text)
    assert text.startswith("<SignalCollection(20 signals: signal number 0, ")
    assert text.endswith("...)>")


class TestCollections:
    def test_an_empty_collection(self):
        assert repr(IntervalDataCollection()) == "<IntervalDataCollection(empty)>"
        assert IntervalDataCollection().names == []
        assert QualityReport().summary() == "<QualityReport(empty)>"

    def test_names_and_summary(self):
        collection = IntervalDataCollection()
        for name in ("continuous_tivs", "continuous_eelis"):
            collection.add(
                IntervalData(name=name, modality="eit", intervals=_breaths(2))
            )

        assert collection.names == ["continuous_tivs", "continuous_eelis"]
        assert repr(collection) == (
            "<IntervalDataCollection(2 items: continuous_tivs, continuous_eelis)>"
        )
        assert collection.summary().splitlines() == [
            repr(collection),
            "  <IntervalData('continuous_tivs', eit, 2 intervals)>",
            "  <IntervalData('continuous_eelis', eit, 2 intervals)>",
        ]

    def test_names_of_repeated_items_are_given_once(self):
        results = ParameterResultCollection()
        for value in (1.0, 2.0):
            results.add(ParameterResult(name="tiv", value=value, modality="eit"))
        results.add(ParameterResult(name="eeli", value=3.0, modality="eit"))

        assert results.names == ["tiv", "eeli"]
        assert repr(results) == "<ParameterResultCollection(3 results: tiv, eeli)>"
        assert len(results.summary().splitlines()) == 4

    def test_the_quality_report_names_the_failed_flags(self):
        report = QualityReport()
        report.add(QualityFlag(name="rate_found", passed=True, severity="warning"))
        report.add(QualityFlag(name="breaths_found", passed=False, severity="error"))

        assert repr(report) == "<QualityReport(2 flags, 1 failed: breaths_found)>"
        assert report.names == ["rate_found", "breaths_found"]

    def test_one_item_is_singular(self):
        masks = PixelMaskCollection()
        masks.add(PixelMask(name="lung", values=np.ones((2, 2))))

        assert repr(masks) == "<PixelMaskCollection(1 mask: lung)>"


class TestSession:
    def test_an_empty_session(self):
        session = M3Session()

        assert repr(session) == "<M3Session(nothing loaded)>"
        assert session.summary() == "<M3Session(nothing loaded)>"

    def test_a_loaded_and_processed_session(self):
        session = M3Session()
        session.load_eit(DRAEGER_FILE, vendor="draeger")
        session.preprocess_eit(filter_mode="lowpass", compute_pixel_tiv=False)
        session.detect_eit_breaths()

        text = repr(session)
        _assert_one_short_line(text)
        assert text.startswith("<M3Session(eit, 1 signal, ")
        _assert_one_short_line(repr(session.eit))
        assert repr(session.eit).startswith(
            "<EITRecording('draeger', 1200 frames, 20 Hz, 0 to 59.95 s"
        )
        lines = session.summary().splitlines()
        assert lines[0] == text
        assert lines[1] == f"  {session.eit!r}"
        assert f"  {session.signals!r}" in lines
        assert "  events: eit_breaths" in lines

    def test_a_directly_set_ventilator_and_the_linked_breaths_are_listed(self):
        session = M3Session()
        session.ventilator = VentilatorRecording(
            data={"array": np.zeros((3, 10)), "metadata": {"fs": 10.0}},
            path=Path("vent.txt"),
        )
        session.linked_breaths = [
            LinkedBreath(breaths={"ventilator": BreathEvent("ventilator", 0.0, 1.0)})
        ]

        lines = session.summary().splitlines()

        assert lines[0].startswith("<M3Session(ventilator")
        assert f"  {session.ventilator!r}" in lines
        assert "  1 linked breath" in lines
