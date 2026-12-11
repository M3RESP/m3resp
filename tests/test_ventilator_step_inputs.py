"""How the ventilator steps read their channels from the Signals made by
`ventilator.channels`, and how long a breath can be."""

from __future__ import annotations

import numpy as np
import pytest

from m3resp.core.exceptions import MissingModalityDataError
from m3resp.core.session import M3Session
from m3resp.ventilator import split_channels
from m3resp.workflows.steps.ventilator._shared import _bundle_signals, _channel
from m3resp.workflows.steps.ventilator.detection import (
    _ventilator_breaths,
    detect_breaths,
    find_occluded_breaths,
)

pytestmark = pytest.mark.ventilator

FS = 100.0
N = 1000


def _signals(labels, units=None, **kwargs):
    rows = np.vstack([np.full(N, float(i + 1)) for i in range(len(labels))])
    metadata = {"fs": FS, "labels": list(labels)}
    if units is not None:
        metadata["units"] = list(units)
    return _bundle_signals(
        split_channels({"array": rows, "metadata": metadata}, **kwargs)
    )


class TestChannels:
    def test_each_channel_is_a_ventilator_signal_with_its_recorded_unit(self):
        signals = _signals(["Paw", "Flow", "Volume"], units=["kPa", "L/min", "mL"])
        pressure = signals["airway_pressure"]
        assert pressure.unit == "kPa"
        assert pressure.modality == "ventilator"
        assert pressure.sample_frequency == FS
        assert pressure.metadata["label"] == "Paw"
        assert np.all(pressure.values == 1.0)
        assert signals["volume"].unit == "mL"

    def test_a_second_recordings_pressure_is_found_under_its_own_name(self):
        signals = _signals(["Paw", "Flow", "Volume"], origin="monitor", qualify=True)
        assert "airway_pressure" not in signals
        pressure = _channel(signals, "airway_pressure", step="a step")
        assert pressure.category == "airway_pressure"
        assert np.all(pressure.values == 1.0)

    def test_a_missing_pressure_is_a_clear_error(self):
        signals = _signals(["Flow", "Volume"], channels=("flow", "volume"))
        with pytest.raises(MissingModalityDataError, match="airway_pressure"):
            find_occluded_breaths(signals, session=M3Session(), peep=5.0)

    def test_a_bundle_is_not_accepted(self):
        bundle = split_channels(
            {"array": np.ones((3, N)), "metadata": {"fs": FS}},
        )
        with pytest.raises(TypeError, match="ventilator.channels"):
            detect_breaths(bundle, session=M3Session())


class TestRecordingLength:
    def test_a_breath_is_cut_at_the_end_of_the_recording(self):
        # A breath detected 6 samples before the end: its 0.5 s window would
        # run 19 samples past the end of the recording, so it is cut there.
        volume = _signals(["Volume"], channels=("volume",))["volume"]
        (breath,) = _ventilator_breaths(
            np.array([N - 6]), volume, width_seconds=0.5, source="test"
        )
        assert breath.extremum_index == N - 6
        assert breath.end_time == N / FS
        assert breath.end_index == N - 1
        assert breath.start_index == N - 6 - 25
