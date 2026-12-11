"""Before/after traces for the raw synchronization plot
(`m3resp.synchronization.raw_traces`)."""

from __future__ import annotations

import numpy as np
import pytest
from emg_array_api import emg_recording

from m3resp.core.session import M3Session
from m3resp.synchronization.raw_traces import raw_synchronization_traces

pytestmark = pytest.mark.emg


class TestRawSynchronizationTraces:
    def test_no_loaded_modality_returns_empty_traces(self):
        session = M3Session()
        assert raw_synchronization_traces(session, "emg") == {}

    def test_emg_trace_includes_time_and_values(self):
        session = M3Session()
        array = np.array([[0.0, 1.0, 2.0, 3.0]])
        session.emg = emg_recording(array, 2.0, labels=["ch0"], units=["mV"])

        traces = raw_synchronization_traces(session, "emg")

        assert traces["emg"]["values"] == [0.0, 1.0, 2.0, 3.0]
        assert traces["emg"]["time"] == [0.0, 0.5, 1.0, 1.5]
