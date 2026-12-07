"""Cutting one recording to a time window (`m3resp.modalities.emg` and
`m3resp.modalities.ventilator`). The EIT counterparts are tested in
tests/test_eit_slice.py, which needs a real eitprocessing Sequence."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from m3resp.modalities import emg, ventilator
from m3resp.modalities.emg import EMGRecording


def _emg(n_samples: int = 100, fs: float = 10.0) -> EMGRecording:
    return EMGRecording(
        data={
            "array": np.arange(float(n_samples)).reshape(1, n_samples),
            "metadata": {"fs": fs},
        },
        path=Path("synthetic.npy"),
    )


def _ventilator(n_samples: int = 100, fs: float | None = 10.0) -> dict:
    metadata = {"fs": fs} if fs is not None else {}
    return {"array": np.vstack([np.arange(float(n_samples))] * 3), "metadata": metadata}


class TestEmgSampleWindow:
    def test_seconds_become_sample_numbers(self):
        window = emg.sample_window(_emg(), 1.0, 5.0)

        assert (window.start_index, window.end_index) == (10, 50)
        assert window.n_samples == 100
        assert window.shift_seconds == 1.0
        assert window.sample_frequency == 10.0

    def test_without_an_end_the_window_runs_to_the_end(self):
        window = emg.sample_window(_emg(), 1.0, None)

        assert window.end_time is None
        assert window.end_index == 100

    @pytest.mark.parametrize(
        ("start", "end", "message"),
        [
            (5.0, 5.0, "must be before"),
            (6.0, 5.0, "must be before"),
            (20.0, 30.0, "no sample lies between"),
        ],
    )
    def test_a_window_without_samples_is_refused(self, start, end, message):
        with pytest.raises(ValueError, match=message):
            emg.sample_window(_emg(), start, end)

    def test_a_window_partly_outside_keeps_the_samples_inside(self):
        window = emg.sample_window(_emg(), -1.0, 11.0)

        assert (window.start_index, window.end_index) == (0, 100)

    def test_a_start_between_samples_keeps_the_next_sample(self):
        # Samples every 0.1 s: 1.04 s lies between samples 10 and 11.
        window = emg.sample_window(_emg(), 1.04, 5.06)

        assert (window.start_index, window.end_index) == (11, 51)
        assert window.shift_seconds == pytest.approx(1.1)

    def test_end_inclusive_keeps_the_sample_at_the_end(self):
        window = emg.sample_window(_emg(), 1.0, 5.0, end_inclusive=True)

        assert (window.start_index, window.end_index) == (10, 51)

    def test_neighbouring_windows_share_no_sample_and_miss_none(self):
        first = emg.sample_window(_emg(), 0.0, 3.33)
        second = emg.sample_window(_emg(), 3.33, None)

        assert first.end_index == second.start_index == 34


class TestEmgKeepSamples:
    def test_keeping_every_sample_changes_nothing(self):
        recording = _emg()
        before = recording.data["array"].copy()

        emg.keep_samples(recording, 0, 100)

        np.testing.assert_array_equal(recording.data["array"], before)

    def test_cuts_the_recording_in_place_and_refreshes_raw(self):
        recording = _emg()

        emg.keep_samples(recording, 10, 100)

        assert recording.data["array"].shape == (1, 90)
        assert recording.data["array"][0, 0] == 10.0
        assert recording.raw is recording.data["array"]


class TestVentilatorCutting:
    def test_sample_window_names_the_recording_in_errors(self):
        with pytest.raises(ValueError, match="'monitor'"):
            ventilator.sample_window(_ventilator(), 20.0, 30.0, name="monitor")

    def test_the_window_is_found_at_its_own_rate(self):
        payload = _ventilator(n_samples=200, fs=20.0)

        # 1 s to 8 s at 20 Hz: samples 20 up to, not including, 160.
        assert ventilator.window_indices(payload, 1.0, 8.0) == (20, 160)
        assert ventilator.window_indices(payload, 1.0, 8.0, end_inclusive=True) == (
            20,
            161,
        )
        assert ventilator.window_indices(payload, 1.0, None) == (20, 200)

    def test_an_empty_window_is_refused(self):
        payload = _ventilator(n_samples=10, fs=1.0)

        with pytest.raises(ValueError, match="remove every sample"):
            ventilator.window_indices(payload, 3.2, 3.8)
        assert payload["array"].shape == (3, 10)

    def test_a_recording_without_a_sampling_rate_has_no_window(self):
        assert ventilator.window_indices(_ventilator(fs=None), 1.0, 2.0) is None

    def test_a_time_axis_in_the_metadata_is_cut_too(self):
        payload = _ventilator()
        payload["metadata"]["time"] = 36528.5 + np.arange(100) / 10.0

        ventilator.keep_samples(payload, 10, 100)

        assert payload["metadata"]["time"][0] == pytest.approx(36529.5)
        assert len(payload["metadata"]["time"]) == 90
