"""Input checks of EMG breath detection and onset/offset detection
(`m3resp.emg.processing.breath_detection`).

The detection results themselves are compared with ReSurfEMG in the
regression tests; these tests cover what happens with unusual input.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
from emg_array_api import signal

from m3resp.core.exceptions import UnsupportedWorkflowError
from m3resp.data.events import BreathEvent
from m3resp.emg.processing import detect_breath_boundaries, detect_breaths

pytestmark = pytest.mark.emg

FS = 100
PEAKS = (200, 500, 800)


def _envelope(first_time: float = 0.0):
    """Three smooth bursts, peaking at the samples in `PEAKS`."""

    t = np.arange(1000) / FS
    values = sum(np.exp(-0.5 * ((t - peak / FS) / 0.3) ** 2) for peak in PEAKS)
    envelope = signal(values, FS, name="envelope")
    return replace(envelope, time=envelope.time + first_time)


def _breath_at_index(peak: int, first_time: float) -> BreathEvent:
    time = first_time + peak / FS
    return BreathEvent(
        modality="emg", start_time=time, end_time=time, extremum_index=peak
    )


def _breath_at_time(peak: int, first_time: float) -> BreathEvent:
    time = first_time + peak / FS
    return BreathEvent(
        modality="emg", start_time=time, end_time=time, extremum_time=time
    )


def test_detect_breaths_needs_a_signal():
    with pytest.raises(UnsupportedWorkflowError, match="detector=callable"):
        detect_breaths(np.zeros(100))


def test_detect_breaths_needs_a_sampling_rate():
    envelope = replace(_envelope(), sample_frequency=None)
    baseline = replace(envelope, values=np.zeros_like(envelope.values))

    with pytest.raises(ValueError, match="sample_frequency"):
        detect_breaths(envelope, baseline=baseline)


@pytest.mark.parametrize("first_time", [0.0, 10.0])
def test_a_peak_given_by_time_gives_the_same_boundaries_as_by_index(first_time):
    """After `slice_emg` the envelope starts later than 0 s; a peak time is
    counted from the envelope's first sample, not from 0."""

    envelope = _envelope(first_time)

    by_index = detect_breath_boundaries(
        envelope,
        [_breath_at_index(p, first_time) for p in PEAKS],
        method="slope_extrapolation",
    )
    by_time = detect_breath_boundaries(
        envelope,
        [_breath_at_time(p, first_time) for p in PEAKS],
        method="slope_extrapolation",
    )

    assert [b.extremum_index for b in by_time] == list(PEAKS)
    assert [(b.start_index, b.end_index) for b in by_time] == [
        (b.start_index, b.end_index) for b in by_index
    ]
    for breath in by_time:
        assert breath.start_index <= breath.extremum_index <= breath.end_index
        assert breath.start_time == pytest.approx(first_time + breath.start_index / FS)
        assert breath.metadata["boundaries_measured"] is True


def test_a_breath_without_a_peak_is_an_error():
    breath = BreathEvent(modality="emg", start_time=1.0, end_time=2.0)

    with pytest.raises(ValueError, match="Every breath needs a peak"):
        detect_breath_boundaries(_envelope(), [breath], method="slope_extrapolation")


def test_baseline_crossing_needs_a_baseline():
    with pytest.raises(ValueError, match="needs the baseline"):
        detect_breath_boundaries(_envelope(), [_breath_at_index(p, 0.0) for p in PEAKS])


def test_an_unknown_boundary_method_is_an_error():
    with pytest.raises(ValueError, match="method must be one of"):
        detect_breath_boundaries(_envelope(), [], method="threshold")
