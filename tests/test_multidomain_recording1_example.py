"""The multidomain Recording1 example gives the multidomain numbers for window A2.

The expected values come from the multidomain results notebook's own chain
(tools/visualization_tools/paper_results_v2.py, adaptive stage off) on the
same window. Skipped when the session recordings are not on disk.
"""

from __future__ import annotations

import contextlib
import io
import os

import numpy as np
import pytest
import yaml

from m3resp import M3Session
from m3resp.workflows import load_spec, run_workflow

pytestmark = pytest.mark.emg

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SPEC = os.path.join(
    REPO_ROOT, "examples", "multidomain_recording1", "recording1_a2.workflow.yaml"
)
DATA = os.path.join(REPO_ROOT, "tests", "data", "TestPS3.txt")

EXPECTED_BREATH_TIMES_S = [
    146.1735, 152.2125, 158.251, 164.8705, 171.0465,
    177.0665, 183.5475, 189.7175, 196.196,
]  # fmt: skip


@pytest.mark.skipif(not os.path.isfile(DATA), reason="session recordings not on disk")
def test_recording1_a2_gives_the_multidomain_numbers():

    with open(SPEC, encoding="utf-8") as handle:
        spec = yaml.safe_load(handle)
    spec.pop("outputs", None)  # do not write result files from a test

    with contextlib.redirect_stdout(io.StringIO()):
        result = run_workflow(
            load_spec(spec, root=os.path.dirname(SPEC)), session=M3Session()
        )

    context = result.context
    fs = float(context.get("emg_envelope").sample_frequency)
    peaks = [breath.extremum_index for breath in context.get("emg_breath_events")]
    peak_times = np.asarray(peaks) / fs + 140.0
    assert len(context.get("ecg_peaks")) == 77
    np.testing.assert_allclose(peak_times, EXPECTED_BREATH_TIMES_S, atol=1e-6)
    rate = context.get("respiratory_rate")
    assert rate.unit == "Hz"
    assert rate.value * 60 == pytest.approx(9.719749582217148)
