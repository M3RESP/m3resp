"""The in-between arrays of the ECG-removal steps (gate mask, wavelet
decomposition and thresholds) are returned as step captures, with the
shapes and dtypes the processing functions give. They are no longer stored
as array-valued ``ParameterResult``s; the cleaned EMG is a ``Signal`` in
``session.signals``.
"""

from __future__ import annotations

import pytest
from emg_array_api import signal

from m3resp.core.session import M3Session
from m3resp.workflows.steps.emg import (
    ecg_detect_peaks,
    ecg_gating,
    ecg_wavelet_denoising,
)

pytestmark = pytest.mark.emg

np = pytest.importorskip("numpy")

FS = 2048.0


def _trace(n_samples: int, seed: int):
    values = np.random.default_rng(seed).normal(size=n_samples)
    return signal(values, FS, name="EMGdi_bandpass_filtered", channel="EMGdi")


def test_ecg_wavelet_captures_have_one_value_per_sample():
    """The wavelet thresholds and gates cover every sample."""
    session = M3Session()
    n_samples = 20 * 2048 + 5  # not a multiple of 2**levels: exercises padding
    trace = _trace(n_samples, seed=0)
    peaks = ecg_detect_peaks(session=session, signal=trace)["ecg_peaks"]

    out = ecg_wavelet_denoising(trace, peaks, session=session, levels=4)

    captures = out["ecg_wavelet_captures"]
    decomposition = np.asarray(captures["decomposition"])
    thresholds = np.asarray(captures["thresholds"])
    gates = np.asarray(captures["gate_bool_array"])
    # The decomposition keeps the padded length, a multiple of 2**levels.
    assert decomposition.shape[-1] >= n_samples
    assert decomposition.shape[-1] % 2**4 == 0
    assert thresholds.shape == (
        4 + 1,
        n_samples,
    )  # one row per level, plus the approximation
    assert gates.shape[-1] == n_samples
    # 0/1 floats, as upstream (the gates are joined to float zero padding).
    assert set(np.unique(gates)) <= {0.0, 1.0}
    assert np.all(np.isfinite(thresholds))
    cleaned = out["ecg_cleaned_emg"]
    assert len(cleaned.values) == n_samples
    assert any(cleaned is stored for stored in session.signals)


def test_ecg_gate_mask_is_a_bool_array_over_every_sample():
    """The ECG gate mask is a boolean array, True inside the gates."""
    session = M3Session()
    trace = _trace(8192, seed=1)
    peaks = ecg_detect_peaks(session=session, signal=trace)["ecg_peaks"]

    out = ecg_gating(trace, peaks, session=session)

    captures = out["ecg_gating_captures"]
    mask = np.asarray(captures["gate_mask"])
    assert mask.dtype == bool
    assert mask.shape == trace.values.shape
    if peaks:
        assert mask.any()
    starts = np.asarray(captures["gate_start_indexes"])
    ends = np.asarray(captures["gate_end_indexes"])
    assert len(starts) == len(ends)
    assert np.all(starts <= ends)
