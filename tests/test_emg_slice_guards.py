"""When `M3Session.slice_emg` refuses to cut the EMG recording."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from m3resp import M3Session
from m3resp.data.signals import Signal
from m3resp.modalities.emg import EMGRecording, sample_window

pytestmark = pytest.mark.emg

FS = 1000.0
N_SAMPLES = 10_000


def _session(*, with_sampling_rate: bool = True) -> M3Session:
    rng = np.random.default_rng(0)
    metadata = {"labels": ["EMGdi"], "units": ["uV"]}
    if with_sampling_rate:
        metadata["fs"] = FS
    payload = {"array": rng.normal(size=(1, N_SAMPLES)), "metadata": metadata}
    session = M3Session(emg_loader=lambda *args, **kwargs: payload)
    session.load_emg("study.txt")
    return session


def test_slicing_after_preprocessing_is_refused_and_cuts_nothing():
    session = _session()
    session.preprocess_emg(remove_ecg=False)

    with pytest.raises(ValueError, match="must run before preprocess_emg"):
        session.slice_emg(1.0, 5.0)

    assert session.emg.n_samples == N_SAMPLES
    assert "emg_slice" not in session.parameters


def test_slicing_a_recording_without_a_sampling_rate_is_refused():
    session = _session(with_sampling_rate=False)

    with pytest.raises(ValueError, match="no sampling rate"):
        session.slice_emg(1.0, 5.0)

    assert session.emg.n_samples == N_SAMPLES


def test_a_recording_without_samples_has_no_window():
    empty = Signal(
        values=np.array([]),
        time=np.array([]),
        sample_frequency=FS,
        name="EMGdi",
        modality="emg",
    )
    recording = EMGRecording(
        path=Path("empty.txt"),
        file_format="custom",
        sample_frequency=FS,
        signals={"EMGdi": empty},
    )

    with pytest.raises(ValueError, match="holds no samples"):
        sample_window(recording, 0.0, None)
