"""Registering a reader for a third-party ventilator/EIT file format.

Loading previously only knew two sources, dispatched by file suffix: the EIT
`*.bin` and the sEMG multi-channel export. A file in some other vendor's
format - one this codebase has never heard of - needed a caller to hand-write
`loader=`/`eit_loader=` on every construction that reads it. This registry
lets a reader be declared once, by extension, so a new format becomes ordinary
dispatch rather than something every caller has to remember to inject.
"""

from __future__ import annotations

import numpy as np
import pytest
from eit_file_data_cases import small_eit_file_data

import m3resp.ventilator as vent
from m3resp.data import Signal
from m3resp.ventilator import (
    register_ventilator_loader,
    reset_ventilator_loaders,
    resolve_ventilator_source,
    unregister_ventilator_loader,
    ventilator_loaders,
)

FS = 100.0
N = 300


@pytest.fixture(autouse=True)
def _restore_registry():
    yield
    reset_ventilator_loaders()


def _wave(scale: float = 1.0) -> np.ndarray:
    return scale * np.sin(2 * np.pi * 0.25 * np.arange(N) / FS)


def _payload() -> dict:
    return {
        "array": np.vstack([_wave(10.0), _wave(5.0), _wave(1.0)]),
        "metadata": {"fs": FS, "labels": ["Paw", "Flow", "Volume"]},
    }


class TestRegistration:
    @pytest.mark.ventilator
    def test_an_extension_can_be_registered_with_or_without_a_leading_dot(self):
        register_ventilator_loader("mfx", lambda path, **kwargs: _payload())
        register_ventilator_loader(".mfy", lambda path, **kwargs: _payload())
        assert ventilator_loaders() == {".mfx": "ventilator", ".mfy": "ventilator"}

    @pytest.mark.ventilator
    def test_matching_is_case_insensitive(self):
        register_ventilator_loader(".MFX", lambda path, **kwargs: _payload())
        assert resolve_ventilator_source("recording.MfX") == "ventilator"

    @pytest.mark.ventilator
    def test_defaults_to_the_standalone_ventilator_clock(self):
        register_ventilator_loader("mfx", lambda path, **kwargs: _payload())
        assert resolve_ventilator_source("recording.mfx") == "ventilator"

    @pytest.mark.eit
    @pytest.mark.ventilator
    def test_an_invalid_source_is_rejected(self):
        with pytest.raises(ValueError, match="'eit'"):
            register_ventilator_loader(
                "mfx", lambda path, **kwargs: _payload(), source="impedance"
            )

    @pytest.mark.ventilator
    def test_unregistering_removes_it(self):
        register_ventilator_loader("mfx", lambda path, **kwargs: _payload())
        unregister_ventilator_loader("mfx")
        assert ventilator_loaders() == {}

    @pytest.mark.ventilator
    def test_reset_clears_every_registration(self):
        register_ventilator_loader("mfx", lambda path, **kwargs: _payload())
        register_ventilator_loader("mfy", lambda path, **kwargs: _payload())
        reset_ventilator_loaders()
        assert ventilator_loaders() == {}


class TestDispatch:
    @pytest.mark.ventilator
    def test_a_registered_extension_is_used_automatically(self):
        payload = _payload()
        register_ventilator_loader("mfx", lambda path, **kwargs: payload)
        assert vent.load("recording.mfx") is payload

    @pytest.mark.ventilator
    def test_the_loader_receives_the_path(self):
        seen = {}

        def reader(path, **kwargs):
            seen["path"] = path
            return _payload()

        register_ventilator_loader("mfx", reader)
        vent.load("study.mfx")
        assert seen["path"] == "study.mfx"

    @pytest.mark.emg
    @pytest.mark.ventilator
    def test_an_unregistered_extension_still_falls_back_to_the_semg_path(self):
        register_ventilator_loader("mfx", lambda path, **kwargs: _payload())
        called = {}
        vent.load(
            "recording.txt",
            loader=lambda path, **kwargs: called.setdefault("used", True) or _payload(),
        )
        assert called == {"used": True}

    @pytest.mark.emg
    @pytest.mark.ventilator
    def test_an_explicit_source_bypasses_the_registry(self):
        # A registered loader for `.mfx`, but the caller insists this
        # particular file is really the sEMG-style path - the injected
        # `loader=` should win, not the registration.
        register_ventilator_loader("mfx", lambda path, **kwargs: _payload())
        semg_payload = _payload()
        loaded = vent.load(
            "recording.mfx", source="emg", loader=lambda path, **kwargs: semg_payload
        )
        assert loaded is semg_payload

    @pytest.mark.ventilator
    def test_the_loaded_payload_preprocesses_like_any_other_recording(self):
        register_ventilator_loader("mfx", lambda path, **kwargs: _payload())
        recording = vent.load("study.mfx")
        processed = vent.preprocess(recording)
        assert processed["airway_pressure"].shape == (N,)

    @pytest.mark.emg
    @pytest.mark.ventilator
    def test_a_bin_suffix_can_be_overridden_by_a_registered_extension(self):
        # A registered extension takes priority over the built-in suffix
        # dispatch, even one that would otherwise mean "read as EIT".
        payload = _payload()
        register_ventilator_loader("bin", lambda path, **kwargs: payload, source="emg")
        assert vent.load("recording.bin") is payload


@pytest.mark.eit
@pytest.mark.ventilator
class TestEitSourcedRegistration:
    def _recording(self):
        """The data of an EIT file with airway pressure, flow and volume."""

        def waveform(label, values, unit):
            return Signal(
                values=np.asarray(values, dtype=float),
                time=np.arange(N) / FS,
                sample_frequency=FS,
                unit=unit,
                name=label,
                modality="eit",
            )

        return small_eit_file_data(
            "study.mfz",
            "draeger",
            n_frames=N,
            sample_frequency=FS,
            signals={
                "airway pressure": waveform("airway pressure", _wave(10.0), "mbar"),
                "flow": waveform("flow", _wave(5.0), "L/min"),
                "volume": waveform("volume", _wave(500.0), "mL"),
            },
        )

    def test_an_eit_sourced_registration_is_unpacked_like_the_builtin_eit_path(self):
        recording = self._recording()
        register_ventilator_loader(
            "mfz", lambda path, **kwargs: recording, source="eit"
        )
        payload = vent.load("study.mfz")
        assert payload["metadata"]["source"] == "eit"
        assert payload["array"].shape == (3, N)

    def test_the_reader_does_not_receive_channel_or_fs_kwargs(self):
        recording = self._recording()
        seen_kwargs = {}

        def reader(path, **kwargs):
            seen_kwargs.update(kwargs)
            return recording

        register_ventilator_loader("mfz", reader, source="eit")
        vent.load("study.mfz", ventilator_channels=("airway_pressure",), fs=50.0)
        assert "ventilator_channels" not in seen_kwargs
        assert "fs" not in seen_kwargs

    def test_ventilator_channels_still_selects_which_channels_are_read(self):
        recording = self._recording()
        register_ventilator_loader(
            "mfz", lambda path, **kwargs: recording, source="eit"
        )
        payload = vent.load(
            "study.mfz", ventilator_channels=("airway_pressure", "flow")
        )
        assert payload["array"].shape == (2, N)

    def test_the_reported_clock_is_eit(self):
        recording = self._recording()
        register_ventilator_loader(
            "mfz", lambda path, **kwargs: recording, source="eit"
        )
        assert resolve_ventilator_source("study.mfz") == "eit"
