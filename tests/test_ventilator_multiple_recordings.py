"""Several instruments recording ventilator data in one session.

A ventilator export and an EIT `*.bin` can both carry an airway pressure, and
they are different measurements: different transducer, different position,
different sampling. The session therefore files ventilator recordings by name
rather than holding one, and a non-primary recording's channels are named apart
so the two airway pressures stay distinct all the way to `session.signals`.

Also covers the two producers outside the ventilator adapter that used to pick
ventilator columns by position independently of it.
"""

from __future__ import annotations

import os

import numpy as np
import pytest
from eit_file_data_cases import small_eit_file_data

import m3resp.ventilator as vent
from m3resp.core.exceptions import MissingModalityDataError
from m3resp.core.session import M3Session
from m3resp.data import Signal

FS = 100.0
N = 500


def _wave(scale: float = 1.0) -> np.ndarray:
    return scale * np.sin(2 * np.pi * 0.25 * np.arange(N) / FS)


def _payload(labels, units=None, rows=None) -> dict:
    rows = rows if rows is not None else [_wave(i + 1) for i in range(len(labels))]
    metadata: dict = {"fs": FS, "labels": list(labels)}
    if units is not None:
        metadata["units"] = list(units)
    return {"array": np.vstack(rows), "metadata": metadata}


def _session(
    payloads: dict[str, dict], eit_recording: object | None = None
) -> M3Session:
    """A session whose EMG loader returns a different payload per path.

    `eit_recording` sets a custom EIT loader too, for the `.bin` route where
    the ventilator waveforms come out of the EIT recording itself.
    """

    return M3Session(
        emg_loader=lambda path, **kwargs: payloads[str(path)],
        eit_loader=(
            (lambda path, vendor=None, **kwargs: eit_recording)
            if eit_recording is not None
            else None
        ),
    )


def _eit_recording() -> object:
    """The data of an EIT file with Medibus ventilator waveforms."""

    def waveform(label, values, unit):
        return Signal(
            values=np.asarray(values, dtype=float),
            time=np.arange(len(values)) / FS,
            sample_frequency=FS,
            unit=unit,
            name=label,
            modality="eit",
        )

    channels = (
        waveform("global_impedance_(raw)", _wave(100.0), "a.u."),
        waveform("airway pressure", _wave(10.0), "mbar"),
        waveform("flow", _wave(5.0), "L/min"),
        waveform("volume", _wave(500.0), "mL"),
    )
    return small_eit_file_data(
        "study.bin",
        "draeger",
        n_frames=len(channels[0].values),
        sample_frequency=FS,
        signals={channel.name: channel for channel in channels},
    )


class TestPositionalProducersNowResolveByName:
    @pytest.mark.emg
    @pytest.mark.ventilator
    def test_emg_postprocessing_finds_channels_by_label(self):
        # Columns out of the historical pressure/flow/volume order: only
        # name resolution gets these right. `postprocess_emg` splits an
        # unprocessed ventilator recording with this adapter.
        split = vent.preprocess(_payload(["Volume", "Paw", "Flow"]))
        assert split["channel_indices"] == {
            "airway_pressure": 1,
            "flow": 2,
            "volume": 0,
        }

    @pytest.mark.emg
    @pytest.mark.ventilator
    def test_emg_postprocessing_lets_labels_beat_column_order(self):
        # Postprocessing used to pass columns 0/1/2 itself, which overrode the
        # labels. The same recording with its columns shuffled (and labelled)
        # must give the same ventilator breaths and Poccs.
        data = os.path.join(os.path.dirname(__file__), "data")
        reader = M3Session()
        reader.load_ventilator(
            os.path.join(data, "vent_data_synth_quiet_breathing.Poly5"),
            source="ventilator",
            verbose=False,
        )
        loaded = reader.ventilator.data
        rows = np.asarray(loaded["array"], dtype=float)
        metadata = {**loaded["metadata"], "labels": ["Paw", "Flow", "Volume"]}
        in_order = {"array": rows, "metadata": metadata}
        shuffled = {
            "array": rows[[2, 0, 1]],
            "metadata": {**metadata, "labels": ["Volume", "Paw", "Flow"]},
        }

        def detections(payload):
            session = M3Session(ventilator_loader=lambda *args, **kwargs: payload)
            session.load_emg(
                os.path.join(data, "emg_data_synth_quiet_breathing.Poly5"),
                verbose=False,
            )
            session.preprocess_emg(channel=0)
            session.detect_emg_breaths()
            session.load_ventilator("ventilator.Poly5", source="ventilator")
            session.postprocess_emg()
            return [
                [event.extremum_time for event in session.events.get(key, [])]
                for key in ("ventilator_breaths", "ventilator_occlusions")
            ]

        in_order_detections = detections(in_order)
        assert in_order_detections[0], "the ventilator breaths were found"
        assert detections(shuffled) == in_order_detections

    @pytest.mark.ventilator
    def test_an_unlabelled_recording_still_uses_the_old_positions(self):
        payload = {"array": np.vstack([_wave(i + 1) for i in range(3)])}
        split = vent.preprocess(payload, fs=FS)
        assert split["channel_indices"] == {
            "airway_pressure": 0,
            "flow": 1,
            "volume": 2,
        }

    @pytest.mark.ventilator
    def test_explicit_indices_still_win(self):
        split = vent.preprocess(_payload(["Paw", "Flow", "Volume"]), volume_channel=0)
        assert split["channel_indices"]["volume"] == 0

    @pytest.mark.ventilator
    def test_no_ventilator_is_an_error(self):
        with pytest.raises(TypeError, match="needs an array"):
            vent.preprocess(None)

    @pytest.mark.ventilator
    def test_a_missing_array_is_still_an_error(self):
        with pytest.raises(TypeError, match="needs an array"):
            vent.preprocess({"metadata": {"fs": FS}})

    @pytest.mark.ventilator
    def test_a_missing_sample_rate_is_still_an_error(self):
        with pytest.raises(TypeError, match="needs a sampling rate"):
            vent.preprocess({"array": np.vstack([_wave()] * 3), "metadata": {}})

    @pytest.mark.ventilator
    def test_the_workflow_step_can_select_channels(self):
        from m3resp.workflows.steps.ventilator.loading import (
            channels as ventilator_channels,
        )

        result = ventilator_channels(
            _payload(["Paw", "Flow", "Volume", "esophageal pressure (pod)"]),
            channels=("airway_pressure", "esophageal_pressure"),
        )
        signals = result["ventilator_signals"]
        assert set(signals) == {"airway_pressure", "esophageal_pressure"}
        assert signals["esophageal_pressure"].category == "esophageal_pressure"


@pytest.mark.emg
@pytest.mark.eit
@pytest.mark.ventilator
@pytest.mark.multimodal
class TestOneRecordingIsUnchanged:
    def test_the_primary_recording_is_still_reachable_the_old_way(self):
        session = _session({"vent.txt": _payload(["Paw", "Flow", "Volume"])})
        session.load_ventilator("vent.txt")

        assert session.ventilator is not None
        assert session.raw["ventilator"] is session.ventilator
        assert session.raw["vent"] is session.ventilator
        assert session.primary_ventilator_name() == "default"

    def test_channels_keep_their_bare_names(self):
        session = _session({"vent.txt": _payload(["Paw", "Flow", "Volume"])})
        session.load_ventilator("vent.txt")
        session.preprocess_ventilator()

        assert {signal.channel for signal in session.signals} == {
            "airway_pressure",
            "flow",
            "volume",
        }

    def test_the_recording_still_gets_its_channels_back(self):
        session = _session({"vent.txt": _payload(["Paw", "Flow", "Volume"])})
        session.load_ventilator("vent.txt")
        session.preprocess_ventilator()

        assert session.ventilator is not None
        assert session.ventilator.airway_pressure is not None
        assert session.ventilator.fs == FS


class TestTwoRecordings:
    def _session(self) -> M3Session:
        session = _session(
            {
                "ventilator.txt": _payload(
                    ["Paw", "Flow", "Volume"], units=["cmH2O", "L/min", "L"]
                ),
                "eit_medibus.txt": _payload(
                    ["airway pressure", "flow", "volume"],
                    units=["mbar", "L/min", "mL"],
                ),
            }
        )
        session.load_ventilator("ventilator.txt")
        session.load_ventilator("eit_medibus.txt", name="eit")
        return session

    @pytest.mark.emg
    @pytest.mark.eit
    @pytest.mark.ventilator
    @pytest.mark.multimodal
    def test_both_are_filed_under_their_names(self):
        session = self._session()
        assert set(session.ventilators) == {"default", "eit"}

    @pytest.mark.emg
    @pytest.mark.eit
    @pytest.mark.ventilator
    @pytest.mark.multimodal
    def test_the_first_stays_primary(self):
        session = self._session()
        assert session.primary_ventilator_name() == "default"
        assert session.raw["ventilator"] is session.ventilators["default"]

    @pytest.mark.emg
    @pytest.mark.eit
    @pytest.mark.ventilator
    @pytest.mark.multimodal
    def test_a_named_recording_is_retrievable(self):
        session = self._session()
        assert session.get_ventilator("eit") is session.ventilators["eit"]

    @pytest.mark.emg
    @pytest.mark.eit
    @pytest.mark.ventilator
    @pytest.mark.multimodal
    def test_an_unknown_name_names_what_is_loaded(self):
        session = self._session()
        with pytest.raises(MissingModalityDataError, match="'eit'"):
            session.get_ventilator("nope")

    @pytest.mark.ventilator
    def test_asking_before_loading_is_an_error(self):
        with pytest.raises(MissingModalityDataError, match="load_ventilator"):
            M3Session().get_ventilator()

    @pytest.mark.emg
    @pytest.mark.eit
    @pytest.mark.ventilator
    @pytest.mark.multimodal
    def test_the_second_recordings_channels_are_named_apart(self):
        session = self._session()
        session.preprocess_ventilator()
        session.preprocess_ventilator(name="eit")

        channels = {signal.channel for signal in session.signals}
        assert {"airway_pressure", "flow", "volume"} <= channels
        assert {"airway_pressure__eit", "flow__eit", "volume__eit"} <= channels

    @pytest.mark.emg
    @pytest.mark.eit
    @pytest.mark.ventilator
    @pytest.mark.multimodal
    def test_both_airway_pressures_survive_as_the_same_quantity(self):
        session = self._session()
        session.preprocess_ventilator()
        session.preprocess_ventilator(name="eit")

        airway = session.signals.for_category("airway_pressure")
        assert {signal.channel for signal in airway} == {
            "airway_pressure",
            "airway_pressure__eit",
        }

    @pytest.mark.emg
    @pytest.mark.eit
    @pytest.mark.ventilator
    @pytest.mark.multimodal
    def test_each_pressure_keeps_the_unit_its_device_reported(self):
        session = self._session()
        session.preprocess_ventilator()
        session.preprocess_ventilator(name="eit")

        units = {
            signal.channel: signal.unit
            for signal in session.signals.for_category("volume")
        }
        # Not converted: the ventilator export reports litres, the Medibus
        # channels millilitres.
        assert units == {"volume": "L", "volume__eit": "mL"}

    @pytest.mark.emg
    @pytest.mark.eit
    @pytest.mark.ventilator
    @pytest.mark.multimodal
    def test_each_recording_lands_in_its_own_variant(self):
        session = self._session()
        session.preprocess_ventilator()
        session.preprocess_ventilator(name="eit")

        assert set(session.processed_variants["ventilator"]) == {"default", "eit"}

    @pytest.mark.emg
    @pytest.mark.eit
    @pytest.mark.ventilator
    @pytest.mark.multimodal
    def test_the_named_recording_gets_its_own_channels_back(self):
        session = self._session()
        session.preprocess_ventilator(name="eit")

        recording = session.get_ventilator("eit")
        assert recording.airway_pressure is not None
        assert recording.volume is not None
        # The primary recording was not touched by preprocessing the other one.
        assert session.ventilators["default"].airway_pressure is None

    @pytest.mark.emg
    @pytest.mark.eit
    @pytest.mark.ventilator
    @pytest.mark.multimodal
    def test_the_two_pressures_hold_different_data(self):
        session = _session(
            {
                "a.txt": _payload(["Paw", "Flow", "Volume"], rows=[_wave(10.0)] * 3),
                "b.txt": _payload(["Paw", "Flow", "Volume"], rows=[_wave(3.0)] * 3),
            }
        )
        session.load_ventilator("a.txt")
        session.load_ventilator("b.txt", name="second")
        session.preprocess_ventilator()
        session.preprocess_ventilator(name="second")

        by_channel = {
            signal.channel: signal
            for signal in session.signals
            if signal.processing_state == "raw"
        }
        assert not np.allclose(
            by_channel["airway_pressure"].values,
            by_channel["airway_pressure__second"].values,
        )


@pytest.mark.emg
@pytest.mark.eit
@pytest.mark.ventilator
@pytest.mark.multimodal
class TestVentilatorInheritsItsHostsClock:
    """Ventilator channels carried inside another modality's file move with it.

    Waveforms read out of the EIT `*.bin` or the sEMG export are samples of
    that recording's own time base. They are copied into a separate array
    rather than kept as a view, so cutting the host has to cut them too - and
    they must not be cut on their own, which would move them out of line with
    their host. (Cutting the EIT together with a `*.bin`-sourced ventilator is
    tested in tests/test_eit_slice.py, which needs a real eitprocessing
    Sequence.)
    """

    def test_a_bin_is_recognised_as_carrying_the_eit_clock(self):
        from m3resp.ventilator import resolve_ventilator_source

        assert resolve_ventilator_source("study.bin") == "eit"
        assert resolve_ventilator_source("study.txt") == "emg"
        assert resolve_ventilator_source("study.txt", "ventilator") == "ventilator"

    def test_a_bin_sourced_recording_reports_the_eit_clock(self):
        from m3resp.modalities.ventilator import ventilator_clock

        session = _session({}, eit_recording=_eit_recording())
        session.load_ventilator("study.bin")
        assert ventilator_clock(session.ventilator) == "eit"

    def test_a_bin_sourced_recording_is_not_cut_on_its_own(self):
        session = _session({}, eit_recording=_eit_recording())
        session.load_ventilator("study.bin")
        before = session.ventilator.data["array"].shape[1]

        with pytest.raises(ValueError, match="slice_eit"):
            session.slice_ventilator(1.0)
        assert session.ventilator.data["array"].shape[1] == before

    def test_an_semg_sourced_recording_reports_the_emg_clock(self):
        from m3resp.modalities.ventilator import ventilator_clock

        session = _session({"study.txt": _payload(["Paw", "Flow", "Volume"])})
        session.load_ventilator("study.txt")
        assert ventilator_clock(session.ventilator) == "emg"

    def test_a_standalone_export_keeps_its_own_clock(self):
        from m3resp.modalities.ventilator import ventilator_clock

        session = _session({"monitor.txt": _payload(["Paw", "Flow", "Volume"])})
        session.load_ventilator("monitor.txt", source="ventilator")
        assert ventilator_clock(session.ventilator) == "ventilator"

    def test_cutting_emg_also_cuts_the_ventilator_it_carried(self):
        session = _session(
            {
                "emg.txt": _payload(["EMGdi"]),
                "study.txt": _payload(["Paw", "Flow", "Volume"]),
            }
        )
        session.load_emg("emg.txt")
        session.load_ventilator("study.txt")
        before = session.ventilator.data["array"].shape[1]

        session.slice_emg(1.0)
        after = session.ventilator.data["array"].shape[1]
        assert after == before - int(1.0 * FS)

    def test_a_hosted_recording_is_not_cut_on_its_own(self):
        session = _session({"study.txt": _payload(["Paw", "Flow", "Volume"])})
        session.load_ventilator("study.txt")
        before = session.ventilator.data["array"].shape[1]

        # It stays lined up with the sEMG it came from: cutting it alone
        # would move it out of line, so it is refused.
        with pytest.raises(ValueError, match="slice_emg"):
            session.slice_ventilator(1.0)
        assert session.ventilator.data["array"].shape[1] == before

    def test_a_standalone_export_is_cut_by_slice_ventilator(self):
        session = _session({"monitor.txt": _payload(["Paw", "Flow", "Volume"])})
        session.load_ventilator("monitor.txt", source="ventilator")
        before = session.ventilator.data["array"].shape[1]

        session.slice_ventilator(1.0)
        assert session.ventilator.data["array"].shape[1] == before - int(1.0 * FS)

    def test_a_standalone_export_is_untouched_by_slice_emg(self):
        session = _session(
            {
                "emg.txt": _payload(["EMGdi"]),
                "monitor.txt": _payload(["Paw", "Flow", "Volume"]),
            }
        )
        session.load_emg("emg.txt")
        session.load_ventilator("monitor.txt", source="ventilator")
        before = session.ventilator.data["array"].shape[1]

        session.slice_emg(1.0)
        assert session.ventilator.data["array"].shape[1] == before

    def test_each_recording_follows_its_own_host(self):
        session = _session(
            {
                "emg.txt": _payload(["EMGdi"]),
                "study.txt": _payload(["Paw", "Flow", "Volume"]),
                "monitor.txt": _payload(["Paw", "Flow", "Volume"]),
            }
        )
        session.load_emg("emg.txt")
        session.load_ventilator("study.txt")
        session.load_ventilator("monitor.txt", name="monitor", source="ventilator")
        hosted = session.ventilators["default"].data["array"].shape[1]
        standalone = session.ventilators["monitor"].data["array"].shape[1]

        session.slice_emg(1.0)
        assert session.ventilators["default"].data["array"].shape[1] < hosted
        assert session.ventilators["monitor"].data["array"].shape[1] == standalone
