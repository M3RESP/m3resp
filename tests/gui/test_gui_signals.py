"""Tests of the signal calls of the web interface service."""

from __future__ import annotations

import numpy as np
import pytest

from m3resp.data.signals import Signal

pytest.importorskip("fastapi")


def _emg_signal(duration: float = 60.0, sample_frequency: float = 1000.0) -> Signal:
    time = np.arange(round(duration * sample_frequency)) / sample_frequency
    values = np.sin(2.0 * np.pi * 0.3 * time)
    if values.size > 12_345:
        values[12_345] = 99.0
    return Signal(
        values=values,
        time=time,
        sample_frequency=sample_frequency,
        unit="µV",
        name="EMGdi",
        modality="emg",
        metadata={"label": "EMGdi · diaphragm"},
    )


@pytest.fixture
def emg_client(client):
    """A test client whose session holds one EMG signal in recording ``rec1``."""

    client.app.state.signals.add("rec1", _emg_signal())
    return client


def test_list_is_empty_without_signals(client):
    response = client.get("/api/signals")

    assert response.status_code == 200
    assert response.json() == []


def test_list_describes_each_signal(emg_client):
    response = emg_client.get("/api/signals")

    assert response.status_code == 200
    assert response.json() == [
        {
            "modality": "emg",
            "recording": "rec1",
            "signal": "EMGdi",
            "label": "EMGdi · diaphragm",
            "unit": "µV",
            "sample_frequency": 1000.0,
            "start": 0.0,
            "end": 59.999,
            "samples": 60_000,
        }
    ]


def test_read_whole_signal_gives_two_points_per_column(emg_client):
    response = emg_client.get("/api/signals/emg/rec1/EMGdi", params={"width": 500})

    assert response.status_code == 200
    body = response.json()
    assert body["downsampled"] is True
    assert body["start"] == 0.0
    assert body["end"] == 59.999
    assert len(body["time"]) == len(body["values"]) == 1000
    assert max(body["values"]) == 99.0
    assert body["info"]["signal"] == "EMGdi"


def test_read_short_range_gives_all_samples(emg_client):
    response = emg_client.get(
        "/api/signals/emg/rec1/EMGdi",
        params={"width": 800, "start": 10.0, "end": 10.5},
    )

    body = response.json()
    assert body["downsampled"] is False
    assert len(body["time"]) == 501
    assert body["time"][0] == pytest.approx(10.0)
    assert body["time"][-1] == pytest.approx(10.5)


def test_range_after_the_signal_gives_no_points(emg_client):
    response = emg_client.get(
        "/api/signals/emg/rec1/EMGdi",
        params={"width": 100, "start": 100.0, "end": 200.0},
    )

    assert response.status_code == 200
    assert response.json()["time"] == []


def test_nan_values_arrive_as_gaps(client):
    signal = _emg_signal(duration=1.0)
    signal.values[100:200] = np.nan
    client.app.state.signals.add("rec1", signal)

    body = client.get("/api/signals/emg/rec1/EMGdi", params={"width": 1000}).json()

    assert body["values"][100:200] == [None] * 100
    assert None not in body["values"][:100]


def test_end_before_start_is_refused(emg_client):
    response = emg_client.get(
        "/api/signals/emg/rec1/EMGdi",
        params={"width": 100, "start": 20.0, "end": 10.0},
    )

    assert response.status_code == 400
    assert response.json()["code"] == "invalid_time_range"


def test_unknown_signal_gives_not_found(emg_client):
    response = emg_client.get("/api/signals/emg/rec1/EMGpara", params={"width": 10})

    assert response.status_code == 404
    body = response.json()
    assert body["code"] == "signal_not_found"
    assert "EMGpara" in body["message"]


@pytest.mark.parametrize(
    ("path", "params"),
    [
        ("/api/signals/ecg/rec1/EMGdi", {"width": 10}),
        ("/api/signals/emg/rec1/EMGdi", {}),
        ("/api/signals/emg/rec1/EMGdi", {"width": 0}),
        ("/api/signals/emg/rec1/EMGdi", {"width": 10_001}),
        ("/api/signals/emg/rec1/EMGdi", {"width": 10, "start": "nan"}),
        ("/api/signals/emg/rec1/EMGdi", {"width": 10, "end": "inf"}),
        ("/api/signals/emg/rec1/EMGdi", {"width": 10, "start": "-inf"}),
    ],
)
def test_invalid_request_is_refused(emg_client, path, params):
    response = emg_client.get(path, params=params)

    assert response.status_code == 422
    assert response.json()["code"] == "invalid_request"


def test_signal_calls_need_the_access_key(emg_client):
    response = emg_client.get("/api/signals", headers={"X-M3Resp-Token": "wrong"})

    assert response.status_code == 401


@pytest.mark.parametrize("call", ["new", "load"])
def test_new_or_loaded_session_has_no_signals(emg_client, call):
    if call == "load":
        folder = emg_client.post("/api/session/save", json={}).json()["folder"]
        response = emg_client.post("/api/session/load", json={"folder": folder})
    else:
        response = emg_client.post("/api/session/new")

    assert response.status_code == 200
    assert emg_client.get("/api/signals").json() == []


def test_store_refuses_a_signal_of_another_modality(client):
    signal = _emg_signal()
    signal.modality = "monitor"

    with pytest.raises(ValueError, match="modality 'monitor'"):
        client.app.state.signals.add("rec1", signal)


@pytest.mark.parametrize(
    ("time", "values", "message"),
    [
        ([0.0], [1.0], "at least two"),
        ([0.0, 1.0, 1.0], [1.0, 2.0, 3.0], "strictly increasing"),
        ([0.0, np.nan, 2.0], [1.0, 2.0, 3.0], "finite"),
        ([0.0, 1.0], [[1.0, 2.0], [3.0, 4.0]], "one value per time"),
    ],
)
def test_store_refuses_a_signal_it_cannot_plot(client, time, values, message):
    signal = Signal(
        values=np.array(values), time=np.array(time), name="EMGdi", modality="emg"
    )

    with pytest.raises(ValueError, match=message):
        client.app.state.signals.add("rec1", signal)
    assert client.get("/api/signals").json() == []


def test_demo_signals_hold_thirty_minutes_of_emg(demo_client):
    client = demo_client
    infos = {info["signal"]: info for info in client.get("/api/signals").json()}
    assert set(infos) == {"EMGdi", "Paw"}
    assert infos["EMGdi"]["sample_frequency"] == 2048.0
    assert infos["EMGdi"]["samples"] == 1800 * 2048
    assert infos["Paw"]["modality"] == "ventilator"

    body = client.get("/api/signals/emg/demo/EMGdi", params={"width": 1500}).json()
    assert len(body["time"]) == 3000
