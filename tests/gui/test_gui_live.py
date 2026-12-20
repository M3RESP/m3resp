"""The live connection (``/api/ws``) and the hub that numbers its events."""

from __future__ import annotations

import asyncio
import threading

import pytest

pytest.importorskip("fastapi")

from fastapi import WebSocketDisconnect

from m3resp.gui.live import LiveHub
from m3resp.gui.models import JobEvent

TOKEN = "test-token"
ADDRESS = f"/api/ws?token={TOKEN}"
OWN_ORIGIN = {"origin": "http://testserver"}


def _job(status="running", fraction=None, message=""):
    return JobEvent(job_id="load-1", status=status, fraction=fraction, message=message)


def test_tab_gets_ready_then_the_events_in_order(client):
    hub = client.app.state.live
    with client.websocket_connect(ADDRESS, headers=OWN_ORIGIN) as connection:
        assert connection.receive_json() == {"type": "ready", "seq": 0}

        hub.publish(_job(fraction=0.5, message="Reading the EIT file"))
        hub.publish(_job(status="done", fraction=1.0))

        first = connection.receive_json()
        second = connection.receive_json()

    assert first == {
        "type": "job",
        "seq": 1,
        "job_id": "load-1",
        "status": "running",
        "fraction": 0.5,
        "message": "Reading the EIT file",
        "error": None,
    }
    assert (second["seq"], second["status"], second["fraction"]) == (2, "done", 1.0)


def test_events_of_a_job_thread_arrive_in_order(client):
    hub = client.app.state.live
    with client.websocket_connect(ADDRESS, headers=OWN_ORIGIN) as connection:
        connection.receive_json()
        worker = threading.Thread(
            target=lambda: [hub.publish(_job(fraction=n / 50)) for n in range(50)]
        )
        worker.start()
        worker.join()

        numbers = [connection.receive_json()["seq"] for _ in range(50)]

    assert numbers == list(range(1, 51))


def test_late_tab_starts_after_the_last_event(client):
    hub = client.app.state.live
    hub.publish(_job())
    hub.publish(_job())
    with client.websocket_connect(ADDRESS, headers=OWN_ORIGIN) as connection:
        assert connection.receive_json() == {"type": "ready", "seq": 2}
        hub.publish(_job(status="done"))
        assert connection.receive_json()["seq"] == 3


def test_ping_gets_pong(client):
    with client.websocket_connect(ADDRESS, headers=OWN_ORIGIN) as connection:
        connection.receive_json()
        connection.send_json({"type": "ping"})

        assert connection.receive_json() == {"type": "pong"}


@pytest.mark.parametrize(
    "text", ['{"type": "stop"}', "not json", '{"type": "ping", "x": 1}']
)
def test_unknown_message_gets_an_error_and_the_connection_stays(client, text):
    with client.websocket_connect(ADDRESS, headers=OWN_ORIGIN) as connection:
        connection.receive_json()
        connection.send_text(text)
        answer = connection.receive_json()
        connection.send_json({"type": "ping"})

        assert connection.receive_json() == {"type": "pong"}

    assert answer["type"] == "error"
    assert answer["error"]["code"] == "invalid_message"


@pytest.mark.parametrize(
    ("address", "headers"),
    [
        ("/api/ws", OWN_ORIGIN),
        ("/api/ws?token=wrong", OWN_ORIGIN),
        (ADDRESS, {}),
        (ADDRESS, {"origin": "http://evil.example"}),
        (ADDRESS, {"origin": "http://testserver:5173"}),
    ],
    ids=["no key", "wrong key", "no origin", "other site", "other port"],
)
def test_connection_is_refused(client, address, headers):
    with (
        pytest.raises(WebSocketDisconnect) as refused,
        client.websocket_connect(address, headers=headers),
    ):
        pass

    assert refused.value.code == 1008


def test_events_without_a_tab_still_get_numbers():
    hub = LiveHub()

    assert [hub.publish(_job()).seq for _ in range(3)] == [1, 2, 3]


def test_full_queue_drops_new_events_and_the_tab_sees_the_gap():
    async def scenario():
        hub = LiveHub(queue_size=2)
        with hub.connection() as queue:
            for _ in range(3):
                hub.publish(_job())
            await asyncio.sleep(0)
            before = [queue.get_nowait() for _ in range(queue.qsize())]
            hub.publish(_job())
            await asyncio.sleep(0)
            after = queue.get_nowait()
        return before, after

    before, after = asyncio.run(scenario())

    assert [message.type for message in before] == ["ready", "job"]
    assert before[1].seq == 1
    assert after.seq == 4


def test_binary_message_gets_an_error_and_the_connection_stays(client):
    with client.websocket_connect(ADDRESS, headers=OWN_ORIGIN) as connection:
        connection.receive_json()
        connection.send_bytes(b'{"type": "ping"}')

        assert connection.receive_json()["error"]["code"] == "invalid_message"
        connection.send_json({"type": "ping"})
        assert connection.receive_json() == {"type": "pong"}


def test_two_tabs_get_each_event_and_a_closed_tab_is_removed(client):
    hub = client.app.state.live
    with client.websocket_connect(ADDRESS, headers=OWN_ORIGIN) as first:
        first.receive_json()
        with client.websocket_connect(ADDRESS, headers=OWN_ORIGIN) as second:
            second.receive_json()
            hub.publish(_job())

            assert first.receive_json()["seq"] == 1
            assert second.receive_json()["seq"] == 1

        hub.publish(_job())
        assert first.receive_json()["seq"] == 2

    assert hub._queues == {}


def test_connection_with_another_host_name_is_refused(client):
    with (
        pytest.raises(WebSocketDisconnect),
        client.websocket_connect(
            ADDRESS, headers={"host": "evil.example", "origin": "http://evil.example"}
        ),
    ):
        pass


def test_publish_after_the_service_stopped_does_not_fail():
    hub = LiveHub()

    async def open_and_keep_a_tab():
        hub.connection().__enter__()

    asyncio.run(open_and_keep_a_tab())

    assert hub.publish(_job()).seq == 1
