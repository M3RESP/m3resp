"""Events from the service to the open tabs, on the live connection (``/api/ws``).

Each open tab of the interface holds one live connection. The service sends
events on it, for example the progress of a long job. A long job runs in its
own thread and gives its events to :meth:`LiveHub.publish`. The hub numbers
the events from 1 and puts each event in the queue of every open tab. The
route in :mod:`m3resp.gui.routes.ws` sends the queue of one tab.
"""

from __future__ import annotations

import asyncio
import threading
from collections.abc import Iterator
from contextlib import contextmanager

from loguru import logger

from m3resp.gui.models import JobEvent, LiveMessage, LiveReady

QUEUE_SIZE = 1000
"""Messages that can wait for one tab. When the queue of a tab is full, new
events for that tab are dropped. The tab sees the gap in the event numbers and
reads the session again."""

LiveQueue = asyncio.Queue[LiveMessage]


class LiveHub:
    """Numbers the events of the service and gives them to the open tabs.

    :meth:`publish` is safe to call from any thread. A job thread never waits
    for a tab: the hub only plans the delivery in the event loop of each
    open tab.

    Args:
        queue_size (int): Messages that can wait for one tab.
    """

    def __init__(self, queue_size: int = QUEUE_SIZE) -> None:
        self._queue_size = queue_size
        self._lock = threading.Lock()
        self._last_seq = 0
        self._queues: dict[LiveQueue, asyncio.AbstractEventLoop] = {}
        self._full_queues: set[LiveQueue] = set()

    @contextmanager
    def connection(self) -> Iterator[LiveQueue]:
        """Add the queue of one tab for as long as the ``with`` block runs.

        Call it in the event loop of the service. The queue starts with a
        :class:`~m3resp.gui.models.LiveReady` message that holds the number of
        the last event. The queue then gets every later event, in order.

        Yields:
            LiveQueue: The messages for the tab.
        """

        queue: LiveQueue = asyncio.Queue(maxsize=self._queue_size)
        with self._lock:
            queue.put_nowait(LiveReady(seq=self._last_seq))
            self._queues[queue] = asyncio.get_running_loop()
        try:
            yield queue
        finally:
            with self._lock:
                del self._queues[queue]
            self._full_queues.discard(queue)

    def publish(self, event: JobEvent) -> JobEvent:
        """Give the next number to ``event`` and send it to every open tab.

        Args:
            event (JobEvent): The event. Its ``seq`` is replaced.

        Returns:
            JobEvent: The event with its number.
        """

        with self._lock:
            self._last_seq += 1
            numbered = event.model_copy(update={"seq": self._last_seq})
            for queue, loop in self._queues.items():
                try:
                    loop.call_soon_threadsafe(self._deliver, numbered, queue)
                except RuntimeError:
                    logger.warning(
                        "Live event {} was not sent: the service stops.", numbered.seq
                    )
        return numbered

    def _deliver(self, event: JobEvent, queue: LiveQueue) -> None:
        """Put ``event`` in ``queue``. Runs in the event loop of the queue.

        A full queue drops the event. The log tells it once, when the queue
        becomes full.
        """

        try:
            queue.put_nowait(event)
        except asyncio.QueueFull:
            if queue not in self._full_queues:
                self._full_queues.add(queue)
                logger.warning(
                    "A tab does not read its live events; events from {} on are dropped.",
                    event.seq,
                )
        else:
            self._full_queues.discard(queue)
