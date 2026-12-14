"""Local web interface of M3Resp.

``m3resp gui`` starts the M3Resp service from this package and opens the
interface in the web browser. The service listens on ``127.0.0.1`` only, so
the recordings stay on this computer.

The package needs the ``gui`` extra::

    pip install "m3resp[gui]"

The service calls the M3Resp engine (sessions, workflows, synchronization,
plot data) and sends the results to the browser as JSON.
"""
