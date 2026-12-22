"""Capture read-only GPIO snapshots independently of the motor loop."""
import json
import logging
import math
import os
import threading
import time

from websockets.sync.client import connect

AUX_FIELDS = ("aux_raw", "aux_kg", "aux_received_s")
EMPTY = (None, None, None)


class Auxiliary:
    def __init__(self):
        self.stop = threading.Event()
        self.samples = []
        self.worker = threading.Thread(target=self.capture, name="aux-loadcell", daemon=True)

    def capture(self):
        port = os.environ.get("SPIROB_MONITOR_PORT", "5050")
        while not self.stop.is_set():
            try:
                with connect(f"ws://127.0.0.1:{port}", open_timeout=0.5, close_timeout=0.2) as socket:
                    while not self.stop.is_set():
                        message = socket.recv(timeout=0.25)
                        received = time.monotonic()
                        reading = json.loads(message).get("aux_loadcell")
                        self.samples.append((received, reading))
            except Exception as error:
                self.samples.append((time.monotonic(), None))
                if not self.stop.is_set():
                    logging.warning("Auxiliary load cell unavailable: %s", error)
                    self.stop.wait(1)

    def close(self):
        self.stop.set()
        if self.worker.ident is not None:
            self.worker.join(timeout=1)

    def aligned(self, start, rows):
        samples = iter(self.samples)
        upcoming = next(samples, None)
        latest = None
        for row in rows:
            now = start + row[0]
            while upcoming and upcoming[0] <= now:
                latest = upcoming
                upcoming = next(samples, None)
            values = EMPTY
            if latest and now - latest[0] <= 0.25:
                stamp, reading = latest
                if (isinstance(reading, dict) and type(reading.get("raw")) is int
                        and type(reading.get("kg")) in (int, float) and math.isfinite(reading["kg"])):
                    values = (reading["raw"], reading["kg"], stamp - start)
            yield (*row, *values)
