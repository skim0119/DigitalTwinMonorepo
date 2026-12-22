"""Latest arm poses for the board's read-only sidebar."""

import logging
import threading
import time


class Posture:
    def __init__(self):
        self.lock = threading.Lock()
        self.latest = {}
        self.requested_until = 0
        self.unavailable = False

    def receive(self, now, _stamp, _frame, name, values):
        if name.startswith("arm_"):
            with self.lock:
                self.latest[name] = (now, values)

    def snapshot(self):
        self.requested_until = time.monotonic() + 10
        cutoff = time.monotonic() - 2
        with self.lock:
            self.latest = {name: sample for name, sample in self.latest.items() if sample[0] >= cutoff}
            return {"unavailable": self.unavailable,
                    "poses": {name: values for name, (_, values) in sorted(self.latest.items())}}

    def listen(self, stop):
        try:
            from experiment_runner.mocap import receive_poses
            receive_poses(self.receive, stop, threading.Event(),
                          active=lambda: time.monotonic() < self.requested_until)
        except Exception:
            logging.exception("Debug board pose subscription unavailable")
            with self.lock:
                self.unavailable = True
