"""Download the inputs since reset, including commands from the debug board."""

import json
from array import array
from io import BytesIO
from queue import SimpleQueue

import numpy as np


class ReplayDownload:
    # Keep memory bounded on long-running servers. Never silently truncate a replay.
    MAX_FRAMES = 500_000

    def __init__(self, gui, model, *, settings=None, mapping=None):
        self.model = model
        self.settings = settings
        self.mapping = mapping
        self.pending = SimpleQueue()
        self.button = gui.add_button("Download batch replay")
        self.info = gui.add_markdown("")
        self.reset()

        @self.button.on_click
        def download(event):
            if event.client is not None:
                self.pending.put(event.client)

    def reset(self):
        self.data = array("d")
        self.count = 0
        self.button.disabled = True
        self.info.content = "Replay starts with the first frame after reset."

    def record(self, now, values):
        if self.count >= self.MAX_FRAMES:
            if self.count == self.MAX_FRAMES:
                self.info.content = "Replay full. Reset to start a new replay."
                self.button.disabled = True
                self.data = array("d")
                self.count += 1
            return
        self.data.append(now)
        self.data.extend(values)
        self.count += 1
        if self.count == 1:
            self.button.disabled = False
            self.info.content = "Includes every frame since reset."

    def process(self, scene):
        payload = None
        while not self.pending.empty():
            client = self.pending.get_nowait()
            if not 0 < self.count <= self.MAX_FRAMES:
                continue
            if payload is None:
                payload = self._encode(scene)
            client.send_file_download("spirob-replay.json", payload, save_immediately=True)

    def _encode(self, scene):
        case = dict(version=1, model=self.model, scene=scene,
                    input="motors" if self.mapping is not None else "tendons")
        if self.settings is not None:
            case["settings"] = {
                k: self.settings[k] for k in ("motor", "mocap", "load_cell", "seed")
            }
        if self.mapping is not None:
            case["mapping"] = self.mapping

        # Viser needs one byte string. Limit temporary Python floats to one chunk.
        frames = np.frombuffer(self.data, dtype=np.float64).reshape(self.count, -1)
        output = BytesIO()
        output.write(json.dumps(case, allow_nan=False).encode()[:-1])
        output.write(b',"frames":[')
        chunk = 4096
        for start in range(0, self.count, chunk):
            if start:
                output.write(b",")
            rows = frames[start:start + chunk].tolist()
            output.write(json.dumps(rows, allow_nan=False, separators=(",", ":"))[1:-1].encode())
        output.write(b"]}")
        return output.getvalue()
