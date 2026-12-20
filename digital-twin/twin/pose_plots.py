"""Live capture-frame plots for the twin's Viser sidebar."""
from collections import deque

import numpy as np


class PosePlots:
    def __init__(self, gui, settings):
        names = tuple(settings["markers"])
        self.history = deque(maxlen=51)
        colors = ("#e45756", "#32ab67", "#4285ed", "#ad72de")

        def chart(title, labels):
            series = ({"label": "Time"},) + tuple(
                {"label": label, "stroke": color, "width": 2}
                for label, color in zip(labels, colors)
            )
            return gui.add_uplot(
                tuple(np.zeros(1) for _ in series), title=title,
                series=series, scales={"x": {"time": False}}, height=200,
                visible=False,
            )

        with gui.add_folder("Marker poses"):
            self.marker = gui.add_dropdown(
                "Marker", names, initial_value="arm_tip" if "arm_tip" in names else names[0]
            )
            self.status = gui.add_markdown("Waiting for motion capture")
            self.frame = settings["frame"]
            self.position = chart("Position (mm) vs time (s)", ("X", "Y", "Z"))
            self.orientation = chart("Quaternion vs time (s)", ("Qx", "Qy", "Qz", "Qw"))

    def update(self, now, poses):
        if self.history and now < self.history[-1][0]:
            self.history.clear()
        if not self.history or now > self.history[-1][0]:
            self.history.append((now, poses))
        while self.history[0][0] < now - 5.0 - 1e-9:
            self.history.popleft()

        name = self.marker.value
        samples = []
        for stamp, frame in reversed(self.history):
            if name not in frame:
                break
            samples.append((stamp, *frame[name]))
        self.position.visible = self.orientation.visible = bool(samples)
        self.status.content = f"Capture frame: **{self.frame}**" if samples else "Marker not tracked"
        if samples:
            t, x, y, z, qx, qy, qz, qw = np.asarray(samples[::-1]).T
            self.position.data = (t, x * 1000, y * 1000, z * 1000)
            self.orientation.data = (t, qx, qy, qz, qw)
