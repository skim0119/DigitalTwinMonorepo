"""Live capture-frame plots for the twin's Viser sidebar."""
from collections import deque

import numpy as np


class PosePlots:
    def __init__(self, gui, settings):
        self.names = tuple(settings["markers"])
        self.frame = settings["frame"]
        self.history = deque(maxlen=51)
        colors = ("#4285ed", "#e45756", "#32ab67", "#ad72de", "#ed9918")
        series = ({"label": "Time"},) + tuple(
            {"label": name, "stroke": colors[i % len(colors)], "width": 2}
            for i, name in enumerate(self.names)
        )
        titles = [f"Position {axis} (mm)" for axis in "XYZ"]
        titles.extend(f"Quaternion Q{axis}" for axis in "xyzw")
        with gui.add_folder("Marker poses"):
            self.status = gui.add_markdown("Waiting for motion capture")
            self.charts = [
                gui.add_uplot(
                    tuple(np.zeros(1) for _ in series), title=f"{title} vs time (s)",
                    series=series, scales={"x": {"time": False}}, height=200,
                    visible=False,
                )
                for title in titles
            ]

    def update(self, now, poses):
        if self.history and now < self.history[-1][0]:
            self.history.clear()
        if self.history and now == self.history[-1][0]:
            self.history.pop()
        sample = np.full((len(self.names), 7), np.nan)
        missing = []
        for i, name in enumerate(self.names):
            if name in poses:
                sample[i] = poses[name]
            else:
                missing.append(name)
        sample[:, :3] *= 1000
        self.history.append((now, sample))
        while self.history[0][0] < now - 5.0 - 1e-9:
            self.history.popleft()

        status = f"Capture frame: **{self.frame}**"
        if missing:
            status += " · Missing: " + ", ".join(missing)
        self.status.content = status
        times, samples = zip(*self.history)
        times = np.asarray(times)
        # Keep the same time axis for every trace, leaving gaps for lost markers.
        values = np.asarray(samples).transpose(2, 1, 0).copy()
        for chart, component in zip(self.charts, values):
            chart.visible = bool(np.isfinite(component).any())
            if chart.visible:
                chart.data = (times, *component)
