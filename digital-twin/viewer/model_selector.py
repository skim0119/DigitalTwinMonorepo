"""Session-only force model selection. Rebuild on the simulation thread."""
import logging
from pathlib import Path
from queue import SimpleQueue

from spirob.paths import CONFIGS


PRESETS = {
    "Linear elastic · fast": CONFIGS / "digital-twin.json",
    "Linear elastic · 64 substeps": CONFIGS / "default.json",
    "Maxwell": CONFIGS / "maxwell.json",
    "Fractional": CONFIGS / "fractional.json",
    "Maxwell + plasticity": CONFIGS / "newton-plastic.json",
    "Arm v2 · needs refit": CONFIGS / "fitted/arm-v2-120826.json",
}


class ModelSelector:
    def __init__(self, gui, config):
        path = Path(config).resolve()
        self.options = dict(PRESETS)
        self.active = next((name for name, preset in PRESETS.items() if preset == path),
                           f"Startup · {path.name}")
        self.options[self.active] = path
        self.pending = SimpleQueue()
        self.error = ""
        self.previous = self.active
        self.switching = None
        with gui.add_folder("Arm model", order=-1):
            self.choice = gui.add_dropdown("Model", tuple(self.options), initial_value=self.active)
            self.apply = gui.add_button("Switch & reset", disabled=True)
            self.status = gui.add_markdown(f"Active: **{self.active}**")

        @self.apply.on_click
        def request(_):
            self.pending.put(self.choice.value)

    def process(self, blocked, rebuild):
        if self.previous != self.choice.value:
            self.previous = self.choice.value
            self.error = ""
        while not self.pending.empty():
            name = self.pending.get_nowait()
            if not blocked and not self.switching and name == self.choice.value and name != self.active:
                self.switching = name
                self.choice.disabled = self.apply.disabled = True
                self.status.content = "Stopping experiments and controls…"
        if self.switching:
            try:
                # Keep ticking the simulation while workers finish and close recordings.
                if rebuild(self.options[self.switching]) is False:
                    return
            except Exception as exc:
                logging.exception("Model switch failed")
                self.error = f"Switch failed: {exc}"
            else:
                self.active = self.switching
                self.error = ""
            self.switching = None
            self.choice.disabled = False
        changed = self.choice.value != self.active
        self.apply.disabled = bool(blocked) or not changed
        hint = blocked or self.error or "Stops all trials and controls, clears replay and keeps the scene."
        message = f"Active: **{self.active}**" + (f"  \n{hint}" if changed else "")
        if self.status.content != message:
            self.status.content = message
