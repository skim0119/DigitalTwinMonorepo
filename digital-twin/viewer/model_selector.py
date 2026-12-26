"""Session-only force model selection. Rebuild on the simulation thread."""
import logging
from datetime import date
from pathlib import Path
from queue import SimpleQueue

from spirob.config import load_config
from spirob.paths import CONFIGS


PRESETS = {
    "Linear elastic · fast": CONFIGS / "digital-twin.json",
    "Linear elastic · 64 substeps": CONFIGS / "default.json",
    "Maxwell": CONFIGS / "maxwell.json",
    "Fractional": CONFIGS / "fractional.json",
    "Maxwell + plasticity": CONFIGS / "newton-plastic.json",
    "Arm v2": CONFIGS / "fitted/arm-v2-120826.json",
}


def fit_label(fit):
    if fit.get("status") == "initialization_only_requires_refit":
        return "Refit needed"
    if fit.get("status") not in ("newton_fit", "vfp_fit"):
        return "No fit"
    try:
        return date.fromisoformat(fit.get("fitted_on")).isoformat()
    except (TypeError, ValueError):
        return "Undated fit"


class ModelSelector:
    def __init__(self, gui, config):
        path = Path(config).resolve()
        from solvers.vfp import COEFFICIENTS

        presets = dict(PRESETS)
        if COEFFICIENTS.is_file():
            presets["VFP · Newton contact (experimental)"] = CONFIGS / "newton-vfp.json"
            presets["VFP · free space only"] = CONFIGS / "vfp.json"
        if path not in presets.values():
            presets[f"Startup · {path.name}"] = path
        self.options = {}
        for name, preset in presets.items():
            try:
                status = fit_label(load_config(preset)["fit"])
            except (OSError, ValueError):
                status = "Unavailable"
            label = f"{name} — {status}"
            self.options[label] = preset
            if preset == path:
                self.active = label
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
        if self.options[self.active].name == "vfp.json":
            message += "  \nScene objects are visual only. Contact is off."
        if self.status.content != message:
            self.status.content = message
