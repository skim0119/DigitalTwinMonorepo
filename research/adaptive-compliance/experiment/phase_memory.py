"""Rate-independent phase credit from ordered Loihi replies for physical laps."""

import base64
import numpy as np


class PhaseMemory:
    def __init__(self, cycles, state="zero"):
        if cycles not in (2, 3):
            raise ValueError("Unsupported block")
        self.cycles = cycles
        self.w = np.zeros((120, 6))
        if state != "zero":
            a = np.frombuffer(
                base64.b64decode(state, validate=True), dtype="<f4"
            ).reshape(120, 6)
            if not np.isfinite(a).all() or a.min() < 0 or a.max() > 120:
                raise ValueError("Invalid phase weights")
            self.w[:] = a
        self.current = np.zeros(6)
        self.phase_tick = -20
        self.commits = []
        self.last = np.full(6, -100)
        self.hit = -np.inf
        self.when = None
        self.trace = 0.0
        self.updates = 0

    def encode(self):
        return base64.b64encode(self.w.astype("<f4").tobytes()).decode("ascii")

    def advance(self, events):
        from adaptive_laps import CAP_RELEASE

        for tick, j in events:
            if tick != self.phase_tick + 20 or j != (tick // 20) % 120:
                raise RuntimeError("CPG sequence gap")
            self.phase_tick = tick
            weights = np.rint(self.w[j]).astype(int)
            self.current = weights * CAP_RELEASE / 120
            self.commits.append([tick, j, weights.tolist()])
            # The measurement tail does not constitute a new training lap.
            if tick < self.cycles * 2400:
                self.w[j] *= 0.80

    def observe(self, tick, stamp, phase, rise, cmd, bits):
        dt = 0.0 if self.when is None else stamp - self.when
        self.when = stamp
        self.trace = max(self.trace * np.exp(-dt / 3.0), float(np.clip(rise, 0, 1)))
        self.last[np.asarray(bits, bool)] = tick
        u = phase * 120 / (2 * np.pi)
        if not (
            u < self.cycles * 120
            and any(bits)
            and (tick - self.last < 2).sum() >= 2
            and stamp - self.hit >= 6
            and self.trace > 0
        ):
            return False
        self.hit = stamp
        # Local eligibility of recent phase cells, gated by a sensory
        # coincidence and a continuously decaying positive tension rise.
        excess = np.maximum(cmd - 0.1, 0)
        active = excess / max(0.15, excess.max())
        age = (u - np.arange(120)) % 120
        valid = (age <= 6) & (age <= u + 1e-6)
        credit = 48 * self.trace * np.exp(-age[valid, None] / 3) * active
        self.w[valid] = np.minimum(120, self.w[valid] + credit)
        self.updates += 1
        return True
