"""One measured tick at a time. No motor API. Output = proposed reduction in kgf."""

import numpy as np
import json
from pathlib import Path

CFG = json.loads(Path(__file__).with_name("timed_reflex.json").read_text())


class Candidate:
    def __init__(self, *, dual=False, temporal=None):
        self.gate = None
        if temporal is not None:
            if not dual:
                raise ValueError("Pooled gate needs dual sensory cells")
            from temporal_gate import TemporalGate
            self.gate = TemporalGate(**temporal)
        self.dual = dual
        self.deadband_cn = 28
        self.dendrite = np.zeros(6, dtype=int)
        self.p = CFG["host"]
        self.n = 0
        self.v = np.zeros(6, dtype=int)
        self.last = np.full(6, -1000)
        self.sums = []
        self.weights = np.zeros(6)
        self.rise_until = -np.inf
        self.event = -1000

    def step(self, load_N, command_N, send=None, *, now=None, memory_s=0., prediction=None):
        p = self.p
        i = self.n
        load_N = np.asarray(load_N, float)
        command_N = np.asarray(command_N, float)
        if (
            load_N.shape != (6,)
            or command_N.shape != (6,)
            or not np.isfinite([load_N, command_N]).all()
        ):
            raise ValueError("Invalid telemetry")
        if not i:
            self.pred = load_N.copy()
        else:
            self.pred += (-np.expm1(-p["dt"] / p["lag"])) * (self.previous - self.pred)
        self.previous = command_N.copy()
        x = np.maximum(abs(load_N - self.pred) - p["deadband_N"], 0) * (
            i - self.last > p["blank_ticks"]
        )
        dr = np.clip(np.rint(x * p["counts_per_N"]), 0, 4095).astype(int)
        if self.dual:
            if send is not None:
                raise ValueError("Dual requires a voltage ADD join, not recurrent_lif")
            # One non-spiking dendrite per soma. Use integer cN input on both
            # branches. The dendrite keeps integrating across somatic resets.
            innovation = load_N - self.pred
            if prediction is not None:
                innovation -= prediction
            counts = np.rint(abs(innovation) * 100).astype(int)
            dr = np.clip(counts - self.deadband_cn, 0, 32) * (i - self.last > p["blank_ticks"])
            self.dendrite = self.dendrite * 3072 // 4096 + 32 * dr
            self.v = self.v * 512 // 4096 + 144 * dr + self.dendrite
            fired = self.v > 2048
            self.v[fired] = 0
        elif send is None:
            self.v = (4096 - CFG["parameters"]["voltage_decay"]) * self.v // 4096 + dr
            fired = self.v > 2048
            self.v[fired] = 0
        else:
            raw = np.asarray(send(dr))
            if raw.shape != (6,) or not np.isin(raw, [0, 1]).all():
                raise ValueError("Invalid spikes")
            fired = raw.astype(bool)
        self.last[fired] = i
        self.sums.append(load_N.sum())
        if len(self.sums) > 11:
            self.sums.pop(0)
        rising = self.sums[-1] - self.sums[0] >= p["rise_N"]
        if memory_s:
            if rising:
                self.rise_until = now + memory_s
            rising = now <= self.rise_until
        hit = bool(
            fired.any()
            and (i - self.last < p["window_ticks"]).sum() >= p["quorum"]
            and rising
            and i - self.event >= p["lockout_ticks"]
        )
        if self.gate is not None:
            hit = self.gate.step(fired)
        if hit:
            self.event = i
            # A slack tendon can spike. Weight by available commanded tension instead.
            excess = np.maximum(command_N / 9.80665 - 0.1, 0)
            self.weights = excess / max(excess.max(), 0.15)
        age = (i - self.event) * p["dt"]
        envelope = max(0, min(1, age / 0.4, (4.0 - age) / 1.5))
        self.n += 1
        return (
            dr,
            fired,
            hit,
            np.minimum(
                np.maximum(command_N / 9.80665 - 0.1, 0), 0.15 * self.weights * envelope
            ),
        )


class TimedReflex:
    """Run one causal sensory update per fresh gauge sample at most every 50 ms."""

    def __init__(self, amplitude=0.15, *, dual=False, rise_N=None, memory_s=0., early_reflex=False, temporal=None):
        self.temporal = temporal
        if early_reflex and (not dual or memory_s != 3.5):
            raise ValueError("Early reflex requires dual LIF with 3.5 s memory")
        self.deadband_cn = 18 if early_reflex else 28
        if not early_reflex and memory_s not in (0., 2.5):
            raise ValueError("Unsupported memory")
        self.memory_s = memory_s
        self.dual = dual
        if not 0 <= amplitude <= 0.15:
            raise ValueError("Release exceeds pilot envelope")
        self.amplitude = amplitude
        self.rise_N = rise_N
        self.net = self.new_candidate()
        self.release = np.zeros(6)
        self.last = None

    def new_candidate(self):
        candidate = Candidate(dual=self.dual, temporal=self.temporal)
        candidate.deadband_cn = self.deadband_cn
        if self.rise_N is not None:
            if not self.dual or not 1.0 <= self.rise_N <= 3.5:
                raise ValueError("Invalid dual reflex rise threshold")
            candidate.p = dict(candidate.p, rise_N=self.rise_N)
        return candidate

    def step(self, now, loads, cmd, theta, gain, prediction=None):
        if self.last is not None and now - self.last > 0.2:
            self.net = self.new_candidate()
        self.last = now
        drive, spikes, event, request = self.net.step(
            loads * 9.80665, cmd * 9.80665, now=now, memory_s=self.memory_s, prediction=prediction)
        self.release = request * (self.amplitude / 0.15)
        return dict(
            **(dict(dendrite=self.net.dendrite.tolist(), soma=self.net.v.tolist())
               if self.dual else {}),
            **(dict(gate_voltage=self.net.gate.pre_reset, gate_tick=self.net.gate.tick-1)
               if self.net.gate is not None else {}),
            sensory=spikes.astype(int).tolist(),
            event=event,
            drive=drive.tolist(),
            residual_N=(loads * 9.80665 - self.net.pred).tolist(),
        )
