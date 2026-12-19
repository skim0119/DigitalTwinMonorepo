"""Physical tension adapter for an ordered 6-bit dual-LIF stream.

No hardware entry point. Pass this to adaptive_laps.run with a ready transport
and the qualified 40 s ring. The transport owns the network and must expose
the nonblocking request and response queues used by TeachingLink. It must
forward live frames immediately, with no teaching reserve or synthetic spikes.
"""

from collections import deque
import queue
import numpy as np

from adaptive_laps import Adaptive, CAP_RELEASE, PRELOAD
from timed_reflex import CFG


class PhysicalAsync(Adaptive):
    """Fixed gains, no plasticity. An expired response cannot initiate relief."""

    block = 1
    max_age = 0.100
    deadline = 0.350
    decay = 0.380

    def __init__(self, link, ring, *, rigid_tip):
        if ring.hz != 60 or ring.i != -1:
            raise ValueError("Need fresh physical 40 s CPG")
        super().__init__(link, learning=False)
        self.prepared_ring = ring
        self.rigid_tip = rigid_tip
        self.link = link
        self.history = deque()
        self.loads = deque(maxlen=11)
        self.last_spike = np.full(6, -1000)
        self.sent = 0
        self.started = self.last_update = self.fresh_source = None

    def step(self, now, loads, cmd, theta, gain):
        if self.fault:
            return self.stop(self.fault)
        if self.started is None:
            self.started = now
        previous = self.last_update
        dt = 0.05 if previous is None else now - previous
        if not 0 < dt <= 0.2:
            return self.stop("Invalid sensory interval")
        self.last_update = now
        if self.history and now - self.history[0][1] > self.deadline:
            return self.stop("Loihi reply timeout")
        if (
            now - (self.started if self.accepted is None else self.accepted)
            > self.deadline
        ):
            return self.stop("Loihi freshness timeout")

        replies = []
        event_phase = None
        bits_seen = np.zeros(6, dtype=int)
        while True:
            try:
                packet = self.link.responses.get_nowait()
            except queue.Empty:
                break
            if not self.history:
                return self.stop("Unsolicited reply")
            seq, stamp, phase, rise, issued = self.history.popleft()
            if not (
                isinstance(packet, list)
                and len(packet) == 3
                and type(packet[0]) is int
                and type(packet[1]) is int
                and packet[:2] == [seq, seq + 1]
                and isinstance(packet[2], list)
                and len(packet[2]) == 6
                and all(type(v) is int and v in (0, 1) for v in packet[2])
            ):
                return self.stop("Loihi stream integrity fault")
            bits = packet[2]
            age = now - stamp
            fresh = 0 <= age <= self.max_age
            hit = False
            if fresh:
                self.accepted, self.fresh_source = now, stamp
                bits_seen |= bits
                self.last_spike[np.asarray(bits, bool)] = seq
                hit = self.memory.observe(seq, stamp, phase, rise, issued, bits)
                self.memory.pending.fill(0)
                if hit:
                    event_phase = phase
            replies.append(
                dict(
                    source=seq,
                    board=packet[1],
                    bits=bits,
                    age_s=age,
                    accepted=fresh,
                    event=hit,
                )
            )

        force = loads * 9.80665
        if self.sent == 0:
            self.pred = force.copy()
        else:
            self.pred += -np.expm1(-0.05 / CFG["host"]["lag"]) * (
                self.previous - self.pred
            )
        self.previous = cmd * 9.80665
        self.loads.append(float(force.sum()))
        residual = force - self.pred
        q = np.clip(np.rint(abs(residual) * 100).astype(int) - 28, 0, 32)
        codes = (
            q * (self.sent - self.last_spike > CFG["host"]["blank_ticks"])
        ).tolist()
        try:
            self.link.requests.put_nowait((self.sent, codes))
        except queue.Full:
            return self.stop("Loihi stream backlog")
        self.history.append(
            (self.sent, now, self.phase, self.loads[-1] - self.loads[0], cmd.copy())
        )
        self.sent += 1

        live = self.fresh_source is not None and now - self.fresh_source <= self.max_age
        desired = (
            self.memory.request(now, cmd)
            if live
            else self.release * np.exp(-dt / self.decay)
        )
        self.release += np.clip(desired - self.release, -0.003, 0.003)
        self.release = np.clip(self.release, 0, np.clip(cmd - PRELOAD, 0, CAP_RELEASE))
        return dict(
            request=self.sent - 1,
            drive=codes,
            residual_N=residual.tolist(),
            sensory=bits_seen.tolist(),
            replies=replies,
            status="accepted" if any(r["accepted"] for r in replies) else "waiting",
            event=event_phase is not None,
            event_phase_rad=event_phase,
            decaying=not live,
            pace=self.scale,
            clock_s=self.clock,
            commits=[],
            learned_kgf=[0.0] * 6,
            link_fault=None,
        )

    def stop(self, reason):
        self.fault = reason
        self.release.fill(0)
        return dict(status="disabled", link_fault=reason, event=False, replies=[])
