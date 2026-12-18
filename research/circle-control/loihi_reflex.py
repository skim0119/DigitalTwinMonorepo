"""One outstanding chip query over private SSH stdio. Motor control never waits."""
import json
import io
import queue
import threading
import time

import numpy as np
from timed_reflex import CFG


def read_reply(stream):
    """Bound one newline-framed reply while preserving any queued replies."""
    line = stream.readline(256)
    if not line:
        raise EOFError("Loihi relay disconnected")
    if not line.endswith(b"\n"):
        raise ValueError("Truncated or oversize reply")
    return json.loads(line)


def exchange(seq, q, stream=None):
    payload = json.dumps([seq, q], separators=(",", ":"))
    print("LOIHI " + payload, flush=True)
    if stream is not None:
        return read_reply(stream)
    # The handshake precedes all pipelined requests.
    with io.open(0, "rb", closefd=False) as handshake:
        return read_reply(handshake)


class Link:
    def __init__(self):
        self.requests = queue.Queue(1)
        self.responses = queue.Queue(1)
        threading.Thread(target=self.worker, daemon=True).start()

    def worker(self):
        stream = io.open(0, "rb", closefd=False)
        while True:
            request = self.requests.get()
            try:
                result = exchange(*request, stream=stream)
            except Exception:
                result = None
            self.responses.put(result)


class LoihiReflex:
    """Use only chip spikes. Keep the release clock local even if replies stall."""

    def __init__(self, link):
        self.link = link
        self.p = CFG["host"]
        self.release = np.zeros(6)
        self.weights = np.zeros(6)
        self.last = np.full(6, -1000)
        self.i = self.seq = 0
        self.hit = -1000
        self.pending = None
        self.loads = []
        self.disabled = False
        self.last_board = 0
        self.when = None

    def step(self, now, loads, cmd, theta=None, gain=None):
        i, p = self.i, self.p
        load = loads * 9.80665
        if self.when is None:
            self.pred = load.copy()
        else:
            self.pred += (-np.expm1(-p["dt"] / p["lag"])) * (self.previous - self.pred)
        self.previous = cmd * 9.80665
        self.when = now
        self.loads = (self.loads + [float(load.sum())])[-11:]
        residual = load - self.pred
        fired = np.zeros(6, dtype=bool)
        event = False
        status = "idle"
        reply = board = age = request = codes = None
        if self.pending is not None and not self.disabled:
            reply, tick, sent, rise = self.pending
            age = now - sent
            try:
                packet = self.link.responses.get_nowait()
            except queue.Empty:
                status = "waiting"
                if age > .35:
                    self.disabled = True
            else:
                self.pending = None
                if not isinstance(packet, list) or len(packet) != 3 or packet[0] != reply:
                    self.disabled = True
                elif packet[1:] == [None, None]:
                    status = "rejected"
                else:
                    _, board, bits = packet
                    if (type(board) is not int or board != self.last_board + 1 or
                            not isinstance(bits, list) or len(bits) != 6 or
                            any(type(z) is not int or z not in (0, 1) for z in bits)):
                        self.disabled = True
                    else:
                        self.last_board = board
                        status = "late"
                        if 0 <= age <= .100:
                            status = "accepted"
                            fired = np.asarray(bits, dtype=bool)
                            self.last[fired] = tick
                            event = bool(fired.any() and
                                         (tick - self.last < p["window_ticks"]).sum() >= p["quorum"]
                                         and rise >= p["rise_N"] and i - self.hit >= p["lockout_ticks"])
        if self.disabled:
            status = "disabled"
        if self.pending is None and not self.disabled:
            q = np.clip(np.rint(100 * abs(residual)).astype(int) - 28, 0, 32)
            codes = (q * (i - self.last > p["blank_ticks"])).tolist()
            request = self.seq
            self.seq += 1
            self.pending = (request, i, now, self.loads[-1] - self.loads[0])
            self.link.requests.put_nowait((request, codes))
        if event:
            self.hit = i
            excess = np.maximum(cmd - .1, 0)
            self.weights = excess / max(excess.max(), .15)
        t = (i - self.hit) * p["dt"]
        envelope = max(0, min(1, t / .4, (4 - t) / 1.5))
        self.release = np.minimum(np.maximum(cmd - .1, 0), .15 * self.weights * envelope)
        self.i += 1
        return dict(sensory=fired.astype(int).tolist(), event=event, residual_N=residual.tolist(),
                    drive=codes, request=request, reply=reply, board=board, age_s=age, status=status)


def open_link():
    if exchange(-1, [0] * 6) != [-1, 0, [0] * 6]:
        raise RuntimeError("Loihi preflight failed")
    return Link()


if __name__ == '__main__':
    link = open_link()
    net = LoihiReflex(link)
    rows = []
    for k in range(115):
        load = np.full(6, .4)
        if k in (12, 13, 14, 15, 16, 17, 18):
            load[:3] += .18
        rows.append(net.step(time.monotonic(), load, np.full(6, .4)))
        time.sleep(.05)
    print("TEST", sum(r['status']=='accepted' for r in rows), sum(r['event'] for r in rows),
          sum(sum(r['sensory']) for r in rows), rows[-1]['status'])
    if net.disabled or not any(r['event'] for r in rows):
        raise SystemExit(1)
