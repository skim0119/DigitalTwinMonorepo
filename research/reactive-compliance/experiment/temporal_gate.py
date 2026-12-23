"""Causal pooled sensory LIF for local SpiRob trials, one tick per gauge update."""

class TemporalGate:
    def __init__(self, decay, threshold, warmup=40, lockout=120):
        if not (0 < decay < 4096 and threshold > 0 and warmup >= 0 and lockout >= 120):
            raise ValueError("Invalid gate settings")
        self.decay, self.threshold = decay, threshold
        self.warmup, self.lockout = warmup, lockout
        self.voltage = self.tick = self.ready = self.pre_reset = 0

    def step(self, spikes):
        i = self.tick
        self.tick += 1
        if i < max(self.warmup, self.ready):
            self.pre_reset = self.voltage = 0
            return False
        self.pre_reset = self.voltage * self.decay // 4096 + 1024 * int(sum(spikes))
        hit = self.pre_reset >= self.threshold
        self.voltage = 0 if hit else self.pre_reset
        if hit:
            self.ready = i + self.lockout
        return hit
