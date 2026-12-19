"""Local motion circuit. The ring and motor spikes are in the live command path."""

import base64
import numpy as np
from scipy.optimize import lsq_linear
from mpc_path import CAP, PRELOAD, RATE


class Ring:
    """Integer SpikeRing from reactive-compliance/spiking.h, clocked at 60 or 75 ticks/s."""

    n = 120
    ticks = 2400

    def __init__(self, period=40):
        if period not in (32, 40):
            raise ValueError("Unsupported CPG period")
        self.hz = self.ticks // int(period)
        self.i = -1
        # A spike resets both state variables and excites only its successor.
        # Thus exactly one cell integrates between spikes. Keep scalar state
        # for that cell instead of allocating 120-wide temporaries per tick.
        self._integrating = None
        self._v = self._current = 0
        self.last = np.zeros(self.n, dtype=bool)
        self.last[0] = 1
        self.filters = [0j] * 4
        h = 1 + 63 * (1 - np.exp(-2j * np.pi / self.ticks))
        self.weights = (20 * h**4 * np.exp(2j * np.pi * np.arange(self.n) / self.n)).tolist()
        # Settle the synapses before starting. Calibrate the decoded origin at -Y.
        for _ in range(self.ticks):
            self.tick()
        self.tick()
        self.origin = self.filters[-1] / abs(self.filters[-1])
        # Restore the state immediately before cell zero fires.
        for _ in range(self.ticks - 1):
            self.tick()
        self.i = -1

    def tick(self):
        self.i += 1
        active = self.last.nonzero()[0]
        syn = 0j
        cell = None
        if active.size:
            if active.size != 1 or self._integrating is not None:
                raise RuntimeError("Multiple waves in CPG")
            cell = int(active[0])
            self.last[cell] = False
            syn = self.weights[cell]
            self._integrating = (cell + 1) % self.n
            self._current = 1024
        else:
            self._current = self._current * 63 // 64
        self._v = self._v * 31 // 32 + self._current
        if self._v >= 12850:
            self.last[self._integrating] = True
            self._integrating = None
            self._v = self._current = 0
        for k in range(4):
            self.filters[k] += (syn - self.filters[k]) / 64
            syn = self.filters[k]
        return cell

    def reference(self, elapsed, *, cycles=1):
        end = self.ticks * cycles
        stop = min(end, int(elapsed * self.hz))
        events = []
        while self.i < stop:
            cell = self.tick()
            if cell is not None and self.i < end:
                events.append([self.i, cell])
        z = self.filters[-1] / self.origin
        if not 0.98 < abs(z) < 1.02:
            raise RuntimeError("Invalid CPG readout")
        phase = float(np.angle(z) % (2 * np.pi)) if self.i else 0.0
        # Unwrap against the expected revolution while retaining the drift check.
        expected = self.i * 2 * np.pi / self.ticks
        phase += 2 * np.pi * round((expected - phase) / (2 * np.pi))
        if self.i == end:
            if abs(np.angle(z)) > 0.001:
                raise RuntimeError("CPG failed to close")
            phase = 2 * np.pi * cycles
        if abs(phase - self.i * 2 * np.pi / self.ticks) > 0.001:
            raise RuntimeError("CPG phase drift")
        return phase, events


class Population:
    """Opponent LIF pools. A control update runs 16 internal integration steps."""

    steps = 16
    leak = 0.99995

    def __init__(self, axes, scale, cells=64):
        self.cells = cells
        self.scale = scale
        self.v = np.tile((np.arange(self.cells) + 0.5) / self.cells, (2, axes, 1))

    def decode(self, drive):
        if not np.isfinite(drive).all():
            raise RuntimeError("Invalid motor drive")
        current = np.clip(np.stack((drive, -drive)) / self.scale, 0, 1)
        bits = np.empty((self.steps, *self.v.shape), bool)
        for fired in bits:
            self.v *= self.leak
            self.v += current[..., None]
            np.greater_equal(self.v, 1, out=fired)
            self.v -= fired
        counts = bits.sum(axis=(0, 3))
        value = (counts[0] - counts[1]) * self.scale / (self.cells * self.steps)
        return value, dict(
            count=counts.tolist(),
            bits=base64.b64encode(
                np.packbits(bits, bitorder="little").tobytes()
            ).decode("ascii"),
        )


class Motor:
    """Spiking Cartesian feedback, bounded tendon allocation, spiking rate readout."""

    def __init__(self, gain, *, damped=False, radial_trial=False):
        self.gain = gain
        self.orbit_kr = .32 if radial_trial else .08
        self.damped = damped
        self.circling = False
        self.start_trim = np.zeros(2)
        self.velocity = np.zeros(3)
        self.last_xyz = None
        self.cart = Population(3, 512.0, cells=256)
        self.tendons = Population(6, RATE)
        self.log = None

    def force_command(self, xyz, cmd, dt, error, tangent, normal, speed, pending_xy):
        corrected = error.copy()
        corrected[:2] -= pending_xy
        if self.last_xyz is not None:
            self.velocity += 0.3 * ((xyz - self.last_xyz) / dt - self.velocity)
        self.last_xyz = xyz.copy()
        kp, kr, ff, kd = (.42, .08, .80, .18) if self.damped else (2, 3, 2.4, 1.4)
        if self.damped and self.circling:
            # Follow the CPG velocity and damp rapid excursions after slip.
            kp, kr, ff, kd = .42, self.orbit_kr, 1.04, .52
        drive = (kp * corrected + kr * (normal @ corrected) * normal
                 + ff * speed * tangent - kd * self.velocity)
        if self.damped and not self.circling and speed == 0.:
            # Integrate only once the approach reference has stopped. The
            # trim is bounded and excluded from the subsequent orbit.
            self.start_trim = np.clip(self.start_trim + .12 * dt * error[:2], -12., 12.)
            self.start_trim[self.start_trim * error[:2] <= 0.] = 0.
            drive[:2] += self.start_trim
        velocity, cart = self.cart.decode(drive)
        # Use the same calibrated gain, regularization and actuator bounds as the pilot.
        w = np.array([1.0, 1.0, 0.12])
        matrix = np.vstack((w[:, None] * self.gain, 7 * np.eye(6)))
        rhs = np.r_[w * velocity, -0.08 * (cmd - PRELOAD)]
        limit, ceiling = RATE, CAP
        if self.damped:
            # Leak differential tension so errors cannot keep winding up
            # during the measured delay between motor and tip motion.
            bias = -.55 * (cmd - .35)
            if self.circling:
                # Reduce stored tension while the tip is impeded in both modes.
                bias = -.85 * (cmd - .39) - 2.5 * np.maximum(cmd - .72, 0.)
            rhs += matrix @ bias
            limit, ceiling = .24, .95
        bounds = (np.maximum(-limit, (PRELOAD - cmd) / dt),
                  np.minimum(limit, (ceiling - cmd) / dt))
        rate = lsq_linear(matrix, rhs, bounds=bounds).x
        decoded, motor = self.tendons.decode(rate)
        self.log = dict(
            error_mm=error.tolist(),
            drive_mm_s=drive.tolist(),
            cart=cart,
            velocity_mm_s=velocity.tolist(),
            input_kgf_s=rate.tolist(),
            motor=motor,
            rate_kgf_s=decoded.tolist(),
            dt_s=dt,
            previous_kgf=cmd.tolist(),
        )
        return np.clip(cmd + decoded * dt, PRELOAD, ceiling)
