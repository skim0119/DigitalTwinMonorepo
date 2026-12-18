import base64
import unittest
import numpy as np
from spiking_motion import Ring, Motor, RATE, PRELOAD, CAP
from progress_circle import ProgressFeedback


class SpikingTest(unittest.TestCase):
    def test_radial_trial_changes_only_orbit_normal_gain(self):
        for circling in (False, True):
            drives = []
            for trial in (False, True):
                m = Motor(np.eye(3, 6)*15, damped=True, radial_trial=trial)
                m.circling = circling
                u = np.full(6, .4)
                z = m.force_command(np.zeros(3), u, .11, np.array([10.,5.,0.]),
                                    np.zeros(3), np.array([1.,0.,0.]), .1, np.zeros(2))
                self.assertLessEqual(max(abs(z-u)), .11*(.24+RATE/1024))
                drives.append(np.array(m.log['drive_mm_s']))
            np.testing.assert_allclose(drives[1]-drives[0], [2.4 if circling else 0.,0.,0.])

    def test_static_trim_does_not_drive_lap(self):
        control = Motor(np.eye(3, 6)*10, damped=True)
        zero = np.zeros(3)
        cmd = np.full(6, .35)
        for _ in range(26):
            control.force_command(zero, cmd, .11, np.array([50.,-50.,0.]),
                                  zero, zero, 0., np.zeros(2))
        np.testing.assert_allclose(control.start_trim, [12., -12.])
        control.circling = True
        control.force_command(zero, cmd, .11, zero, zero, zero, 0., np.zeros(2))
        np.testing.assert_allclose(control.log['drive_mm_s'], zero)

    def test_faster_pair(self):
        ring = Ring(32)
        events = []
        for tick in range(4801):
            phase, spikes = ring.reference((tick+.001)/75, cycles=2)
            self.assertAlmostEqual(phase, tick*np.pi/1200, delta=.0001)
            events.extend(spikes)
        self.assertEqual(events, [[20*i, i%120] for i in range(240)])

    def test_lap(self):
        r = Ring()
        values = [r.reference((i + 0.001) / 60) for i in range(2401)]
        phases = np.array([v[0] for v in values])
        self.assertTrue((np.diff(phases) > 0).all())
        np.testing.assert_allclose(phases, np.linspace(0, 2 * np.pi, 2401), atol=0.0001)
        self.assertEqual(
            [e for v in values for e in v[1]], [[20 * i, i] for i in range(120)]
        )
        self.assertEqual(r.reference(42.0), (2 * np.pi, []))

    def test_dropped_wave(self):
        r = Ring()
        r.last[:] = 0
        with self.assertRaises(RuntimeError):
            r.reference(1.0)

    def test_spiking_actuation(self):
        rng = np.random.default_rng(43)
        gain = rng.normal(size=(3, 6)) * 40
        control = Motor(gain)
        analog = ProgressFeedback(gain)
        for i in range(120):
            xyz = rng.normal(size=3) * 2
            cmd = rng.uniform(PRELOAD, CAP, 6)
            args = (
                xyz,
                cmd,
                0.11,
                10 * xyz,
                np.array([55.0, 0.0, 0.0]),
                np.array([0.0, -1.0, 0.0]),
                np.pi / 20,
                np.zeros(2),
            )
            target = control.force_command(*args)
            for kind, n in [("motor", 6), ("cart", 3)]:
                event = control.log[kind]
                packed = np.frombuffer(base64.b64decode(event["bits"]), np.uint8)
                raster = np.unpackbits(packed, bitorder="little").reshape(
                    16, 2, n, 256 if kind == "cart" else 64
                )
                np.testing.assert_array_equal(event["count"], raster.sum((0, 3)))
            a, b = np.array(control.log["motor"]["count"])
            actual = np.clip(cmd + 0.11 * RATE * (a - b) / 1024, PRELOAD, CAP)
            np.testing.assert_allclose(target, actual)
            self.assertLessEqual(np.max(abs(cmd - target)), 0.11 * RATE + 1e-9)
            np.testing.assert_allclose(analog.force_command(*args), target, atol=0.006)

    def test_damped_motor(self):
        gain = np.eye(3, 6) * 15
        control = Motor(gain, damped=True)
        zero = np.zeros(3)
        cmd = np.full(6, PRELOAD)
        for _ in range(40):
            prev = cmd
            cmd = control.force_command(zero, prev, .11, np.array([80.,0.,0.]),
                                        zero, zero, 0., np.zeros(2))
            self.assertLessEqual(np.max(abs(cmd-prev)), .11*(.24 + RATE/1024))
            self.assertTrue(np.all((cmd >= PRELOAD) & (cmd <= .95)))
        self.assertAlmostEqual(cmd[0], .95, places=3)
        cmd = control.force_command(zero, cmd, .11, zero, zero, zero, 0., np.zeros(2))
        self.assertLess(cmd[0], .95)

    def test_motion_depends_on_motor_spikes(self):
        control = Motor(np.eye(3, 6) * 50)
        zero = np.zeros(3)
        cmd = np.full(6, 0.3)
        args = (
            zero,
            cmd,
            0.1,
            np.array([15.0, 0.0, 0.0]),
            zero,
            zero,
            0.0,
            np.zeros(2),
        )
        self.assertGreater(control.force_command(*args)[0], 0.3)
        control.tendons.decode = lambda rate: (np.zeros(6), {})
        np.testing.assert_array_equal(control.force_command(*args), cmd)


class PairTest(unittest.TestCase):
    def test_rise_is_per_trial_and_survives_tick_gap(self):
        from timed_reflex import TimedReflex
        net = TimedReflex(dual=True, rise_N=1.25)
        for now in (1., 1.4):
            net.step(now, np.full(6, .3), np.full(6, .3), 0., None)
            self.assertEqual(net.net.p['rise_N'], 1.25)
        self.assertEqual(TimedReflex(dual=True).net.p['rise_N'], 3.5)

    def test_closed_loop_routing(self):
        from unittest.mock import patch
        import paced

        class Rig:
            stamp = 0
            base_quat = [0, 0, 0, 1]
            limit = 2.05

            def __init__(self):
                self.rows = []
                self.controller = self
                self.pose = np.array([0.0, -55.0, -258.6])
                self.targets = np.full(6, 0.1)

            def ready(self):
                return True

            def spin(self, dt):
                self.stamp += 1

            def log(self, row):
                self.rows.append(row)
                if row["kind"] == "sample":
                    self.pose[:2] = row["reference_xy"]

            def refresh_command(self):
                pass

            def pid_status(self):
                perturbation = 0.18 if 520 <= self.stamp < 536 else 0.0
                return [(q + perturbation,) for q in self.targets]

        angles = np.arange(6) * np.pi / 3
        gain = np.array([np.sin(angles), np.cos(angles), np.zeros(6)]) * 18
        cases = [(True, False, 1), (True, False, 2), (False, False, 2), (True, True, 2), (False, True, 2)]
        for enable, oval, repeat, early in [
            *((on, oval, n, False) for on, oval, n in cases),
            (True, False, 1, True), (False, False, 1, True),
        ]:
            rig = Rig()
            with patch.object(
                paced.time, "monotonic", side_effect=lambda: rig.stamp * 0.025
            ):
                paced.cycle(
                    rig,
                    gain,
                    1,
                    enabled=enable, oval=oval, repeat=repeat, memory=repeat == 2 or early,
                    radial_trial=early, early_reflex=early,
                    prepared_ring=Ring(40) if early else None,
                    period55=32 if repeat==2 and not oval else 40,
                    dual=True,
                    spiking_motion=True,
                )
            self.assertEqual(rig.rows[-1]["kind"], "complete")
            samples = [r for r in rig.rows if r["kind"] == "sample"]
            self.assertEqual(sum(len(r["cpg_events"]) for r in samples), 120 * repeat)
            self.assertEqual(samples[-1]['laps'], repeat)
            xy = np.array([r['reference_xy'] for r in samples if r['acquired']])
            np.testing.assert_allclose(xy.max(0), [55, 40 if oval else 55], atol=.01)
            self.assertTrue(any(r["motor_update"] for r in samples))
            self.assertTrue(any(r["neural"] and r["neural"]["event"] for r in samples))
            self.assertEqual(any(any(r["requested_release"]) for r in samples), enable)
            np.testing.assert_allclose(samples[-1]["command"], 0.1)


class SparseRingTest(unittest.TestCase):
    def test_dense_integer_recurrence(self):
        ring = Ring()
        current = np.zeros(120, dtype=np.int32)
        voltage = current.copy()
        spikes = current.copy()
        spikes[0] = 1
        for i in range(4800):
            self.assertEqual(ring.tick(), int(spikes.argmax()) if spikes.any() else None)
            current = current * 63 // 64 + 1024 * np.roll(spikes, 1)
            voltage = voltage * 31 // 32 + current
            spikes = voltage >= 12850
            current[spikes] = voltage[spikes] = 0
            np.testing.assert_array_equal(ring.last, spikes)

    def test_extra_wave(self):
        ring = Ring()
        ring.tick()
        ring.last[10] = True
        with self.assertRaisesRegex(RuntimeError, "Multiple waves"):
            ring.tick()
