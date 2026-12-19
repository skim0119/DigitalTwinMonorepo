import json
import queue
import unittest
from unittest.mock import patch
import numpy as np
from adaptive_laps import Adaptive, Memory, Teacher
from lap_metrics import metrics
from paced import cycle


class VirtualRig:
    """Ideal position playback with synthetic load pulses and integer chip."""

    def __init__(self, offline=False):
        self.requests = queue.Queue(1)
        self.responses = queue.Queue(1)
        self.offline = offline
        self.d = np.zeros(6, int)
        self.v = self.d.copy()
        self.stamp = 0
        self.base_quat = [0.0, 0.0, 0.0, 1.0]
        self.pose = np.array([0.0, -55.0, -270.0])
        self.limit = 2.0
        self.controller = self
        self.rows = []
        self.targets = np.full(6, 0.1)
        self.phase = 0

    def ready(self):
        return True

    def pid_status(self):
        loads = self.targets.copy()
        if 2 < self.phase % (2 * np.pi) < 2.1:
            loads[:3] += 0.19
        return loads[:, None]

    def spin(self, dt):
        self.stamp += int(dt * 1e9)
        if not self.offline and not self.requests.empty():
            seq, q = self.requests.get_nowait()
            q = np.array(q)
            self.d = 3 * self.d // 4 + 32 * q
            self.v = self.v // 8 + 144 * q + self.d
            fired = self.v > 2048
            self.v[fired] = 0
            self.responses.put_nowait([seq, seq + 1, fired.astype(int).tolist()])

    def refresh_command(self):
        pass

    def log(self, row):
        json.dumps(row, allow_nan=False)
        self.rows.append(row)
        if row["kind"] == "sample":
            self.pose[:2] = row["reference_xy"]
            self.phase = row["phase"]

    def exercise(self, learning=True, model=Adaptive):
        net = model(self, learning=learning)
        from spiking_motion import Ring
        net.prepared_ring = Ring(40)
        with patch("paced.time.monotonic", side_effect=lambda: self.stamp / 1e9):
            cycle(
                self,
                np.eye(3, 6) * 30,
                1,
                enabled=True,
                period55=40,
                dual=True,
                spiking_motion=True,
                repeat=3,
                adaptive=net,
            )
        assert net.prepared_ring.i > 0
        return net


class TestLaps(unittest.TestCase):
    def test_gating_and_forgetting(self):
        m = Memory()
        cmd = np.full(6, 0.4)
        bits = [1, 1, 0, 0, 0, 0]
        m.advance([[0, 0]])
        self.assertFalse(m.observe(0, 0, 0.01, 0, cmd, bits))
        self.assertFalse(m.observe(1, 0.05, 0.02, 1.1, cmd, [0] * 6))
        self.assertTrue(m.observe(3, 0.15, 0.03, 0, cmd, bits))
        self.assertFalse(m.w.any())
        m.advance([[20 * j, j % 120] for j in range(1, 121)])
        w = m.w.copy()
        self.assertTrue(w.any())
        m.advance([[20 * j, j % 120] for j in range(121, 241)])
        np.testing.assert_array_equal(m.w, w // 2)

    def test_loss_unloads(self):
        rig = VirtualRig(offline=True)
        with self.assertRaisesRegex(RuntimeError, "Loihi stream lost"):
            rig.exercise()
        np.testing.assert_allclose(rig.targets, 0.1)
        self.assertIn("early_unload", [r["kind"] for r in rig.rows])

    def test_teacher(self):
        rig = VirtualRig()
        net = rig.exercise(model=Teacher)
        self.assertTrue(net.memory.w.any())
        self.assertEqual(len(metrics(rig.rows)), 3)
        rows = [r["neural"] for r in rig.rows if r.get("neural")]
        replies = [q for r in rows for q in r["teacher"]]
        self.assertGreaterEqual(len(replies), len(rows) - 1)
        self.assertTrue(all(q["bits"] == rows[q["source"]]["sensory"] for q in replies))
        self.assertTrue(any(q["event"] for q in replies))

    def test_late_teaching_no_reflex(self):
        rig = VirtualRig()
        net = Teacher(rig)
        load = np.full(6, 0.4)
        net.step(0, load, load, None, None)
        rig.requests.get_nowait()
        rig.responses.put_nowait([0, 1, [1, 1, 0, 0, 0, 0]])
        net.history[0] = (0, 0.0, 0.2, 1.2, load.copy())
        row = net.step(0.5, load, load, None, None)
        self.assertTrue(row["teacher"][0]["event"])
        self.assertTrue(net.memory.pending.any())
        self.assertFalse(net.release.any())
        net.step(2.1, load, load, None, None)
        self.assertTrue(net.fault)

    def test_protocol(self):
        for learning in [True, False]:
            rig = VirtualRig()
            net = rig.exercise(learning)
            self.assertEqual(net.memory.w.any(), learning)
            laps = metrics(rig.rows)
            self.assertEqual(len(laps), 3)
            self.assertTrue(all(39.9 < r["lap_s"] < 41.8 for r in laps))
            samples = [
                r for r in rig.rows if r["kind"] == "sample" and not r["unloading"]
            ]
            commands = np.array([r["command"] for r in samples])
            self.assertLessEqual(commands.max(), 0.95)
            self.assertGreaterEqual(commands.min(), 0.1)
            self.assertLessEqual(
                abs(np.diff(commands, axis=0)).max(), 0.24 * 0.025 + 1e-8
            )
            self.assertLessEqual(
                np.max([r["requested_release"] for r in samples]), 0.018
            )
            self.assertFalse(
                any(
                    any(r["neural"]["learned_kgf"])
                    for r in samples
                    if r["neural"] and r["laps"] == 0
                )
            )
            np.testing.assert_allclose(rig.targets, 0.1)
