import sys
import tempfile
import threading
import time
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for path in (ROOT / "digital-twin", ROOT / "debug-board", ROOT / "debug",
             ROOT / "numeric-rigidlink", ROOT / "experiment-runner", ROOT / "control_core/src"):
    sys.path.insert(0, str(path))

from twin.board import Board
from twin.control import Actuator, Shared
from twin.homing import pose_message
from homing import relative_pose


class FakeActuator:
    interval = 0.025

    def __init__(self):
        self.calibration = SimpleNamespace(max_force_kgf=15, max_step_rate=5000)
        self.supported = True
        self.owner = None
        self.positions = [0] * 6
        self.manual = None
        self.commands = []
        self.command_error = None

    def acquire(self, owner, **kwargs):
        if self.owner is not None:
            raise RuntimeError("Motors in use")
        self.owner = owner
        self.manual = kwargs.get("manual")

    def status(self):
        return [(0.0, n, 0.0) for n in self.positions]

    def command(self, owner, targets):
        assert owner == self.owner
        if self.command_error:
            raise RuntimeError(self.command_error)
        self.commands.append((time.monotonic(), list(targets)))

    def jog(self, owner, motor, direction, steps, rate, *, target=None):
        assert owner == self.owner
        if not direction:
            return None
        target = self.positions[motor] + direction * steps if target is None else target
        self.positions[motor] = target
        return target

    def home_ready(self, owner):
        return self.owner == owner

    def release(self, owner):
        if self.owner == owner:
            self.owner = None


class FakeMocap:
    def snapshot(self):
        return time.monotonic(), {
            "arm_base": [0, 0, 0, 0, 0, 0, 1],
            "arm_tip": [0, 0, -.25, 0, 0, 0, 1],
        }


class BoardTest(unittest.TestCase):
    def test_simulated_study_reserves_both_control_paths(self):
        pins = dict(max_force_kgf=2, max_step_rate=100, max_tightening_steps=10)
        actuator = Actuator(Shared(), pins, SimpleNamespace(port=5050))
        actuator.study = "Simulation study"
        with self.assertRaisesRegex(ValueError, "Exit the study"):
            actuator.validate(None)
        with self.assertRaisesRegex(RuntimeError, "Exit the study"):
            actuator.acquire("debug-board")
        self.assertIsNone(actuator.controller)

    def setUp(self):
        self.actuator = FakeActuator()
        self.shared = SimpleNamespace(lock=threading.RLock(), measured_kgf=np.zeros(6))
        self.board = Board(self.actuator, self.shared, FakeMocap(), "/tmp")
        self.addCleanup(self.board.close)

    @patch("twin.control._open_controller")
    def test_interactive_tools_disable_both_step_limits_and_playback_restores_them(self, open_controller):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        lock = patch("twin.control.HARDWARE_LOCK", Path(directory.name) / "lock")
        lock.start()
        self.addCleanup(lock.stop)
        pins = dict(max_force_kgf=2, max_step_rate=100, max_tightening_steps=10)
        shared = Shared()
        actuator = Actuator(shared, pins, SimpleNamespace(port=5050))
        self.board.actuator = actuator
        controller = open_controller.return_value
        controller.status.return_value = [(0, 0, 0)] * 6
        for tool in ("continuous", "pid", "jog"):
            with self.subTest(tool=tool):
                self.board.handle("start", {"tool": tool})
                self.assertIsNone(open_controller.call_args.args[1])
                self.assertEqual(open_controller.call_args.kwargs["max_tightening_steps"], 0)
                self.assertEqual(open_controller.call_args.kwargs["manual_motion"], tool == "jog")
                if tool == "jog":
                    controller.status.return_value = [(0, 12, 0), (0, -13, 0)] + [(0, 0, 0)] * 4
                self.board.handle("stop", {})

        actuator.acquire("experiment")
        self.addCleanup(actuator.finish)
        self.assertEqual(open_controller.call_args.args[1], [(-22, 0), (0, 23)] + [(-10, 10)] * 4)
        self.assertEqual(open_controller.call_args.kwargs["max_tightening_steps"], 10)

    def test_jog_preserves_relative_steps_and_stops(self):
        state = self.board.handle("start", {"tool": "jog"})
        self.assertTrue(self.actuator.manual)
        self.assertIn("homing", state["tools"])
        state = self.board.handle("control", {"session": state["session"], "motor": "2", "direction": "1"})
        self.assertEqual(state["telemetry"]["steps"][2], 104)
        with self.assertRaises(ValueError):
            self.board.handle("control", {"session": state["session"], "motor": "2", "direction": "2"})
        self.board.handle("stop", {})
        self.assertIsNone(self.actuator.owner)

    def test_slow_jog_renews_the_same_bounded_target(self):
        class SlowActuator(FakeActuator):
            def jog(self, owner, motor, direction, steps, rate, *, target=None):
                if not direction:
                    return None
                target = self.positions[motor] + direction * steps if target is None else target
                remaining = abs(target - self.positions[motor])
                self.positions[motor] += direction * min(30, remaining)
                return target
        slow = SlowActuator()
        slow.calibration.max_step_rate = 200
        board = Board(slow, self.shared, FakeMocap(), "/tmp")
        self.addCleanup(board.close)
        state = board.handle("start", {"tool": "jog"})
        board.handle("control", {"session": state["session"], "motor": "0", "direction": "1"})
        for _ in range(4):
            if board.jog_pending is not None:
                motor, direction, target, _ = board.jog_pending
                board.jog_pending = (motor, direction, target, 0)
            board.process()
        self.assertEqual(slow.positions[0], 104)
        self.assertIsNone(board.jog_pending)

    def test_continuous_refresh_and_decay_continue_without_simulation_frames(self):
        state = self.board.handle("start", {"tool": "continuous"})
        self.board.handle("control", {
            "session": state["session"], "motor": "0", "minimum": "0", "maximum": "1.5",
            "decay": "1", "levels": "1,-1,-1,-1,-1,-1",
        })
        # No process() calls: a stalled frame exceeds the controller's 350 ms lease.
        time.sleep(0.5)
        state = self.board.handle("status", {})
        self.assertTrue(state["running"])
        self.assertGreaterEqual(len(self.actuator.commands), 4)
        self.assertGreater(self.actuator.commands[0][1][0], self.actuator.commands[-1][1][0])
        self.assertTrue(all(b[0] - a[0] < 0.35 for a, b in zip(self.actuator.commands, self.actuator.commands[1:])))
        self.board.handle("stop", {})
        count = len(self.actuator.commands)
        time.sleep(0.05)
        self.assertEqual(len(self.actuator.commands), count)

    def test_refresh_fault_stops_session_and_reports_reason(self):
        self.board.handle("start", {"tool": "pid"})
        self.actuator.command_error = "sensor fault"
        deadline = time.monotonic() + 1
        while self.board.handle("status", {})["running"] and time.monotonic() < deadline:
            time.sleep(0.01)
        state = self.board.handle("status", {})
        self.assertFalse(state["running"])
        self.assertEqual(state["tool"], "pid")
        self.assertEqual(state["exit"], 1)
        self.assertEqual(state["result"], "sensor fault")
        self.assertIsNone(self.actuator.owner)

    def test_homing_completion_preserves_status_and_releases(self):
        def successful(actuator, mocap, cancel, runs):
            actuator.release("debug-board")
            return "homed", None
        with patch("twin.board.run_homing", side_effect=successful):
            self.board.handle("start", {"tool": "homing"})
            self.board.home_thread.join(timeout=2)
            self.board.process()
        state = self.board.handle("status", {})
        self.assertFalse(state["running"])
        self.assertEqual(state["exit"], 0)
        self.assertEqual(state["result"], "homed")
        self.assertIn("arm_tip", state["posture"]["poses"])
        self.assertIsNone(self.actuator.owner)

    def test_stop_interrupts_homing_and_releases_control(self):
        started = threading.Event()
        def waiting(actuator, mocap, cancel, runs):
            started.set()
            cancel.wait(2)
            actuator.release("debug-board")
            return "stopped", None
        with patch("twin.board.run_homing", side_effect=waiting):
            self.board.handle("start", {"tool": "homing"})
            self.assertTrue(started.wait(1))
            self.assertTrue(self.board.handle("stop", {})["stopping"])
            self.board.home_thread.join(timeout=2)
            self.board.process()
        state = self.board.handle("status", {})
        self.assertFalse(state["running"])
        self.assertEqual(state["result"], "stopped")
        self.assertIsNone(self.actuator.owner)

    def test_simulated_pose_uses_existing_homing_convention(self):
        _, poses = FakeMocap().snapshot()
        self.assertEqual(relative_pose(pose_message(poses), "z"), (0.0, 0.0, -250.0, 0.0, 0.0))


if __name__ == "__main__":
    unittest.main()
