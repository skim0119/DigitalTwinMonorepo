import fcntl
from pathlib import Path
from tempfile import TemporaryDirectory
import sys
import unittest
from unittest.mock import patch

from server import Board, command


class BoardTest(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "hardware.lock"
        lock = patch("server.HARDWARE_LOCK", self.path)
        lock.start()
        self.addCleanup(lock.stop)

    def test_active_experiment_blocks_launch(self):
        with self.path.open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            with self.assertRaisesRegex(RuntimeError, "Motors in use"):
                Board().action("start", {"tool": "pid"})

    def test_homing_child_reuses_board_lock(self):
        self.assertEqual(Path(command("homing")[-1]).name, "homing.py")
        probe = (
            "import fcntl, os, sys; "
            "assert sys.argv[1] == '--hardware-lock-fd'; "
            "fd = int(sys.argv[2]); "
            f"assert os.path.samestat(os.fstat(fd), os.stat({str(self.path)!r})); "
            "fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)"
        )
        with patch("server.command", return_value=[sys.executable, "-c", probe]):
            board = Board()
            board.action("start", {"tool": "homing"})
            self.assertEqual(board.process.wait(timeout=3), 0)

    def test_removed_force_tool_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Unknown tool"):
            command("force")

    def test_start_conflict_and_stop(self):
        board = Board()
        with patch("server.command", return_value=[sys.executable, "-c", "import time; time.sleep(20)"]):
            self.assertTrue(board.action("start", {"tool": "pid"})["running"])
            try:
                with self.assertRaises(RuntimeError):
                    board.action("start", {"tool": "xbox"})
                with self.path.open("a") as lock:
                    with self.assertRaises(BlockingIOError):
                        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                for fields in (dict(session="old", motor="1", target="1"),
                               dict(session=board.session, motor="1", target="5.1"),
                               dict(session=board.session, motor="6", target="1")):
                    with self.assertRaises((ValueError, RuntimeError)):
                        board.action("control", fields)
                board.action("stop", {})
                board.process.wait(timeout=3)
                with self.path.open("a") as lock:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                self.assertFalse(board.action("status", {})["running"])
            finally:
                board.process.kill()
                board.process.wait()
