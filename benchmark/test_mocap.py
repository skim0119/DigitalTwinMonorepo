import multiprocessing as mp
import socket
import struct
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from mocap import collect, decode
from timing import compare
from protocols import summarize

MS = 1_000_000


def sample(stamp, delay, seq):
    return ((stamp + delay)*MS, stamp*MS, (stamp + delay)*MS, seq)


class TimingTest(unittest.TestCase):
    def test_source_pause_and_late_delivery(self):
        a = [sample(10, 1, 1), sample(110, 1, 2), sample(120, 1, 3)]
        b = [sample(10, 3, 0), sample(110, 100, 0)]
        result = compare({"stream": a, "ros2": b}, 0, 230*MS, 100)
        self.assertEqual(result["observed_bridge_gap_ms"]["spikes"], 1)
        self.assertEqual(result["stream"]["gap_ms"]["spikes"], 1)
        self.assertEqual(result["stream"]["delivery_ms"]["spikes"], 0)
        self.assertEqual(result["ros2"]["delivery_ms"]["spikes"], 1)
        self.assertEqual(result["paired"]["matched"], 2)
        self.assertEqual(result["paired"]["stream_only"], 1)
        self.assertEqual(result["paired"]["median_ros_minus_stream_ms"], 50.5)

    def test_boundaries_and_empty(self):
        a = [sample(1, 1, 1), sample(20, 1, 3)]
        b = [sample(20, 12, 0)]
        result = compare({"stream": a, "ros2": b}, 10*MS, 30*MS, 100)
        self.assertEqual(result["stream"]["frames"], 1)
        self.assertEqual(result["paired"]["matched"], 1)
        self.assertEqual(result["paired"]["stream_sequence_skips"], 1)
        self.assertIsNone(result["ros2"]["delivery_ms"])

    def test_protocol_threshold(self):
        rows = [sample(t, 1, i) for i, t in enumerate([0, 100, 201, 400])]
        result = summarize(rows, 10*MS, 300*MS)
        self.assertEqual(result["frames"], 2)
        for key in ("bridge_gap_ms", "receive_gap_ms"):
            self.assertEqual(result[key]["over_100_ms"], 1)
            self.assertEqual(result[key]["intervals"], 2)

    def test_direct_reader(self):
        ctx = mp.get_context("spawn")
        stop, ready = ctx.Event(), ctx.Event()
        a, b = socket.socketpair(socket.AF_UNIX, socket.SOCK_DGRAM)
        with a, b, TemporaryDirectory() as folder:
            output = Path(folder) / "stream.csv"
            worker = ctx.Process(target=collect, args=(a, "arm_tip", ready, stop, output))
            worker.start()
            try:
                pose = (1., 2., 3., 0., 0., 0., 1.)
                packet = struct.pack("<QqI7s7d", 1, 123, 7, b"arm_tip", *pose)
                self.assertEqual(decode(packet), (1, 123, {"arm_tip": pose}))
                b.send(packet)
                self.assertTrue(ready.wait(5))
                stop.set()
                worker.join(5)
                self.assertEqual(worker.exitcode, 0)
                self.assertEqual(output.read_text().splitlines()[1].split(",")[1], "123")
            finally:
                stop.set()
                worker.join(2)
                if worker.is_alive():
                    worker.kill()
                    worker.join()
