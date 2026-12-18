import unittest
import queue
from types import SimpleNamespace
import numpy as np
from loihi_reflex import LoihiReflex


class RemoteTest(unittest.TestCase):
    def setUp(self):
        self.link = SimpleNamespace(requests=queue.Queue(), responses=queue.Queue())
        self.net = LoihiReflex(self.link)
        self.cmd = np.full(6, .45)
        self.net.step(0, self.cmd, self.cmd)

    def test_reply(self):
        for i in range(1, 170):
            k, q = self.link.requests.get_nowait()
            self.assertTrue(all(0 <= u <= 32 for u in q))
            self.link.responses.put([k, k+1, [int(k==1)]*6])
            row = self.net.step(.05*i, self.cmd+.1, self.cmd)
            self.assertEqual(row['event'], i == 2)
            self.assertTrue(np.all((self.net.release >= 0) & (self.net.release <= .15)))
        self.assertFalse(self.net.release.any())

    def test_late(self):
        self.net.step(.055, self.cmd+.2, self.cmd)
        self.link.responses.put([0, 1, [1]*6])
        row = self.net.step(.11, self.cmd+.2, self.cmd)
        self.assertEqual(row['status'], 'late')
        self.assertFalse(any(row['sensory']))
        self.assertFalse(row['event'])

    def test_rejected(self):
        self.link.responses.put([0, None, None])
        self.assertEqual(self.net.step(.05, self.cmd, self.cmd)['status'], 'rejected')
        self.link.responses.put([1, 1, [0]*6])
        self.assertEqual(self.net.step(.1, self.cmd, self.cmd)['status'], 'accepted')

    def test_disconnect(self):
        self.assertEqual(self.net.step(.4, self.cmd, self.cmd)['status'], 'disabled')
        self.assertFalse(self.net.release.any())

    def test_invalid(self):
        self.link.responses.put([0, 2, [1]*6])
        self.assertEqual(self.net.step(.05, self.cmd, self.cmd)['status'], 'disabled')
        self.assertFalse(self.net.release.any())


class FramingTest(unittest.TestCase):
    def test_batched_and_fragmented(self):
        import io
        from loihi_reflex import read_reply

        class Chunks(io.BytesIO):
            def readinto(self, b):
                return super().readinto(memoryview(b)[:12])

        stream = io.BufferedReader(Chunks(b'[1,2,[]]\n[2,3,[1,0]]\n'))
        self.assertEqual(read_reply(stream), [1, 2, []])
        self.assertEqual(read_reply(stream), [2, 3, [1, 0]])
        with self.assertRaises(EOFError):
            read_reply(stream)

    def test_reject_missing_delimiter_and_overflow(self):
        import io
        from loihi_reflex import read_reply

        for bad in (b'[1]', b' ' * 253 + b'[1]\n'):
            with self.assertRaises(ValueError):
                read_reply(io.BytesIO(bad))
