"""Exercise the Pi loop and exact planner over a socket with synthetic feedback."""
from concurrent.futures import ThreadPoolExecutor
import json
import socket
import time
import unittest

import numpy as np

import case12_pi as pi
from case12_planner import Planner


class Rig:
    def __init__(self):
        self.controller = self
        self.pose = np.array([5., 2., -258.6])
        self.stamp = 0
        self.records = []
        self.refreshes = []

    def ready(self):
        return True

    def spin(self, dt):
        time.sleep(dt)
        self.stamp += 1

    def pid_status(self):
        return [[.1]] * 6

    def refresh_command(self):
        self.refreshes.append(time.monotonic())

    def log(self, record):
        self.records.append(record)


class IntegrationTest(unittest.TestCase):
    def test_plan_then_planner_stall(self):
        rig = Rig()
        planner = Planner('figure-eight')
        client, server = socket.socketpair()
        with client, server:
            with ThreadPoolExecutor(1) as workers, server.makefile('rb') as stream:
                trial = workers.submit(pi.trial, rig, client)
                request = json.loads(stream.readline())
                target = planner.step(request)
                server.sendall(json.dumps(dict(t=request['t'], target=target)).encode()+b'\n')
                with self.assertRaisesRegex(RuntimeError, 'Planner feedback expired'):
                    trial.result(timeout=3)
        self.assertEqual(sum(r['kind']=='plan' for r in rig.records), 1)
        self.assertLess(max(np.diff(rig.refreshes)), .20)
        for row in rig.records:
            if row['kind'] == 'sample':
                self.assertTrue(all(pi.PRELOAD <= v <= pi.CAP for v in row['command']))
