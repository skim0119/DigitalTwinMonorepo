"""Workstation case-12 MPC, serving one Pi trial over an SSH loopback tunnel."""
import argparse
import json
import socket
import time

import numpy as np

import simulate_circle as sim
from case12 import NATIVE_FROM_MODEL, robot


def horizontal_registration():
    """Align modeled pull directions with the six measured world-frame creep directions."""
    observed = np.array(json.loads((sim.HERE / 'calibration.json').read_text())['gain_mm_per_kgf'])[:2].T
    predicted = []
    for channel in NATIVE_FROM_MODEL:
        plant, _ = robot()
        load = np.full(6, sim.PRELOAD)
        for _ in range(60):
            plant.advance_frame(np.tile(load * 9.80665, (4, 1)))
        initial = plant.ends[-1, :2].copy()
        load[channel] += 0.65
        for _ in range(120):
            plant.advance_frame(np.tile(load * 9.80665, (4, 1)))
        predicted.append(plant.ends[-1, :2] - initial)
    def unit(rows):
        return rows / np.linalg.norm(rows, axis=1, keepdims=True)
    u, _, vt = np.linalg.svd(unit(predicted).T @ unit(observed))
    return u @ vt


class Planner:
    def __init__(self, path):
        self.model, self.directions = robot()
        self.rotation = horizontal_registration()
        self.action = np.zeros(2)
        self.frames = 0
        self.trajectory = sim.centered_reference if path == 'circle' else sim.figure_eight
        sim.FD_STEP = 0.5

    def reference(self, t, height):
        goal = self.trajectory(t, height)
        goal[..., :2] = goal[..., :2] @ self.rotation.T
        return goal

    def step(self, request):
        t = request['t']
        model_order = np.argsort(NATIVE_FROM_MODEL)
        history = np.asarray(request['history'])
        for stamp, *native_load in history:
            frame = round(stamp * sim.HZ)
            if frame - self.frames > sim.HZ:
                raise ValueError('Feedback history gap exceeds one second')
            load = np.asarray(native_load)[model_order]
            forces = np.tile(load.clip(0) * 9.80665, (4, 1))
            while self.frames < frame:
                self.model.advance_frame(forces)
                self.frames += 1
        pose = np.array(request['xyz'], dtype=float)
        pose[:2] = pose[:2] @ self.rotation.T
        cmd = np.asarray(request['command'])[model_order]
        self.action = sim.decision(self.model, cmd, load.clip(0), pose, self.action,
                                   self.directions, t, -258.6, self.reference)
        return sim.allocate(self.action, self.directions)[NATIVE_FROM_MODEL].tolist()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--path', choices=['circle', 'figure-eight'], default='figure-eight')
    parser.add_argument('--port', type=int, default=8765)
    args = parser.parse_args()
    planner = Planner(args.path)
    with socket.create_server(('127.0.0.1', args.port)) as server:
        print('Planner ready', flush=True)
        conn, _ = server.accept()
        with conn, conn.makefile('rb') as stream:
            for line in stream:
                request = json.loads(line)
                start = time.monotonic()
                target = planner.step(request)
                reply = dict(t=request['t'], target=target, path=args.path,
                             ref=planner.trajectory(request['t'], -258.6).tolist(), solve_s=time.monotonic()-start)
                conn.sendall(json.dumps(reply, allow_nan=False).encode() + b'\n')
