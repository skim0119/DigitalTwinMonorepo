from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RADIUS = 35.0  # mm, world horizontal
PERIOD = 40.0
ACQUIRE = 15.0
CAP = 1.25  # kgf per channel
PRELOAD = 0.10
RATE = 0.55  # kgf/s


def reference(t, height):
    angle = 2 * np.pi * np.maximum(t - ACQUIRE, 0) / PERIOD
    return np.stack((RADIUS*np.cos(angle), RADIUS*np.sin(angle), np.full_like(angle,height)), axis=-1)
