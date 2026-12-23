"""Shared action encoding, observations and labels for collection and Gymnasium."""

import numpy as np
from plant import LENGTHS
from policy import passed, summary
from target import ROOT, axis
from spirob.twin_config import load_settings

# Four successive decisions. The third includes the constant hold.
BOUNDARIES = (0.0, 0.9, 1.55, 3.4, 6.5)
SCALES = np.array([33.0, 43.0, 49.0, 24.0])
ZONES = ("End A", "Middle", "End B")
MARKERS = load_settings(ROOT / "digital-twin/settings.json")["mocap"]["markers"]
INDICES = [v for k, v in MARKERS.items() if k != "arm_base"]


def decode(actions):
    """Unit disk in base XY. Project the corners of the action box to its rim."""
    a = np.asarray(actions, dtype=float)
    return np.column_stack(
        (
            np.minimum(np.linalg.norm(a, axis=1), 1) * SCALES,
            np.degrees(np.arctan2(a[:, 1], a[:, 0])),
        )
    )


def encode(vectors):
    v = np.zeros((4, 2))
    v[: len(vectors)] = vectors
    theta = np.radians(v[:, 1])
    return (
        v[:, :1] / SCALES[:, None] * np.column_stack((np.cos(theta), np.sin(theta)))
    ).astype("f")


def first_touch(target, sim, hz):
    """Require a side contact on the same link for the first 50 ms."""
    load = sim["normal_n"]
    frames = np.flatnonzero(load.max(axis=1) > 0.08)
    if not len(frames):
        return dict(zone=-1, touch_s=None, touch_mm=None, link=None)
    i = int(frames[0])
    j = int(load[i].argmax())
    z = float((sim["contact"][i, j, :3] - target.position) @ axis(target) * 1000)
    stop = i + round(0.05 * hz)
    stable = stop <= len(load) and sim["active"][i:stop, j].all()
    zone = int(np.digitize(z, [-target.height_mm / 6, target.height_mm / 6]))
    return dict(
        zone=zone if stable else -1, touch_s=(i + 1) / hz, touch_mm=z, link=j + 1
    )


def evaluate(target, sim, hz=240):
    stats = summary(sim)
    touch = first_touch(target, sim, hz)
    # Guide order (one based), independent of driver wiring.
    guide = int(sim["forces_n"][: round(0.9 * hz)].sum(axis=0).argmax()) + 1
    if np.ptp(sim["forces_n"][: round(0.9 * hz)], axis=1).max() < 1:
        guide = 0
    return dict(**stats, **touch, guide=guide, success=bool(passed(stats)))


def observation(target, phase, positions=None, forces=None, goal=-1, guide=0):
    """Simulated marker endpoints and loads only. No hidden contact reactions."""
    if positions is None:
        positions = np.zeros((len(LENGTHS), 3))
        positions[:, 2] = -np.cumsum(LENGTHS)
        forces = np.zeros(6)
    return np.concatenate(
        (
            target.position,
            axis(target),
            [target.radius_mm / 1000, target.height_mm / 1000],
            positions[INDICES].ravel(),
            forces,
            [phase / 4],
            np.eye(4)[goal + 1, 1:],
            np.eye(7)[guide, 1:],
        )
    ).astype("f")


def reward(gap_mm, span_deg, outcome=None, goal=-1, guide=0):
    if outcome is None:
        return float(0.1 * np.exp(-max(0, gap_mm) / 20) + 0.2 * min(span_deg / 180, 1))
    if not outcome["success"]:
        return -1.0
    return float(
        (goal < 0 or outcome["zone"] == goal)
        and (not guide or outcome["guide"] == guide)
    )


def transitions(target, sim, outcome, hz=240):
    """Extract the exact Gymnasium transitions of a batched dynamic rollout."""
    states = [observation(target, 0)]
    rewards = []
    for phase, end in enumerate(BOUNDARIES[1:], 1):
        i = round(end * hz) - 1
        states.append(
            observation(target, phase, sim["poses"][i, :, :3], sim["forces_n"][i])
        )
        rewards.append(
            reward(
                sim["gap_mm"][i].min(),
                sim["span_deg"][i],
                outcome if phase == 4 else None,
            )
        )
    return np.stack(states), np.asarray(rewards, dtype="f")
