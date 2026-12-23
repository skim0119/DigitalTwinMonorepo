"""A four-decision dynamic episode, using the same solver as the live twin."""

import gymnasium as gym
import numpy as np
from plant import Arm
from policy import MOTOR, inputs, observe, rollout, schedule
from rest import clearance, pulse, rest_info
from target import sample
from task import BOUNDARIES, ZONES, decode, evaluate, observation, reward


class CylinderGraspEnv(gym.Env):
    """Use reset(options={"target": asset, "goal": 0}) for an end A grasp."""

    def __init__(self, target=None, *, fit="vfp", randomize=False, unwind=False):
        self.default = target if target is not None else sample(47)
        self.randomize = randomize
        self.fit = fit
        self.unwind = unwind
        self.action_space = gym.spaces.Box(-1, 1, (2,), dtype=np.float32)
        self.observation_space = gym.spaces.Box(
            -np.inf, np.inf, observation(self.default, 0).shape, dtype=np.float32
        )
        self.phase = 4

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        opts = options or {}
        self.goal = opts.get("goal", -1)
        if self.goal not in range(-1, len(ZONES)):
            raise ValueError("Choose -1 for any grasp or 0, 1, 2 for a cylinder third")
        self.guide = opts.get("guide", 0)
        if self.guide not in range(7):
            raise ValueError("Choose guide 1 to 6 or 0 for any initial guide")
        self.target = opts.get("target")
        if self.target is None:
            self.target = (
                sample(self.np_random.integers(2**32))
                if self.randomize
                else self.default
            )
        if self.target.kind != "Cylinder" or not self.target.contact:
            raise ValueError("Choose one cylinder with contact enabled")
        self.arm = Arm(self.target, fit=self.fit)
        self.phase = 4
        self.actions = np.zeros((4, 2), dtype=np.float32)
        self.segments = []
        self.entry = None
        self.winding = opts.get("winding", 0)
        if self.winding not in (-1, 0, 1):
            raise ValueError("Choose -1, +1 or 0 for either winding")
        history = opts.get("history_steps")
        info = {}
        positions = forces = None
        if history is not None:
            # Reconstruct the start through actual motor inputs. Retain all
            # internal dynamics when proceeding to the four Gym decisions.
            sim = rollout(self.arm, np.asarray(history, dtype=float))
            info["rest"] = rest_info(sim, self.arm.hz)
            if opts.get("clear") is not None:
                sim = rollout(self.arm, pulse(*opts["clear"]))
                info["clear"] = clearance(sim)
                if not info["clear"]["entry_clear"]:
                    raise ValueError("Clearing command violates approach clearance")
            positions, forces = sim["poses"][-1, :, :3], sim["forces_n"][-1]
        elif opts.get("clear") is not None:
            raise ValueError("Provide history_steps for a clearing command")
        self.from_rest = history is not None
        self.phase = 0
        return observation(
            self.target, 0, positions, forces, self.goal, self.guide
        ), info

    def step(self, action):
        if self.phase >= 4:
            raise gym.error.ResetNeeded("Call reset before a new grasp")
        a = np.asarray(action, dtype=np.float32)
        if not self.action_space.contains(a):
            raise ValueError("Choose a two-dimensional action in [-1, 1]")
        self.actions[self.phase] = a
        # Compute the delayed ramp from the entire command prefix, integrating
        # only the new segment. Plasticity, inertia and friction persist.
        steps, _ = schedule(decode(self.actions), unwind=self.unwind)
        hz = self.arm.hz
        start, end = [round(t * hz) for t in BOUNDARIES[self.phase : self.phase + 2]]
        f = inputs(steps, MOTOR, hz)[start:end]
        p, loads = self.arm.advance(f)
        hits = self.arm.surface(p)
        segment = dict(
            t=np.arange(start + 1, end + 1) / hz,
            poses=p,
            forces_n=f,
            normal_n=loads,
            contact=hits,
            **observe(self.target, p, loads, hits),
        )
        self.segments.append(segment)
        self.phase += 1
        if self.phase == 1 and self.from_rest:
            self.entry = clearance(segment)
        done = self.phase == 4
        report = None
        if done:
            sim = {
                key: np.concatenate([s[key] for s in self.segments]) for key in segment
            }
            report = evaluate(self.target, sim, hz)
            if self.entry:
                report.update(self.entry)
                report["success"] &= self.entry["entry_clear"]
            if self.winding:
                report["success"] &= report["winding"] == self.winding
        gap, span = segment["gap_mm"][-1].min(), segment["span_deg"][-1]
        r = reward(gap, span, report, self.goal, self.guide)
        info = dict(gap_mm=float(gap), span_deg=float(span))
        if done:
            info.update(report, is_success=bool(r == 1.0))
        return (
            observation(
                self.target, self.phase, p[-1, :, :3], f[-1], self.goal, self.guide
            ),
            r,
            done,
            False,
            info,
        )
