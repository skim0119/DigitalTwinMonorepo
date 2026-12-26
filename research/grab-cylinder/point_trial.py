"""R20 comparison trials. The world-space seed is measured on each refresh."""

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import replace
import json
import subprocess
from time import perf_counter
from uuid import uuid4

import numpy as np

import cylinder_r20 as r20
import rig
import rig_plan as rp
from batch import outcome
from goals import Goal, WARM, forces, trace, limits, rest_metrics, window
from plant import LENGTHS, RADII, Arm
from policy import MAPPING, MOTOR, NEWTONS_PER_KGF, pulls


def snapshot(ui):
    cfg = rig.profile()
    cfg.update(
        r20.registration(r20.read_spirob(), 8),
        marker_links={"arm_tip": 19},
        point_tip=True,
        trim_preload=True,
        rounds=1,
        tip_extension_mm=11.8,
        target_limit_kgf=2.5,
        trip_kgf=3.0,
        slew_kgf_s=0.5,
        total_target_kgf=3.0,
    )
    rig.check_config(cfg)
    res = subprocess.run(
        ui.remote("point-snapshot"),
        input=json.dumps({"r20_markers_mm": cfg["r20_markers_mm"]}) + "\n",
        text=True,
        capture_output=True,
        timeout=14,
    )
    if res.returncode:
        raise ValueError(
            "Check spirob, R20 and the single tip ball. "
            + (res.stderr.strip().splitlines() or ["No mocap"])[-1]
        )
    snap = json.loads(res.stdout)
    if rig.required(cfg) - set(snap["updating"]):
        raise ValueError("Need live base, R20 and one free tip ball.")
    return cfg, snap


def ball(poses, cfg):
    p = poses[:, -1, :3]
    return p * 1000 + cfg["tip_extension_mm"] * (p - poses[:, -2, :3]) / LENGTHS[-1]


def placement(cfg, snap, geom):
    """One illustrative VFP upper-approach placement, never an execution pose."""
    origin, base = rig.pose(snap["bodies"]["arm_base"])
    angle = np.deg2rad(cfg["model_to_base_yaw_deg"])
    c, s = np.cos(angle), np.sin(angle)
    frame = base @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    origin += base @ np.asarray(cfg["model_origin_in_base_mm"])
    center = np.array([74.0, -92.0, -145.0])
    axis = np.array([-np.sqrt(3) / 4, -0.75, 0.5])
    span = cfg["length_mm"] / 2 + cfg["r20_tip_offset_mm"]

    def world(x, u):
        return np.stack([x, x + span * np.asarray(u)]) @ frame.T + origin

    return dict(
        center=center.tolist(),
        axis=axis.tolist(),
        target=world(center, axis).tolist(),
        measured=world(geom["center_mm"], geom["axis"]).tolist(),
    )


def tension(cfg, angles):
    """Pull between adjacent guides at the allowed sum, hold, ramp out and settle."""
    budget = cfg["total_target_kgf"] - 6 * rig.PRELOAD
    effort = pulls([(budget * NEWTONS_PER_KGF, a) for a in angles])
    effort = budget * effort / effort.sum(axis=1, keepdims=True)
    values = np.vstack((np.zeros(6), effort, effort[-1], np.zeros((2, 6))))
    ramp = 0.86 * cfg["slew_kgf_s"] * cfg["speed"]
    dt = np.ceil(abs(np.diff(values, axis=0)).max(1) * rig.RATE / ramp).clip(38)
    dt[-3], dt[-1] = 75, 120
    ticks = np.r_[0, dt.cumsum()].astype(int)
    table = np.empty((ticks[-1] + 1, 6))
    table[:, MAPPING] = np.array(
        [np.interp(np.arange(len(table)), ticks, x + rig.PRELOAD) for x in values.T]
    ).T
    release = int(ticks[-3])
    return table, dict(
        start=0,
        hold=release - 60,
        release=release,
        stop=len(table),
        knots=ticks.tolist(),
        guide_deg=list(angles),
    )


def up_axis(axis):
    v = np.array([0.0, 0.0, 1.0]) - axis * axis[2]
    if np.linalg.norm(v) < 0.1:
        raise ValueError(
            "Top and bottom are ambiguous for a vertical cylinder. Tilt it and refresh."
        )
    return v / np.linalg.norm(v)


class Search:
    def __init__(self, cfg, snap):
        self.cfg, self.snap = cfg, snap
        self.goal = None
        self.geom = rig.geometry(snap["bodies"], cfg)
        self.target = rp.scene(cfg, self.geom)
        self.center = np.array(self.geom["center_mm"])
        self.axis = np.array(self.geom["axis"])
        self.up = up_axis(self.axis)
        tip = np.array(self.geom["markers_mm"]["arm_tip"])
        start = deepcopy(self.geom)
        start["markers_mm"]["arm_tip"] = (
            tip * (1 - cfg["tip_extension_mm"] / np.linalg.norm(tip))
        ).tolist()
        self.program = rp.Program(cfg, start)
        # Inverse fit uses a smooth prior. A single ball cannot measure curvature.
        for _ in range(6):
            initial = self.program.initialize(Arm(self.target))
            residual = tip - ball(initial["poses"], cfg)[-1]
            if np.linalg.norm(residual) < 0.8:
                break
            start["markers_mm"]["arm_tip"] = (
                np.array(start["markers_mm"]["arm_tip"]) + residual * 0.85
            ).tolist()
            self.program.bends, self.program.error = rp.rest_fit(cfg, start)
        self.base = self.initialize(1)

    def initialize(self, friction):
        arm = Arm(replace(self.target, friction=self.target.friction * friction))
        initial = self.program.initialize(arm)
        bias = float(
            np.linalg.norm(
                ball(initial["poses"], self.cfg)[-1]
                - self.geom["markers_mm"]["arm_tip"]
            )
        )
        if (
            bias > 6
            or initial["gap_mm"].min() < 1
            or initial["separation_mm"].min() <= 0
        ):
            raise ValueError(
                "Cannot resolve a clear starting shape from the tip. Check the arm and refresh."
            )
        if friction == 1:
            self.bias = bias
            self.rest = (initial["poses"][-1, :, :3] * 1000).round(2).tolist()
        return arm

    def simulate(self, angles, side, *, stride=1, friction=1):
        table, tr = tension(self.cfg, angles)
        arm = self.base.fork() if friction == 1 else self.initialize(friction)
        sim = trace(arm, forces(table / MOTOR["force_kgf_per_step"], WARM), stride)
        poses = sim["poses"]
        tip = ball(poses, self.cfg)
        offset = tip - self.center
        x = offset @ self.axis
        radial = np.linalg.norm(offset - x[:, None] * self.axis, axis=1)
        clearance = np.hypot(
            np.maximum(0, radial - rig.radius(self.cfg["cylinder"])),
            np.maximum(0, abs(x) - self.cfg["length_mm"] / 2),
        ).min()
        if clearance < 6:
            raise ValueError("Insufficient tip ball clearance")
        extended = poses.copy()
        extended[:, -1, :3] = tip / 1000
        margins = {}
        via = r20.check_path(extended, self.geom, self.cfg, RADII, margins=margins)
        r20.check_path(poses, self.geom, self.cfg, RADII)
        k = 4 // stride
        h, j = tr["hold"] * k, tr["release"] * k
        if (
            not limits(sim)["admissible"]
            or not rest_metrics(window(sim, j, len(poses)), 60 * k)["ready"]
        ):
            raise ValueError("Overlap or incomplete release")
        active = sim["active"][:j]
        when = np.flatnonzero(active.any(1))
        if not len(when):
            raise ValueError("No predicted contact")
        xyz = sim["contact"][:j, :, :3] * 1000 - self.center
        i = when[0]
        first = float((xyz[i, active[i]] @ self.up).mean())
        sign = 1 if side == "top" else -1
        if first * sign <= 0:
            raise ValueError("Wrong side")
        held = xyz[h:][active[h:]]
        height = float(np.median(held @ self.up)) if held.size else None
        if height is not None and height * sign < 0:
            raise ValueError("Wrong hold side")
        count = int(active[h:].sum(1).min())
        station = float(
            np.median((held if held.size else xyz[i, active[i]]) @ self.axis)
        )
        winding = 1 if sim["turn_deg"][h:j].mean() > 0 else -1
        # Even a single contact gives a local tangent. It cannot verify wrap.
        endpoints = poses[i, :, :3]
        tangents = np.diff(endpoints, axis=0, prepend=np.zeros((1, 3)))
        along = (tangents[active[i]] @ self.axis) / LENGTHS[active[i]]
        angle = float(np.rad2deg(np.arccos(np.clip(along.mean(), -1, 1))))
        score = (
            10 * count
            + first * sign
            + min(6, min(margins.values()))
            + abs(sim["turn_deg"][h:j]).min() / 8
        )
        if self.goal:
            d, z, a = self.goal
            score -= abs(station - z) * 0.5 + abs(angle - a) * 0.25
            if count >= 2 and d != winding:
                score -= 20
        if stride != 1:
            return score
        goal = self.goal or [winding, station, angle]
        rig.check_goal(self.cfg, goal)
        p = outcome(arm.target, sim, tr, Goal(*goal))
        p.update(
            contact_station_mm=station,
            first_tangent_deg=angle,
            guard_mm=margins,
            via_tip=bool(via[:h].any()),
            first_contact_height_mm=first,
            hold_height_mm=height,
            ball_clearance_mm=float(clearance),
        )
        tr.update(
            uuid=str(uuid4()),
            goal_id=str(uuid4()),
            repetition=1,
            approach=side,
            prediction=p,
            goal=goal,
        )
        return table, tr, poses

    def plan(self, side, workers, progress):
        start = perf_counter()
        bearing = np.rad2deg(np.arctan2(self.center[1], self.center[0]))
        candidates = [
            (-122, -34),
            (-122, -37),
            (-122, -31),
            (-113, -43),
            (-113, -40),
            (-110, -43),
            (-110, -40),
            (-120, -30),
            (-120, -35),
            (-120, -40),
            (-120, -45),
            (-110, -45),
            (-115, -40),
            (-125, -40),
            (-135, -35),
            (-140, -35),
            (-140, -40),
            (-100, -40),
            (-120, -70, -109),
            (-75, -93),
            (-105, -78),
            (-90, -60),
            (-98, -40),
        ]
        candidates += [
            tuple(round(float(bearing + j), 1) for j in (a, b))
            for a in (-150, -100, -70, -45, -30, -15, 0, 20, 45, 90, 150)
            for b in (-55, -35, -20, 0, 20, 40)
        ]

        def score(angles):
            try:
                return self.simulate(angles, side, stride=4), angles
            except ValueError:
                return None

        ranked = []
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for i, row in enumerate(pool.map(score, candidates), 1):
                progress(f"Checking {side} routes · {i} / {len(candidates)}")
                if row is not None:
                    ranked.append(row)
        for _, angles in sorted(ranked, reverse=True):
            progress("Verifying approach and release at 240 Hz…")
            try:
                table, tr, poses = self.simulate(angles, side)
                for delta in (0.99, 1.01):
                    self.simulate(angles, side, friction=delta)
            except ValueError:
                continue
            cfg = dict(self.cfg, goals=[tr["goal"]])
            job = dict(
                schema="grab-cylinder/1",
                session=str(uuid4()),
                setup=str(uuid4()),
                units="kgf_motor_order",
                rate=rig.RATE,
                config=cfg,
                snapshot=self.snap,
                mapping=list(MAPPING),
                geometry=self.geom,
                model="VFP 2026-12-20",
                planning_s=perf_counter() - start,
                rest_fit_mm=self.program.error,
                rest_bias_mm=self.bias,
                ramp_scale=1 / cfg["speed"],
                posture_distance_mm=[[0.0]],
                trials=[tr],
                targets=table.tolist(),
            )
            rig.validate(job)
            return job, poses
        raise ValueError(
            f"No verified {side} approach in {len(candidates)} routes. Move the cylinder and refresh."
        )
