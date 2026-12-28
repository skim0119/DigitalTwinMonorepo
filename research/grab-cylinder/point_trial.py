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
from preview import contact_side, lateral_axis, upright, tip_ball as ball
import rig
import rig_plan as rp
from batch import outcome
from goals import Goal, trace
from plant import LENGTHS, RADII, Arm
from policy import MAPPING, NEWTONS_PER_KGF, pulls


def snapshot(ui, source="auto"):
    if source not in ("auto", "single", "rigid"):
        raise ValueError("Choose Auto, Single marker or Rigid body.")
    cfg = rig.profile()
    cfg.update(
        r20.registration(r20.read_spirob(), 8),
        marker_links={"arm_tip": 19},
        point_tip=True,
        trim_preload=True,
        rounds=1,
        tip_extension_mm=rig.TIP_EXTENSION_MM,
        target_limit_kgf=rig.POINT_TARGET,
        trip_kgf=rig.pins()["max_force_kgf"],
        slew_kgf_s=rig.POINT_SLEW,
    )
    rig.check_config(cfg)
    res = subprocess.run(
        ui.remote("point-snapshot"),
        input=json.dumps({"r20_markers_mm": cfg["r20_markers_mm"], "tip_source": source}) + "\n",
        text=True,
        capture_output=True,
        timeout=14,
    )
    if res.returncode:
        raise ValueError(
            "Check spirob, R20 and the selected tip. "
            + (res.stderr.strip().splitlines() or ["No mocap"])[-1]
        )
    snap = json.loads(res.stdout)
    if rig.required(cfg) - set(snap["updating"]):
        raise ValueError("Need live base, R20 and the selected tip.")
    if snap.get("tip_source") not in ("single", "rigid") or (
        source != "auto" and snap["tip_source"] != source
    ):
        raise ValueError("Selected tip source unavailable. Check the Pi receiver.")
    return cfg, snap


def tension(cfg, angles, unwind=()):
    """Hold the last approach knot, steer free, then ramp out and settle."""
    peak = cfg["target_limit_kgf"]
    n = len(angles)
    effort = pulls([(peak, a) for a in (*angles, *unwind)])
    values = np.vstack(
        (np.zeros(6), effort[:n], effort[n - 1], effort[n:], np.zeros((2, 6)))
    )
    ramp = 0.86 * cfg["slew_kgf_s"] * cfg["speed"]
    values[0] = values[-2:] = rig.PRELOAD
    dt = np.ceil(abs(np.diff(values, axis=0)).max(1) * rig.RATE / ramp).clip(38)
    dt[n], dt[-1] = 75, 120
    ticks = np.r_[0, dt.cumsum()].astype(int)
    table = np.empty((ticks[-1] + 1, 6))
    table[:, MAPPING] = np.array(
        [np.interp(np.arange(len(table)), ticks, x) for x in values.T]
    ).T
    release = int(ticks[n + 1])
    return table, dict(
        start=0,
        hold=release - 60,
        release=release,
        stop=len(table),
        knots=ticks.tolist(),
        guide_deg=list(angles),
        unwind_deg=list(unwind),
    )


def retime(cfg, motion, scale=1.0):
    """Scale each six-guide vector uniformly, preserving knot order and releases."""
    effort = motion.effort / NEWTONS_PER_KGF
    peak = cfg["target_limit_kgf"]
    if (not np.isfinite(effort).all() or effort.min() < -1e-7
            or np.any(np.diff(motion.ticks) <= 0) or motion.ticks[0] != 0
            or motion.ticks[-1] > 60 * rig.RATE or not 1 < motion.release < len(effort) - 2):
        raise ValueError("Invalid simulated tendon sequence.")
    effort = effort.clip(0)
    effort /= np.maximum(1, effort.max(1, keepdims=True) / peak)
    effort *= scale
    effort[0] = effort[-2:] = rig.PRELOAD
    slew = cfg["slew_kgf_s"] * cfg["speed"] * 0.86
    needed = np.ceil(abs(np.diff(effort, axis=0)).max(1) * rig.RATE / slew)
    dt = np.maximum(np.diff(motion.ticks), needed)
    dt[-1] = max(dt[-1], 2 * rig.RATE)
    ticks = np.r_[0, dt.cumsum()].astype(int)
    release = int(ticks[motion.release])
    table = np.empty((ticks[-1] + 1, 6))
    table[:, MAPPING] = np.column_stack(
        [np.interp(np.arange(len(table)), ticks, column) for column in effort.T]
    )
    return table, dict(start=0, hold=release - rig.RATE, release=release,
                       stop=len(table), knots=ticks.tolist())


def prepend_preparation(cfg, table, tr, heading, effort):
    """A bounded counterbend and return to preload, in motor order."""
    if effort == 0:
        return table, dict(tr, prepare_ticks=0)
    vector = pulls([(effort, heading)])[0]
    vector *= effort / vector.sum()
    ramp = 0.86 * cfg["slew_kgf_s"] * cfg["speed"]
    n = int(np.ceil(vector.max() * rig.RATE / ramp))
    # Leave half a second at preload. The solver retains plastic history.
    ticks = [0, n, 2 * n, 2 * n + rig.RATE // 2]
    weight = np.interp(np.arange(ticks[-1]), ticks, [0, 1, 0, 0])
    prefix = np.full((len(weight), 6), rig.PRELOAD)
    prefix[:, MAPPING] += weight[:, None] * vector
    offset = len(prefix)
    shifted = dict(tr, prepare_ticks=offset, prepare_heading_deg=heading,
                   prepare_effort_kgf=effort, knots=[k + offset for k in tr["knots"]])
    for key in ("hold", "release", "stop"):
        shifted[key] += offset
    return np.vstack((prefix, table)), shifted


def adapt_table(previous, controls):
    """Stretch the approach for sustained force lag. Never raise target forces."""
    old = previous["trials"][0]
    start, hold = old.get("prepare_ticks", 0), old["hold"]
    rows = [r for r in controls if r["trial"] == old["uuid"]
            and r["sample"] is not None and start <= r["sample"] < hold]
    if len(rows) < 30:
        raise ValueError("Need at least 30 approach commands to adapt.")
    samples = np.array([r["sample"] for r in rows])
    target = np.array([r["target_kgf"] for r in rows])
    measured = np.array([r["measured_kgf"] for r in rows])
    rates = np.array([r["target_rate_kgf_s"] for r in rows])
    if (any(x.shape != (len(rows), 6) or not np.isfinite(x).all()
            for x in (target, measured, rates)) or np.any(np.diff(samples) <= 0)):
        raise ValueError("Invalid recorded force history.")
    rising = rates > 0.03
    if rising.any(axis=1).sum() < 30:
        raise ValueError("Too few rising force samples to adapt.")
    lag = float(np.median((target - measured)[rising]))
    n = hold - start
    base = old.get("adaptation", {}).get("base_ticks", n)
    extra = max(0, min(int(base * 1.5) - n, int(n * np.clip(lag - 0.03, 0, 0.25))))
    table = np.asarray(previous["targets"], float)
    t = np.linspace(start, hold, n + extra, endpoint=False)
    ramp = np.column_stack([np.interp(t, np.arange(len(table)), col) for col in table.T])
    updated = np.vstack((table[:start], ramp, table[hold:]))
    tr = deepcopy(old)
    for field in ("hold", "release", "stop"):
        tr[field] += extra
    tr["knots"] = [k + round(extra * np.clip((k-start)/n, 0, 1)) for k in old["knots"]]
    tr.pop("source", None)
    tr["adaptation"] = dict(parent_session=previous["session"], parent_trial=old["uuid"],
                            base_ticks=base, extra_ticks=extra, lag_kgf=lag, samples=len(rows))
    return updated, tr


def forward_job(cfg, snap, geom, table, tr, goal):
    """Build an operator-reviewed force run from commands and a measured setup."""
    trial = dict(tr, uuid=str(uuid4()), operator_review=True, goal=goal)
    trial.setdefault("goal_id", str(uuid4()))
    trial.setdefault("repetition", 1)
    trial.setdefault("prediction", {})
    trial.setdefault("approach", None)
    job = dict(
        schema=rig.POINT_PID, session=str(uuid4()), setup=str(uuid4()),
        units="kgf_motor_order", rate=rig.RATE, mapping=list(MAPPING),
        config=dict(cfg, goals=[goal], rounds=1), geometry=geom, snapshot=snap,
        ramp_scale=1 / cfg["speed"], trials=[trial], targets=table.tolist(),
    )
    rig.validate(job)
    return job


def manual_profile(cfg, snap, geom, goal):
    """Start with a neutral, editable table at the current setup's preload."""
    rig.check_goal(cfg, goal)
    ticks = [s * rig.RATE for s in (0, 2, 4, 6, 7, 9, 11, 13)]
    table = np.full((ticks[-1] + 1, 6), rig.PRELOAD)
    tr = dict(start=0, hold=ticks[3], release=ticks[4], stop=len(table),
              knots=ticks, source=dict(manual=True))
    return forward_job(cfg, snap, geom, table, tr, goal)


def repeat_forward(cfg, snap, geom, previous, controls=None):
    """Reuse motor commands, optionally retiming only from measured force lag."""
    if (previous["mapping"] != rig.motor_order()
            or previous["config"]["cylinder"] != cfg["cylinder"]
            or previous["config"]["length_mm"] != cfg["length_mm"]):
        raise ValueError("Setup changed. Select a new plan.")
    old = previous["trials"][0]
    if not old.get("knots"):
        # Legacy recordings store every sample but no editor handles. Keep
        # the original curve and use phase boundaries for additive edits.
        knots = sorted({old.get("prepare_ticks", 0), old["hold"], old["release"],
                        old["stop"] - rig.RATE, old["stop"] - 1})
        previous = dict(previous, trials=[dict(old, knots=knots)])
    if controls is not None:
        table, tr = adapt_table(previous, controls)
    else:
        table = np.asarray(previous["targets"], dtype=float)
        tr = deepcopy(previous["trials"][0])
        tr.pop("adaptation", None)
        tr["source"] = dict(parent_session=previous["session"], parent_trial=tr["uuid"])
    tr["repetition"] += 1
    tr["prediction"] = {}
    tr["approach"] = None
    tr.pop("simulation_notes", None)
    job = forward_job(cfg, snap, geom, table, tr, tr["goal"])
    if controls is not None:
        # A changed placement starts a new setup. Measured tendon lag is
        # still available for retiming the operator-reviewed force profile.
        try:
            rig.consistent(geom, previous["geometry"])
        except ValueError:
            job["trials"][0]["adaptation"]["placement_changed"] = True
        else:
            job["setup"] = previous["setup"]
    job["original_targets"] = previous.get("original_targets", previous["targets"])
    return job


def attempt_rank(tr, goal, score):
    """Preserve winding first. Allow a clear miss after trying every closure."""
    p = tr["prediction"]
    if p["winding"] and p["winding"] != goal[0]:
        raise ValueError("The hold reverses the requested winding.")
    if p["angle_deg"] is not None:
        score += abs(p["axial_mm"] - goal[1]) + abs(p["angle_deg"] - goal[2])
    return (p["winding"] != goal[0], p["min_links"] == 0, tr["approach"] is None,
            score - p["turn"] - 5 * min(3, p["min_links"]))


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
        self.vertical = upright(self.axis)
        self.up = lateral_axis(self.axis, self.center) if self.vertical else up_axis(self.axis)
        tip = np.array(self.geom["markers_mm"]["arm_tip"])
        start = deepcopy(self.geom)
        start["markers_mm"]["arm_tip"] = (
            tip * (1 - cfg["tip_extension_mm"] / np.linalg.norm(tip))
        ).tolist()
        self.program = rp.Program(cfg, start)
        # Inverse fit uses a smooth prior. A single ball cannot measure curvature.
        best = None
        for attempt in range(7):
            initial = self.program.initialize(Arm(self.target))
            residual = tip - ball(initial["poses"], cfg)[-1]
            distance = np.linalg.norm(residual)
            if not np.isfinite(distance):
                raise ValueError("Invalid simulated rest position.")
            if best is not None and distance >= best[0]:
                break
            best = distance, self.program.bends, self.program.error
            if distance < 0.8 or attempt == 6:
                break
            start["markers_mm"]["arm_tip"] = (
                np.array(start["markers_mm"]["arm_tip"]) + residual * 0.85
            ).tolist()
            self.program.bends, self.program.error = rp.rest_fit(cfg, start)
        _, self.program.bends, self.program.error = best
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
        if not np.isfinite(bias):
            raise ValueError("Invalid simulated rest position.")
        if friction == 1:
            self.bias = bias
            self.rest = (initial["poses"][-1, :, :3] * 1000).round(2).tolist()
        return arm

    def simulate(self, angles, side, *, stride=1, friction=1, unwind=()):
        table, tr = tension(self.cfg, angles, unwind)
        return self.verify(table, tr, side, stride, friction)

    def verify(self, table, tr, side, stride, friction, *, safety_only=False):
        arm = self.base.fork() if friction == 1 else self.initialize(friction)
        sim = trace(arm, rp.motor_forces(table), stride)
        return self.assess(table, tr, sim, arm.target, side, stride, safety_only=safety_only)

    def assess(self, table, tr, sim, target, side=None, stride=1, *, safety_only=False):
        """Check a completed motor rollout, including its release, without rerunning it."""
        poses = sim["poses"]
        tip = ball(poses, self.cfg)
        spacing = rig.check_point_path(tip, self.geom)
        offset = tip - self.center
        x = offset @ self.axis
        radial = np.linalg.norm(offset - x[:, None] * self.axis, axis=1)
        clearance = np.hypot(
            np.maximum(0, radial - rig.radius(self.cfg["cylinder"])),
            np.maximum(0, abs(x) - self.cfg["length_mm"] / 2),
        ).min()
        extended = poses.copy()
        extended[:, -1, :3] = tip / 1000
        margins = {}
        warnings = []
        via = np.zeros(len(poses), dtype=bool)
        for path in (extended, poses):
            arm_margins = {}
            try:
                crossing = r20.check_path(path, self.geom, self.cfg, RADII, margins=arm_margins)
                if path is extended:
                    via = crossing
            except ValueError as exc:
                if not tr.get("operator_review"):
                    raise
                warnings.append(str(exc))
            for key, gap in arm_margins.items():
                margins[key] = min(margins.get(key, gap), gap)
        k = 4 // stride
        prep = tr.get("prepare_ticks", 0) * k
        if prep and sim["gap_mm"][:prep].min() < 1:
            warnings.append("Preparation would contact the cylinder.")
        h, j = tr["hold"] * k, tr["release"] * k
        # Single attempts record cylinder overlap and release quality in outcome().
        if not np.all(sim["separation_mm"] > 0):
            if not tr.get("operator_review"):
                raise ValueError("Predicted arm self-contact")
            warnings.append("Predicted arm self-contact")
        if tr.get("operator_review"):
            tr["simulation_notes"] = list(dict.fromkeys(warnings))
        if safety_only:
            return
        active = sim["active"][:j]
        when = np.flatnonzero(active.any(1))
        if not len(when):
            # Only a specified goal can be attempted without any contact.
            if not self.goal:
                raise ValueError("No predicted contact")
            if stride != 1:
                return 0
            p = outcome(target, sim, tr, Goal(*self.goal))
            p.update(winding=0, turn=0, side=None, via_tip=bool(via[:h].any()),
                     contact_station_mm=None, first_tangent_deg=None,
                     first_contact_height_mm=None, hold_height_mm=None,
                     marker_spacing_mm=spacing, ball_clearance_mm=float(clearance),
                     guard_mm=margins)
            tr.update(uuid=str(uuid4()), goal_id=str(uuid4()), repetition=1,
                      approach=None, prediction=p, goal=self.goal)
            return table, tr, poses
        xyz = sim["contact"][:j, :, :3] * 1000 - self.center
        i = when[0]
        first = float((xyz[i, active[i]] @ self.up).mean())
        positive, negative = ("left", "right") if self.vertical else ("top", "bottom")
        if side is None:
            side = positive if first > 0 else negative
        sign = 1 if side == positive else -1
        if first * sign <= 0 and not tr.get("operator_review"):
            raise ValueError("Wrong side")
        held = xyz[h:][active[h:]]
        height = float(np.median(held @ self.up)) if held.size else None
        if not self.goal and height is not None and height * sign < 0:
            raise ValueError("Wrong hold side")
        count = int(active[h:].sum(1).min())
        station = float(
            np.median((held if held.size else xyz[i, active[i]]) @ self.axis)
        )
        turns = sim["turn_deg"][h:j]
        winding = 1 if turns.min() > 0 else -1 if turns.max() < 0 else 0
        # Even a single contact gives a local tangent. It cannot verify wrap.
        endpoints = poses[i, :, :3]
        tangents = np.diff(endpoints, axis=0, prepend=np.zeros((1, 3)))
        along = (tangents[active[i]] @ self.axis) / LENGTHS[active[i]]
        angle = float(np.rad2deg(np.arccos(np.clip(along.mean(), -1, 1))))
        score = (
            10 * count
            + first * sign
            + min(6, min(margins.values(), default=0))
            + abs(sim["turn_deg"][h:j]).min() / 8
            - rig.spacing_penalty(spacing)
        )
        if self.goal:
            d, z, a = self.goal
            score -= abs(station - z) * 0.5 + abs(angle - a) * 0.25
            if count >= 2 and d != winding:
                score -= 20
        if stride != 1:
            return score
        goal = self.goal or [winding or 1, station, angle]
        rig.check_goal(self.cfg, goal)
        p = outcome(target, sim, tr, Goal(*goal))
        p.update(
            winding=winding,
            turn=float((winding * turns).min()),
            side=contact_side(sim, h, j, self.center,
                              r20.approach_normal(self.geom, self.cfg["length_mm"]), self.axis),
            contact_station_mm=station,
            first_tangent_deg=angle,
            guard_mm=margins,
            via_tip=bool(via[:h].any()),
            first_contact_height_mm=None if self.vertical else first,
            hold_height_mm=None if self.vertical else height,
            first_contact_lateral_mm=first if self.vertical else None,
            ball_clearance_mm=float(clearance),
            marker_spacing_mm=spacing,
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

    def optimize(self, selected, plan_id, index, progress):
        """Fit the selected route to measured rest and verify the physical table."""
        from trajectory import Motion

        start = perf_counter()
        motion = Motion.from_trial(selected)
        nominal = selected["prediction"]
        self.goal = selected.get("goal") or [
            nominal["winding"], nominal["axial_mm"], nominal["angle_deg"]
        ]
        rig.check_goal(self.cfg, self.goal)
        frames = np.asarray(selected["frames"], float)
        if (frames.shape != ((int(motion.ticks[-1]) + 2) // 3, len(LENGTHS), 3)
                or not np.isfinite(frames).all()):
            raise ValueError("Invalid preview frames. Replan before deploying.")
        progress("Checking preparation and grasp together from the measured rest…")
        target_tip = ball(frames[:1] / 1000, self.cfg)[0]
        delta = target_tip - self.geom["markers_mm"]["arm_tip"]
        heading = float(np.degrees(np.arctan2(delta[1], delta[0])))
        preparations = [(heading, 0.0)]
        if np.linalg.norm(delta) > 2:
            preparations.extend(
                (heading + offset, effort)
                for offset in (0, -45, 45)
                for effort in (0.45, 1.05)
            )

        def fit(candidate):
            variant, scale, direction, effort = candidate
            table, tr = retime(self.cfg, variant, scale)
            table, tr = prepend_preparation(self.cfg, table, tr, direction, effort)
            try:
                self.verify(table, tr, None, 4, 1)
                return distance(table, tr, variant, scale)
            except ValueError as error:
                return str(error)

        # Compare at corresponding points of the original sequence. A long
        # slew-limited ramp must not dominate the score for the grasp itself.
        def distance(table, tr, variant, scale):
            table, tr, poses = self.verify(table, tr, None, 1, 1)
            ticks = np.interp(np.arange(len(frames)) * 3 + 1, motion.ticks, tr["knots"])
            actual = poses[(ticks * 4).astype(int), :, :3] * 1000
            squared = np.sum((actual - frames) ** 2, axis=2)
            held = (ticks >= tr["hold"]) & (ticks < tr["release"])
            if not held.any():
                raise ValueError("No matching hold in the selected motion.")
            rms = float(np.sqrt(squared.mean()))
            hold = float(np.sqrt(squared[held].mean()))
            before = float(np.linalg.norm(delta))
            end = tr["prepare_ticks"] * 4
            after = before
            if end:
                prepared = ball(poses[end - 1:end], self.cfg)[0]
                after = float(np.linalg.norm(prepared - target_tip))
                if after >= before:
                    raise ValueError("Preparation did not improve the starting pose.")
            tr["source"] = dict(
                plan_id=plan_id, index=index, fit=selected.get("fit", "vfp"),
                ticks=variant.ticks.tolist(), effort_n=variant.effort.tolist(),
                start_error_mm=before, prepared_error_mm=after,
                scale=scale, rms_mm=rms, hold_rms_mm=hold,
            )
            p = tr["prediction"]
            penalty = rig.spacing_penalty(p["marker_spacing_mm"])
            penalty += max(0, -p["guard_mm"].get("tip band", 0))
            score = rms + 2 * hold + 0.5 * after + penalty + end / (4 * rig.RATE)
            rank = attempt_rank(tr, self.goal, score)
            return rank, table, tr, poses

        # Steer the initial sweep by sharing tension with adjacent guides.
        # Leave closure, release and the knot sequence intact.
        options = [(motion, scale, *prep) for prep in preparations for scale in (1.0, 0.92, 0.8)]
        for shift in (-1, 1):
            for fraction in (0.2, 0.35, 0.5):
                effort = motion.effort.copy()
                sweep = effort[1:min(3, motion.release - 1)]
                sweep += fraction * (np.roll(sweep, shift, axis=1) - sweep)
                options.append((replace(motion, effort=effort), 1.0, *preparations[0]))
        if "bend_knots_N_deg" in selected and motion.release >= 5:
            for sign in (-1, 1):
                for shifts in ((20, 20, 0), (20, 35, -15), (15, 30, -10)):
                    vectors = np.array(selected["bend_knots_N_deg"], float)
                    vectors[1:4, 1] += sign * np.array(shifts)
                    variant = replace(motion, effort=pulls(vectors))
                    options.append((variant, 1.0, *preparations[0]))
                    if shifts == (20, 35, -15) and len(preparations) > 1:
                        # Recheck the combined path. A counterbend can clear
                        # entry but still bring the tip too close on release.
                        for offset in (-30, 0, 30, 45):
                            options.append((variant, 1.0, round(heading / 15) * 15 + offset, 1.9))
        reason = None
        rng = np.random.default_rng(18)
        finer = [(motion, scale, *prep) for prep in preparations for scale in (0.96, 0.88, 0.84)]
        if len(preparations) > 1:
            finer.extend((motion, 1.0, round(heading / 15) * 15 + offset, 1.9)
                         for offset in (-30, -15, 0, 15, 30))
        finer.extend((motion.vary(rng, 2.0), 1.0, *prep) for prep in preparations for _ in range(2))
        fallback = []
        for label, batch in (("Checking preparation and grasp", options),
                             ("Fine-tuning selected plan", finer)):
            ranked = []
            with ThreadPoolExecutor(4) as pool:
                for i, candidate in enumerate(pool.map(fit, batch), 1):
                    progress(f"{label} · {i} / {len(batch)}")
                    if isinstance(candidate, str):
                        reason = reason or candidate
                    elif candidate[0][0]:
                        fallback.append(candidate)
                    else:
                        ranked.append(candidate)
            if batch is finer:
                ranked.extend(fallback)
            for _, table, tr, poses in sorted(ranked, key=lambda row: row[0]):
                progress("Checking marker clearance, hold and release at 240 Hz…")
                try:
                    for friction in (0.99, 1.01):
                        self.verify(table, tr, None, 1, friction, safety_only=True)
                    for speed in (0.9, 1.1):
                        self.check_rate(table, tr, speed)
                    return self.pid_job(table, tr, poses, start)
                except ValueError as exc:
                    reason = str(exc)
                    continue
        raise ValueError(f"No verified motion for plan {index + 1}. {reason}")

    def pid_job(self, table, tr, poses, start):
        return self.package(table, tr, poses, start, pid=True)

    def check_rate(self, table, tr, speed):
        """Check both extremes of the allowed approach timing in the twin."""
        h = tr["hold"]
        samples = np.arange(0, h, speed)
        ramp = np.column_stack(
            [np.interp(samples, np.arange(len(table)), col) for col in table.T]
        )
        shifted = dict(tr, hold=len(ramp), release=tr["release"] + len(ramp) - h,
                       prepare_ticks=int(np.ceil(tr.get("prepare_ticks", 0) / speed)),
                       stop=len(table) + len(ramp) - h)
        self.verify(np.vstack((ramp, table[h:])), shifted, tr["approach"], 1, 1,
                    safety_only=self.goal is not None)

    def plan(self, side, workers, progress):
        if side not in ("top", "bottom"):
            raise ValueError("Choose an approach from above or below.")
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

        # Try a small R20 family first. These are bend directions, never
        # pre-approved commands. Refit and verify from this snapshot each time.
        routes = [((a, b), (), 0, 0) for a, b in (
            (-50, -90), (-54, -85), (-45, -85), (-40, -90), (-55, -80), (-40, -70)
        )]
        if side == "top":
            # First lift beyond the free end, then rotate over the barrel.
            # Passive unloading here can leave a curved arm on the cylinder.
            # A shallower initial bend gives more room at the tip post for
            # the nearly horizontal placement. Keep the wider sweeps as backups.
            routes = [
                ((-145, -75, -120, -60, 70, 90), (-60, -100, -155, 155, 120), 0, 0)
            ] + [
                ((-153, sweep, -120, -60, 70, close), (-60, -100, -155, 155, 120), 0, 0)
                for sweep in (-70, -60, -80, -90, -100)
                for close in (90, 80, 100, 110, 120)
            ]
        else:
            # A previous overhand sweep can leave the tip high. Test a
            # counterbend and return to preload before the underside pull.
            routes.extend(
                (pair, (), 120, effort)
                for effort in (2.4, 2.1)
                for pair in ((-40, -80), (-50, -90), (-54, -85))
            )
        routes.extend((angles, (), 0, 0) for angles in candidates)

        def evaluate(route, stride):
            angles, unwind, heading, effort = route
            table, tr = tension(self.cfg, angles, unwind)
            table, tr = prepend_preparation(self.cfg, table, tr, heading, effort)
            return self.verify(table, tr, side, stride, 1)

        def score(route):
            try:
                return evaluate(route, 4), route
            except ValueError:
                return None

        with ThreadPoolExecutor(max_workers=workers) as pool:
            for i in range(0, len(routes), workers):
                progress(f"Checking {side} routes · {i+1} / {len(routes)}")
                ranked = filter(None, pool.map(score, routes[i:i+workers]))
                for _, route in sorted(ranked, reverse=True):
                    progress("Verifying approach and release at 240 Hz…")
                    try:
                        table, tr, poses = evaluate(route, 1)
                        for speed in (0.9, 1.1):
                            self.check_rate(table, tr, speed)
                        for friction in (0.99, 1.01):
                            self.verify(table, tr.copy(), side, 1, friction)
                        return self.pid_job(table, tr, poses, start)
                    except ValueError:
                        continue
        raise ValueError(
            f"No verified {side} approach in {len(routes)} routes for the measured pose."
        )

    def package(self, table, tr, poses, start, *, pid=False):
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
        if pid:
            job["schema"] = rig.POINT_PID
            job["tip_reference_mm"] = ball(poses[3::4], self.cfg).round(4).tolist()
        rig.validate(job)
        return job, poses
