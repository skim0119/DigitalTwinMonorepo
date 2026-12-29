"""Simulation-only grasp planning. No HTTP session, recording or hardware control."""

from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

import numpy as np

import cylinder_r20
import free_grasp
import guided_cem
import motion
import pathway
import preview
import rig
import rrt
import rrt_plot
import twin_compute
import waypoints
from batch import outcome
from goals import Goal, observe_trace
from path_rollout import HZ, NEWTONS_PER_KGF, REST, SUB, controls
from plant import RADII, Arm
from policy import MAPPING
from rig_plan import scene


DEFAULT_ALGORITHM = "rrt_cem"
AUTONOMOUS = {
    DEFAULT_ALGORITHM: rrt.hybrid,
    "rrt": rrt.search,
    "rrt_coverage": rrt.coverage,
    "rrt_free": free_grasp.search,
}


class Search(pathway.Study):
    """One direction in a fixed scene. Each instance owns its simulation history."""

    def __init__(self, cfg, geom, host, sign, goal, progress, *, checkpoint=lambda: None):
        self.checkpoint = checkpoint
        self.host, self.sign, self.goal = host, sign, goal
        self.cfg, self.geom = cfg, geom
        self.log = []
        self._progress = progress
        self.search_preview = None
        self.tree_plot = None
        self.ref = dict(cfg=cfg, geom=geom)
        axis = np.array(geom["axis"])
        normal = cylinder_r20.approach_normal(geom, cfg["length_mm"])
        self.yaw = np.arctan2(normal[1], normal[0]) - np.pi / 2
        self.mirror = np.cross(axis, normal)[2] < 0
        self.vertical = preview.upright(axis)
        self.family = 1 if self.vertical else (-sign if self.mirror else sign)

    def progress(self, message):
        if self._progress is not None:
            direction = "CW" if self.sign < 0 else "CCW"
            self._progress(f"{direction} · {message}")

    def orient(self, path):
        # Rotate guide loads to the horizontal bearing of the finite barrel.
        out = path.copy()
        offset = self.yaw * 3 / np.pi
        u = np.arange(6) - offset
        reflect = self.sign < 0 if self.vertical else self.mirror
        if reflect:
            u = 3 - u
        for row in out:
            row[:6] = np.interp(u, np.arange(6), row[:6], period=6)
        return out

    def goal_cost(self, trace):
        if not self.goal:
            return 0
        if "grasp" not in trace:
            return 150
        return float(min(150, abs(trace["grasp"] - self.goal[1:]) @ [1.5, 1.0]))

    def timed(self, path):
        out = path.copy()
        if self.cfg["speed"] != 1:
            _, ends = controls(path)
            out[:, 6] = np.ceil(np.diff([0, *ends]) / SUB / self.cfg["speed"]) / rig.RATE
        return out

    def run(self, label, paths, backward=False, full=False, *, freeze_knot=None, resume=None):
        self.progress(f"{label} · {len(paths)} simulations")
        if not backward and not full:
            paths = [self.timed(path) for path in paths]
        return super().run(label, paths, backward, full, freeze_knot=freeze_knot,
                           resume=resume, checkpoint=self.checkpoint)

    def accepts(self, report, trace):
        return (
            pathway.held(report)
            and "grasp" in trace
            and np.all(np.abs(trace["grasp"] - self.goal[1:]) <= 5)
        )

    def search(self, algorithm=DEFAULT_ALGORITHM):
        """Fit a terminal posture and run an autonomous strategy for this winding."""
        if algorithm == "guided_cem":
            raise ValueError("Select waypoint poses in the guided planner.")
        if not isinstance(algorithm, str) or algorithm not in AUTONOMOUS:
            raise ValueError("Choose an available planning algorithm.")
        free = algorithm == "rrt_free"
        if free and self.goal:
            raise ValueError("Free grasp needs an empty goal list.")
        compact = bool(self.goal)
        self.progress("Finding a tendon-supported posture")
        result = twin_compute.compute(
            self.host,
            "posture",
            self.cfg,
            self.geom,
            1,
            self.progress,
            checkpoint=self.checkpoint,
            sign=self.sign,
            rounds=3,
            requests=[self.goal] if self.goal else None,
            compact=compact,
            **({"diverse": True} if free else {}),
        )
        if free:
            self.load_refs = refs = result["references"]
        else:
            refs = result["choices"][0] if self.goal else [result]
        self.targets = [np.array(row["pose"])[:, :3] * 1000 for row in refs]
        if algorithm == "rrt_cem" and self.search_preview:
            self.tree_plot = rrt_plot.TreePlot(self.targets, refs, self.search_preview)
        self.target = self.targets[0]
        ref = refs[0]
        self.ref.update(q=ref["q"], force_n=ref["force_n"], audit=dict(hold=ref["report"]))
        solve = AUTONOMOUS[algorithm]
        self.knot_cache = not getattr(self, "block_only", False)
        return solve(self)

    def release(self, path):
        if len(getattr(self, "waypoint_targets", ())) > 1:
            return guided_cem.reverse_release(self, path)
        # One simultaneous slew-limited ramp to preload, then settle.
        return_path = self.timed(np.vstack([path, [*REST, 0.0], [*REST, 3.0]]))
        return self.evaluate([return_path], release_knot=len(path))

    def evaluate(self, paths, *, release_knot):
        """Replay full candidates and select the best verified return."""
        traces = self.run("Verifying motion and release", paths, full=True)
        return self._select_replay(paths, traces, release_knot)

    def replay_profile(self, trial, table):
        """Simulate the applied 60 Hz motor samples without replanning ramps."""
        self.progress("Simulating applied forces")
        trace, = super().run("Applied profile", [table], full=True, replay=True,
                             checkpoint=self.checkpoint)
        profile = trial.get("profile") or motion.profile(trial)
        # Table replay returns one interval. Restore the command boundaries
        # for scoring using exclusive physics ticks, including initial preload.
        trace["ends"] = (np.asarray(profile["ticks"][1:]) + 1) * SUB
        arm = Arm(scene(self.cfg, self.geom), fit=self.cfg["simulation_fit"])
        revised, sim = self._assess_replay(
            arm, np.asarray(trial["path_kgf"]), trace, profile["release"], profile=profile
        )
        if trial.get("profile_edited") or trial.get("fixed_timing"):
            revised["fixed_timing"] = True
        if self.cfg.get("point_tip"):
            revised["_trace"] = sim
        return revised

    def check_direct_return(self, path, release_knot):
        """Return the full replay and the state at the end of its hold."""
        traces = self.run(
            "Verifying motion and release", [path], full=True, freeze_knot=release_knot
        )
        checkpoint = traces[0].pop("held_origin")
        return self._select_replay([path], traces, release_knot), checkpoint

    def _select_replay(self, paths, traces, release_knot):
        arm = Arm(scene(self.cfg, self.geom), fit=self.cfg["simulation_fit"])
        best = None
        for path, trace in zip(paths, traces, strict=True):
            trial, sim = self._assess_replay(arm, path, trace, release_knot)
            rank = motion.return_rank(trial)
            if best is None or rank < best[0]:
                best = rank, trial, sim
        if best is None:
            raise ValueError("Provide at least one trajectory for verification.")
        _, selected, trace = best
        if self.cfg.get("point_tip"):
            # Internal only. Planner consumes this before serializing the browser response.
            selected["_trace"] = trace
        return selected

    def _check_motion(self, trial, trace, prediction, release):
        """Check wrap, drift, contact limits, unloading and route clearance."""
        issues = []
        if not prediction["wrapped"]:
            issues.append("Requested wrap missed")
        elif self.goal and getattr(self, "waypoint_targets", None) and not prediction["matched"]:
            issues.append("Grasp outside requested position or angle")
        drift = np.linalg.norm(
            trace["xyz"][release * SUB - HZ : release * SUB] - trace["xyz"][release * SUB - 1],
            axis=-1,
        ).max()
        prediction["hold_drift_mm"] = float(drift)
        if drift > 2:
            issues.append(f"Hold drift {drift:.1f} mm")
        if not prediction["admissible"]:
            issues.append("Overlap limit exceeded")
        if not prediction["rest"]["ready"]:
            issues.append("Release incomplete")
        trial["route_clear"] = True
        if "r20_side_z_mm" in self.cfg:
            try:
                cylinder_r20.check_path(trace["poses"], self.geom, self.cfg, RADII)
            except ValueError as exc:
                trial["route_clear"] = False
                issues.append(str(exc))
        return issues

    def _assess_replay(self, arm, path, trace, release_knot, *, profile=None):
        """Score the full 240 Hz replay and report the commanded 60 Hz boundaries."""
        sim = observe_trace(arm, trace["kgf"] * NEWTONS_PER_KGF, 1, trace["poses"], trace["normal"])
        ticks = trace["ends"] // SUB
        release = int(ticks[release_knot - 1]) - 1
        trial = dict(start=0, hold=release - rig.RATE, release=release, stop=int(ticks[-1]))
        goal = self.goal or [self.sign, 0, 90]
        prediction = outcome(arm.target, sim, trial, Goal(*goal))
        # Preload alone does not undo plastic deformation or free a snag.
        start_mm = np.asarray(self.start)[:, :3] * 1000
        final_mm = trace["xyz"][-1]
        prediction["rest"].update(
            return_rms_mm=float(pathway.rms(final_mm, start_mm)),
            return_tip_mm=float(np.linalg.norm(final_mm[-1] - start_mm[-1])),
        )
        turn = sim["turn_deg"][(release - rig.RATE) * SUB : release * SUB]
        sign = 1 if turn.min() > 0 else -1 if turn.max() < 0 else 0
        normal = cylinder_r20.approach_normal(self.geom, self.cfg["length_mm"])
        prediction.update(
            winding=sign,
            turn=float(abs(turn).min()) if sign else 0,
            side=preview.contact_side(
                sim,
                (release - rig.RATE) * SUB,
                release * SUB,
                np.asarray(self.geom["center_mm"]),
                normal,
                self.geom["axis"],
            ),
        )
        if not self.goal:
            prediction["success"] = None
        issues = self._check_motion(trial, trace, prediction, release)
        if not self.goal and prediction["axial_mm"] is not None:
            goal = [self.sign, prediction["axial_mm"], prediction["angle_deg"]]
        if not self.goal and "r20_side_z_mm" in self.cfg:
            goal[1] = float(
                np.clip(goal[1], -self.cfg["length_mm"] / 2 + 1, self.cfg["length_mm"] / 2 - 11)
            )
        if getattr(self, "targets", None):
            target = self.targets[0]
            end = trace["xyz"][release * SUB - 1]
            trial.update(
                terminal_mm=target.tolist(), terminal_rms_mm=float(pathway.rms(end, target))
            )
        trial.update(
            goal=goal,
            fit=arm.fit,
            speed=self.cfg["speed"],
            prediction=prediction,
            path_kgf=path.tolist(),
            path_ok=not issues,
            path_note=" · ".join(issues) or "Wrap and release simulated",
            frames=preview.frames(trace["poses"], trial),
        )
        trial["profile"] = profile or motion.profile(trial)
        if self.tree_plot:
            trial["rrt_graph"] = self.tree_plot.finish(path, trace, release_knot, trial["path_ok"])
        guided = getattr(self, "waypoint_targets", None)
        if getattr(self, "load_refs", None) or guided:
            if guided:
                trial.update(guided_cem.return_passes(trace, guided, release_knot))
                # Report errors from the full replay, including all material history.
                trial.update(guided_cem.match(trace, guided, release_knot - 1, release * SUB))
                if hasattr(self, "terminal_load"):
                    trial["approach_cost"] = guided_cem.verified_loss(
                        self, path, trace, trial, release_knot
                    )
                if trial["terminal_rms_mm"] > waypoints.FINAL_MM:
                    trial["path_ok"] = False
                    trial["path_note"] += " · Final shape outside tolerance"
            if prediction["approach_gap_mm"] <= 3:
                trial["path_ok"] = False
                trial["path_note"] = "Insufficient initial clearance"
            prediction["success"] = trial["path_ok"]
            if not self.goal:
                prediction["matched"] = None
            trial["hold_xyz_mm"] = trace["xyz"][release * SUB - HZ : release * SUB].mean(0).tolist()
            trial["hold_motor_kgf"] = free_grasp.signature(self.cfg, trial)[0].tolist()
        return trial, sim


def compute_grasp(cfg, geom, server, progress, requested, *, checkpoint=lambda: None):
    """Solve the supported posture independently of the route from preload."""
    rig.check_goal(cfg, requested)
    winding = int(requested[0])
    cfg = dict(cfg)
    waypoints.limits(cfg)
    study = Search(cfg, geom, server, winding, requested, progress)
    study.knot_cache = True
    checkpoint()
    start = perf_counter()
    study.run("Loading preload posture", [np.array([[*REST, 0.0]])])
    loaded = perf_counter()
    checkpoint()

    ideal = waypoints.ideal_posture(cfg, geom, requested)
    fitted = perf_counter()
    checkpoint()
    ref = waypoints.optimize_hold(
        cfg, geom, server, study.progress, requested, ideal, checkpoint=checkpoint
    )
    solved = perf_counter()
    measured = [ref["report"][key] for key in ("axial_mm", "angle_deg")]
    matched = all(x is not None and abs(x - y) <= 5 for x, y in zip(measured, requested[1:]))
    motor = np.empty(6)
    motor[list(MAPPING)] = np.asarray(ref["force_n"]) / NEWTONS_PER_KGF
    goal = dict(
        motor=motor.tolist(),
        final=True,
        grasp_timing=dict(
            preload_s=loaded - start,
            geometry_s=fitted - loaded,
            actuation_s=solved - fitted,
            total_s=solved - start,
            stages=ref.get("stages", []),
        ),
        xyz=(np.asarray(ref["pose"])[:, :3] * 1000).tolist(),
        held=bool(ref["held"]),
        matched=bool(matched),
        measured=measured,
        ideal=ideal["xyz"],
        rms=ref["rms"],
    )
    waypoints.decode([goal], study)
    return dict(start=(np.asarray(study.start)[:, :3] * 1000).tolist(), goal=goal)


def preview_waypoint(cfg, geom, server, progress, points, final):
    """Preview intermediate poses in free space and final holds with contact."""
    if not final:
        # The solver requires a cylinder. Keep it beyond the arm's reach
        # throughout preload and every ramp without changing the editor scene.
        geom = dict(geom, center_mm=[1000.0 + cfg["length_mm"], 0.0, 0.0])
    study = Search(dict(cfg), geom, server, 1, None, progress)
    study.knot_cache = True
    path, _ = waypoints.decode(points, study, preview=True)
    if final:
        path = waypoints.with_hold(path, cfg["speed"])
    (trace,) = study.run("Previewing linear motor ramps", [path])
    valid = rrt.reachable(study, path, trace) is not None
    return dict(
        xyz=trace["xyz"][-1].round(3).tolist(),
        clear=valid,
        turn=float(trace["turn"][-1]),
        elapsed=len(trace["turn"]) / HZ,
    )


def plan(cfg, geom, server=None, progress=None, algorithm=DEFAULT_ALGORITHM, *,
         checkpoint=lambda: None, preview=None):
    """Plan from a fixed scene locally or on selected twins.

    cfg holds goals in winding, axial mm and angle degrees. Guided CEM also
    consumes ordered waypoints ending in the simulated grasp. Each returned
    trial includes its motor profile, predicted outcome and replay frames.
    """
    start = perf_counter()
    winding = 0
    if algorithm == "rrt_free":
        cfg = dict(cfg, goals=[])
        winding = cfg.pop("free_winding", 0)
        if type(winding) is not int or winding not in (-1, 0, 1):
            raise ValueError("Choose either direction, clockwise or counterclockwise.")
    goal = next(iter(cfg["goals"]), None)
    signs = [int(goal[0])] if goal else [-1, 1]
    if winding:
        signs = [winding]
    hosts = server if isinstance(server, list) else [server]
    if not 1 <= len(hosts) <= 8:
        raise ValueError("Select one to eight digital twins.")
    for host in hosts:
        if host is not None:
            twin_compute.check_host(host)
    if algorithm == "guided_cem":
        if len(cfg["goals"]) != 1:
            raise ValueError("Choose one grasp goal.")
        rig.check_goal(cfg, goal)
        winding = int(goal[0])
        cfg = dict(cfg)
        points = cfg.pop("waypoints", None)
        waypoints.limits(cfg)
        study = Search(cfg, geom, server, winding, goal, progress, checkpoint=checkpoint)
        study.search_preview = preview
        return guided_cem.search(study, points)

    def solve(index):
        try:
            workers = hosts[index :: len(signs)] or hosts[:1]
            host = workers if len(workers) > 1 else workers[0]
            study = Search(cfg, geom, host, signs[index], goal, progress, checkpoint=checkpoint)
            study.search_preview = preview
            trial = study.search(algorithm)
            return study.solutions if algorithm == "rrt_free" else [trial]
        except ValueError as exc:
            return str(exc)

    with ThreadPoolExecutor(min(len(hosts), len(signs))) as pool:
        results = list(pool.map(solve, range(len(signs))))
    groups = [group for group in results if isinstance(group, list)]
    if algorithm == "rrt_free":
        # Keep pairwise differences indexed within each winding family.
        groups.sort(key=lambda group: free_grasp.quality(group[0]), reverse=True)
    rows = [r for group in groups for r in group]
    if not rows:
        raise ValueError(" · ".join(results))
    if any(isinstance(r, str) for r in results):
        rows[0]["path_note"] += " · Other direction unavailable"
    result = dict(
        trials=rows, speed=cfg["speed"], elapsed_s=perf_counter() - start, algorithm=algorithm
    )
    if algorithm == "rrt_cem":
        result["search_settings"] = dict(vars(rrt.HYBRID_BUDGET))
    if algorithm == "rrt_free":
        result["free_winding"] = winding
    return result
