"""Shared grasp search, motor verification and browser adapter. No hardware access."""
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

import numpy as np

import cylinder_r20
import free_grasp
import pathway
import preview
import rig
import rrt
import twin_compute
from batch import outcome
from goals import Goal, observe_trace
from path_rollout import HZ, NEWTONS_PER_KGF, REST, SUB, command_table, controls
from plant import Arm
from policy import MAPPING
from rig_plan import scene


def return_rank(trial):
    """Compare only releases of the same grasp, using the fitted starting shape."""
    p = trial["prediction"]
    rest = p["rest"]
    return (not trial["route_clear"], not trial["path_ok"], not p["admissible"], not rest["ready"],
            rest["return_rms_mm"] + .25 * rest["return_tip_mm"], trial["stop"])


def motor_table(cfg, trial):
    """Use the exact absolute guide commands selected on the server."""
    if cfg["speed"] != trial["speed"]:
        raise ValueError("Speed changed. Plan again at the new speed.")
    table, ends = command_table(trial["path_kgf"])
    # Commands are indexed from zero, rollout boundaries are exclusive.
    ticks = ends // SUB - 1
    if (table.max() > cfg["target_limit_kgf"] + 1e-9 or
            abs(np.diff(table, axis=0)).max()*rig.RATE > cfg["slew_kgf_s"] + 1e-9):
        raise ValueError("Selected motion exceeds the experiment limits.")
    return table, dict(start=0, hold=trial["hold"], release=trial["release"],
                       stop=len(table), knots=[0, *ticks.tolist()])


def profile_table(trial):
    # Drafts keep the original knot times even when a ramp exceeds rig limits.
    return command_table(trial["path_kgf"], fixed_timing=trial.get("profile_edited", False))


def profile(trial):
    table, ends = profile_table(trial)
    ticks = [0, *(ends//SUB-1).tolist()]
    return dict(ticks=ticks, values=table[ticks].tolist(), release=ticks.index(trial["release"]),
                locked=[0, len(ticks)-2, len(ticks)-1], floor=0,
                peak=rig.POINT_TARGET, slew=rig.POINT_SLEW*trial["speed"])


def edited_path(trial, values):
    """Accept only motor-order knot edits, preserving the simulated timing."""
    p = profile(trial)
    old = np.asarray(p["values"])
    new = np.asarray(values, dtype=float)
    if new.shape != old.shape or not np.isfinite(new).all() or new.min() < 0 or new.max() > p["peak"]:
        raise ValueError("Invalid tendon targets.")
    k = p["release"]
    if np.any(new[p["locked"]] != old[p["locked"]]) or np.any(new[k] != new[k-1]):
        raise ValueError("Keep preload fixed and hold targets linked.")
    path = np.array(trial["path_kgf"], dtype=float)
    path[:, :6] = new[1:, MAPPING]
    path[:, 6] = np.diff(p["ticks"]) / rig.RATE
    return path


class Search(pathway.Study):
    def __init__(self, cfg, geom, host, sign, goal, progress):
        self.host, self.sign, self.goal = host, sign, goal
        self.cfg, self.geom = cfg, geom
        self.log = []
        self.progress = lambda message: progress(("CW" if sign < 0 else "CCW")+" · "+message)
        self.ref = dict(cfg=cfg, geom=geom)
        axis = np.array(geom["axis"])
        normal = cylinder_r20.approach_normal(geom, cfg["length_mm"])
        self.yaw = np.arctan2(normal[1], normal[0])-np.pi/2
        self.mirror = np.cross(axis, normal)[2] < 0
        self.vertical = preview.upright(axis)
        self.family = 1 if self.vertical else (-sign if self.mirror else sign)

    def orient(self, path):
        # Rotate guide loads to the horizontal bearing of the finite barrel.
        out = path.copy()
        offset = self.yaw * 3 / np.pi
        u = np.arange(6)-offset
        if (self.sign < 0 if self.vertical else self.mirror):
            u = 3-u
        for row in out:
            row[:6] = np.interp(u, np.arange(6), row[:6], period=6)
        return out

    def goal_cost(self, trace):
        if not self.goal:
            return 0
        if "grasp" not in trace:
            return 150
        return float(min(150, abs(trace["grasp"]-self.goal[1:]) @ [1.5, 1.]))

    def save(self, name, data):
        # Web requests keep transient search results in memory.
        pass

    def timed(self, path):
        out = path.copy()
        if self.cfg["speed"] != 1:
            _, ends = controls(path)
            out[:,6] = np.ceil(np.diff([0,*ends])/SUB/self.cfg["speed"])/rig.RATE
        return out

    def run(self, label, paths, backward=False, full=False):
        self.progress(f"{label} · {len(paths)} simulations")
        if not backward and not full:
            paths = [self.timed(path) for path in paths]
        return super().run(label, paths, backward, full)

    def accepts(self, report, trace):
        return (pathway.held(report) and "grasp" in trace
                and np.all(np.abs(trace["grasp"] - self.goal[1:]) <= 5))

    def search(self, algorithm="pathway"):
        if algorithm in ("waypoints", "guided_cem"):
            raise ValueError("Select waypoint poses in the guided planner.")
        if not isinstance(algorithm, str) or algorithm not in ALGORITHMS:
            raise ValueError("Choose an available planning algorithm.")
        free = algorithm == "rrt_free"
        if free and self.goal:
            raise ValueError("Free grasp needs an empty goal list.")
        compact = bool(self.goal)
        self.progress("Finding a tendon-supported posture")
        result = twin_compute.compute(self.host, "posture", self.cfg, self.geom, 1,
                                      self.progress, sign=self.sign, rounds=3,
                                      requests=[self.goal] if self.goal else None, compact=compact,
                                      **({"diverse": True} if free else {}))
        if free:
            self.load_refs = refs = result["references"]
        else:
            refs = result["choices"][0] if self.goal else [result]
        self.targets = [np.array(row["pose"])[:, :3]*1000 for row in refs]
        self.target = self.targets[0]
        ref = refs[0]
        self.ref.update(q=ref["q"], force_n=ref["force_n"], audit=dict(hold=ref["report"]))
        _, solve = ALGORITHMS[algorithm]
        self.knot_cache = algorithm != "pathway" and not getattr(self, "block_only", False)
        trial = solve(self)
        if algorithm in ("pathway", "rrt_cem") and "path_kgf" in trial:
            return self.optimize_release(trial)
        return trial

    def optimize_release(self, baseline):
        """Freeze the winning approach and hold. Only the suffix can change."""
        start = perf_counter()
        boundary = baseline["profile"]["release"]
        prefix = baseline["path_kgf"][:boundary]
        self.progress("Optimizing the return to the starting posture")
        result = twin_compute.compute(self.host, "release_cem", self.cfg, self.geom, 1,
                                      self.progress, prefix=prefix)
        # The worker screens at the motor rate. Recheck the entire motion at
        # 240 Hz, including transitions across the hold and the two end caps.
        paths = [np.asarray(path) for path in result["paths"]]
        if any(not np.array_equal(path[:boundary], prefix) for path in paths):
            raise ValueError("Release search changed the selected grasp")
        candidate = self.evaluate(paths, release_knot=boundary)
        selected = min((baseline, candidate), key=return_rank)
        selected["release_search"] = dict(
            changed=selected is candidate, seconds=perf_counter()-start,
            worker_s=result["seconds"], candidates=result["candidates"],
            machine_rows=result.get("machine_rows", {}),
            baseline=baseline["prediction"]["rest"])
        return selected

    def shooting(self):
        compact = bool(self.goal)
        guide = pathway.unwrap(self, compact=compact)
        population = pathway.approach(self, guide, 3, compact=compact)
        archive = pathway.optimize(self, guide, population, 3 if compact else 4,
                                   np.random.default_rng(18), self.accepts if compact else None)
        if not compact:
            return self.verify(guide, archive[:10])
        trial = self.verify(guide, archive[:6])
        if trial["path_ok"] and trial["prediction"]["success"]:
            return trial
        self.progress("First grasp missed the goal · Checking four more candidates")
        alternate = self.verify(guide, archive[6:10])

        def quality(row):
            p = row["prediction"]
            return (row["path_ok"], p["success"], p["rest"]["ready"], p["admissible"],
                    p["matched"], p["wrapped"], p["min_turn_deg"])

        return max((trial, alternate), key=quality)

    def verify(self, guide, candidates):
        paths = np.array([c["path"] for c in candidates])
        paths[:, -1, 6] = 8
        traces = self.run("Checking extended holds", paths)

        def rank(pair):
            _, t = pair
            score, report = pathway.objective(t, self.sign, pathway.nearest_target(self,t),
                                              guide, self.geom)
            return (bool(self.goal) and self.accepts(report, t),
                    pathway.held(report), score-self.goal_cost(t))

        path, t = max(zip(paths, traces), key=rank)
        if self.goal and rank((path, t))[0]:
            return self.release(path)
        index, first = pathway.contact_segments(t)
        if self.family == 1 or index >= 2:
            variants = pathway.relief(path, index, self.family, orient=self.orient, first_loaded=first)
            if self.goal:
                variants = variants[np.linspace(0, len(variants)-1, 16, dtype=int)]
            runs = self.run("Adjusting contact and holding tension", variants)
            path, t = max([(path, t), *zip(variants, runs)], key=rank)
        return self.release(path)

    def release(self, path):
        # Compare passive unloading with a counterbend before returning to preload.
        closing = path[-1,:6] @ np.exp(1j*np.radians(60*np.arange(6)))
        angle = np.angle(closing, deg=True)+180
        pulses = [(REST, REST), (pathway.pull(angle, 1.4), REST),
                  (pathway.pull(angle, 2.4), REST)]
        if not self.vertical:
            x, y, _ = self.geom["axis"]
            tip = np.degrees(np.arctan2(y, x))
            for offset in (45, 70):
                heading = tip + (-offset if self.mirror else offset)
                pulses.append((pathway.pull(heading, 2.5), pathway.pull(tip, 2.4)))
        paths = [self.timed(np.vstack([path, [*pulse, 0], [*sweep, 0], [*REST, 0], [*REST, 3]]))
                 for pulse, sweep in pulses]
        if getattr(self, "waypoint_targets", None):
            # Test the strong counterbend before spending full rollouts on other exits.
            first = self.evaluate([paths.pop(2)])
            if first["path_ok"] or not first["prediction"]["wrapped"]:
                return first
            return min((first, self.evaluate(paths)), key=return_rank)
        return self.evaluate(paths)

    def evaluate(self, paths, *, release_knot=None):
        traces = self.run("Verifying motion and release", paths, full=True)
        arm = Arm(scene(self.cfg, self.geom), fit=self.cfg["simulation_fit"])
        best = None
        for path, t in zip(paths, traces, strict=True):
            sim = observe_trace(arm, t["kgf"]*NEWTONS_PER_KGF, 1, t["poses"], t["normal"])
            ticks = t["ends"]//SUB
            release = int(ticks[-5 if release_knot is None else release_knot-1])-1
            trial = dict(start=0, hold=release-rig.RATE, release=release, stop=int(ticks[-1]))
            goal = self.goal or [self.sign, 0, 90]
            p = outcome(arm.target, sim, trial, Goal(*goal))
            # Preload alone does not undo plastic deformation or free a snag.
            start_mm = np.asarray(self.start)[:, :3] * 1000
            final_mm = t["xyz"][-1]
            p["rest"].update(return_rms_mm=float(pathway.rms(final_mm, start_mm)),
                             return_tip_mm=float(np.linalg.norm(final_mm[-1]-start_mm[-1])))
            turn = sim["turn_deg"][(release-rig.RATE)*SUB:release*SUB]
            sign = 1 if turn.min()>0 else -1 if turn.max()<0 else 0
            normal = cylinder_r20.approach_normal(self.geom, self.cfg["length_mm"])
            p.update(winding=sign, turn=float(abs(turn).min()) if sign else 0,
                     side=preview.contact_side(sim, (release-rig.RATE)*SUB, release*SUB,
                                               np.asarray(self.geom["center_mm"]), normal, self.geom["axis"]))
            if not self.goal:
                p["success"] = None
            issues = []
            if not p["wrapped"]:
                issues.append("Requested wrap missed")
            elif self.goal and getattr(self, "waypoint_targets", None) and not p["matched"]:
                issues.append("Grasp outside requested position or angle")
            drift = np.linalg.norm(t["xyz"][release*SUB-HZ:release*SUB] -
                                   t["xyz"][release*SUB-1], axis=-1).max()
            p["hold_drift_mm"] = float(drift)
            if drift > 2:
                issues.append(f"Hold drift {drift:.1f} mm")
            if not p["admissible"]:
                issues.append("Overlap limit exceeded")
            if not p["rest"]["ready"]:
                issues.append("Release incomplete")
            trial["route_clear"] = True
            if "r20_side_z_mm" in self.cfg:
                try:
                    cylinder_r20.check_path(t["poses"], self.geom, self.cfg, preview.RADII)
                except ValueError as exc:
                    trial["route_clear"] = False
                    issues.append(str(exc))
            if not self.goal and p["axial_mm"] is not None:
                goal = [self.sign, p["axial_mm"], p["angle_deg"]]
            if not self.goal and "r20_side_z_mm" in self.cfg:
                goal[1] = float(np.clip(goal[1], self.cfg["r20_side_z_mm"]+21,
                                        self.cfg["length_mm"]/2-11))
            if getattr(self, "targets", None):
                target = self.targets[0]
                end = t["xyz"][release*SUB-1]
                trial.update(terminal_mm=target.tolist(), terminal_rms_mm=float(pathway.rms(end,target)))
            trial.update(goal=goal, fit=arm.fit, speed=self.cfg["speed"], prediction=p,
                         path_kgf=path.tolist(), path_ok=not issues,
                         path_note=" · ".join(issues) or "Wrap and release simulated",
                         frames=preview.frames(t["poses"], trial))
            trial["profile"] = profile(trial)
            guided = getattr(self, "waypoint_targets", None)
            if getattr(self, "load_refs", None) or guided:
                if guided:
                    # Report errors from the full replay, including all material history.
                    if getattr(self, "pass_through", False):
                        from guided_cem import match
                        index = -5 if release_knot is None else release_knot-1
                        trial.update(match(t, guided, index, release*SUB))
                    else:
                        at = [*t["ends"][:len(guided)-1], release*SUB]
                        trial["waypoint_errors_mm"] = [
                            float(pathway.rms(t["xyz"][i-1], target))
                            for i, target in zip(at, guided, strict=True)]
                    from waypoints import FINAL_MM
                    if trial["terminal_rms_mm"] > FINAL_MM:
                        trial["path_ok"] = False
                        trial["path_note"] += " · Final shape outside tolerance"
                if p["approach_gap_mm"] <= 3:
                    trial["path_ok"] = False
                    trial["path_note"] = "Insufficient initial clearance"
                p["success"] = trial["path_ok"]
                if not self.goal:
                    p["matched"] = None
                trial["hold_xyz_mm"] = t["xyz"][release*SUB-HZ:release*SUB].mean(0).tolist()
                trial["hold_motor_kgf"] = free_grasp.signature(self.cfg, trial)[0].tolist()
            rank = return_rank(trial)
            if best is None or rank < best[0]:
                best = rank, trial, sim
        _, selected, trace = best
        return selected


# Each strategy receives the same fitted scene and terminal references. Return
# a trial via Search.release so all strategies keep the full forward checks.
ALGORITHMS = {
    "pathway": ("Best-first + CEM", Search.shooting),
    "rrt": ("Kinodynamic RRT", rrt.search),
    "rrt_regularized": ("RRT + action cost", rrt.regularized),
    "rrt_cem": ("RRT + CEM", rrt.hybrid),
    "rrt_coverage": ("RRT + CEM · wider approaches", rrt.coverage),
    "rrt_free": ("RRT + CEM · automatic position and pitch", free_grasp.search),
    "waypoints": ("Guided waypoints · beam search", None),
    "guided_cem": ("Guided trajectory CEM", None),
}


def plan(cfg, geom, server, progress, algorithm="pathway"):
    start = perf_counter()
    if algorithm == "rrt_free":
        cfg = dict(cfg, goals=[])
        winding = cfg.pop("free_winding", 0)
        if type(winding) is not int or winding not in (-1, 0, 1):
            raise ValueError("Choose either direction, clockwise or counterclockwise.")
    goal = next(iter(cfg["goals"]), None)
    signs = [int(goal[0])] if goal else [-1, 1]
    if algorithm == "rrt_free" and winding:
        signs = [winding]
    hosts = server if isinstance(server, list) else [server]
    if not 1 <= len(hosts) <= 8:
        raise ValueError("Select one to eight digital twins.")
    for host in hosts:
        if host is not None:
            twin_compute.check_host(host)
    if algorithm in ("waypoints", "guided_cem"):
        import waypoints
        if len(cfg["goals"]) != 1:
            raise ValueError("Choose one grasp goal.")
        rig.check_goal(cfg, goal)
        winding = int(goal[0])
        cfg = dict(cfg)
        points = cfg.pop("waypoints", None)
        study = Search(cfg, geom, server, winding, goal, progress)
        if algorithm == "guided_cem":
            import guided_cem
            return guided_cem.search(study, points)
        return waypoints.search(study, points, winding)

    def solve(i):
        try:
            pool = hosts[i::len(signs)] or hosts[:1]
            study = Search(cfg, geom, pool if len(pool)>1 else pool[0], signs[i], goal, progress)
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
    result = dict(trials=rows, speed=cfg["speed"], elapsed_s=perf_counter()-start,
                  algorithm=algorithm)
    if algorithm == "rrt_free":
        result["free_winding"] = winding
    return result
