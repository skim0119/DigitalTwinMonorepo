"""Shared grasp search, motor verification and browser adapter. No hardware access."""
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

import numpy as np

import cylinder_r20
import pathway
import preview
import rig
import rrt
import twin_compute
from batch import outcome
from goals import Goal, observe_trace
from path_rollout import HZ, NEWTONS_PER_KGF, REST, SUB, controls
from plant import Arm
from policy import MAPPING
from rig_plan import scene


def motor_table(cfg, trial):
    """Use the exact absolute guide commands selected on the server."""
    if cfg["speed"] != trial["speed"]:
        raise ValueError("Speed changed. Plan again at the new speed.")
    kgf, ends = controls(trial["path_kgf"])
    ticks = np.array(ends) // SUB
    table = np.empty((len(kgf)//SUB + 1, 6))
    table[:, MAPPING] = np.vstack([REST, kgf[SUB-1::SUB]])
    if (table.max() > cfg["target_limit_kgf"] + 1e-9 or
            abs(np.diff(table, axis=0)).max()*rig.RATE > cfg["slew_kgf_s"] + 1e-9):
        raise ValueError("Selected motion exceeds the experiment limits.")
    return table, dict(start=0, hold=trial["hold"], release=trial["release"],
                       stop=len(table), knots=[0, *ticks.tolist()])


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

    def search(self, algorithm="pathway"):
        if not isinstance(algorithm, str) or algorithm not in ALGORITHMS:
            raise ValueError("Choose an available planning algorithm.")
        self.progress("Finding a tendon-supported posture")
        result = twin_compute.compute(self.host, "posture", self.cfg, self.geom, 1,
                                      self.progress, sign=self.sign, rounds=3,
                                      requests=[self.goal] if self.goal else None)
        refs = result["choices"][0] if self.goal else [result]
        self.targets = [np.array(row["pose"])[:, :3]*1000 for row in refs]
        self.target = self.targets[0]
        ref = refs[0]
        self.ref.update(q=ref["q"], force_n=ref["force_n"], audit=dict(hold=ref["report"]))
        _, solve = ALGORITHMS[algorithm]
        return solve(self)

    def shooting(self):
        guide = pathway.unwrap(self)
        population = pathway.approach(self, guide, 3)
        archive = pathway.optimize(self, guide, population, 4, np.random.default_rng(18))
        paths = np.array([c["path"] for c in archive[:10]])
        paths[:, -1, 6] = 8
        traces = self.run("Checking extended holds", paths)

        def rank(pair):
            _, t = pair
            score, report = pathway.objective(t, self.sign, pathway.nearest_target(self,t), guide)
            return pathway.held(report), score-self.goal_cost(t)

        path, t = max(zip(paths, traces), key=rank)
        index = np.searchsorted(t["ends"], t["gap"].argmin()+1)
        if self.family == 1 or 2 <= index < len(path)-2:
            variants = pathway.relief(path, index, self.family, orient=self.orient)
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
        traces = self.run("Verifying motion and release", paths, full=True)
        arm = Arm(scene(self.cfg, self.geom), fit=self.cfg["simulation_fit"])
        rows = []
        for path, t in zip(paths, traces, strict=True):
            sim = observe_trace(arm, t["kgf"]*NEWTONS_PER_KGF, 1, t["poses"], t["normal"])
            ticks = t["ends"]//SUB
            release = int(ticks[-5])
            trial = dict(start=0, hold=release-rig.RATE, release=release, stop=int(ticks[-1]))
            goal = self.goal or [self.sign, 0, 90]
            p = outcome(arm.target, sim, trial, Goal(*goal))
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
            drift = np.linalg.norm(t["xyz"][release*SUB-HZ:release*SUB] -
                                   t["xyz"][release*SUB-1], axis=-1).max()
            if drift > 2:
                issues.append(f"Hold drift {drift:.1f} mm")
            if not p["admissible"]:
                issues.append("Overlap limit exceeded")
            if not p["rest"]["ready"]:
                issues.append("Release incomplete")
            if "r20_side_z_mm" in self.cfg:
                try:
                    cylinder_r20.check_path(t["poses"], self.geom, self.cfg, preview.RADII)
                except ValueError as exc:
                    issues.append(str(exc))
            if not self.goal and p["axial_mm"] is not None:
                goal = [self.sign, p["axial_mm"], p["angle_deg"]]
            if not self.goal and "r20_side_z_mm" in self.cfg:
                goal[1] = float(np.clip(goal[1], self.cfg["r20_side_z_mm"]+21,
                                        self.cfg["length_mm"]/2-11))
            trial.update(goal=goal, fit=arm.fit, speed=self.cfg["speed"], prediction=p,
                         path_kgf=path.tolist(), path_ok=not issues,
                         path_note=" · ".join(issues) or "Wrap and release simulated",
                         frames=preview.frames(t["poses"], trial))
            rows.append(trial)
        return min(rows, key=lambda row: (not row["path_ok"], not row["prediction"]["rest"]["ready"],
                                         not row["prediction"]["admissible"], row["stop"]))


# Each strategy receives the same fitted scene and terminal references. Return
# a trial via Search.release so all strategies keep the full forward checks.
ALGORITHMS = {
    "pathway": ("Best-first + CEM", Search.shooting),
    "rrt": ("Kinodynamic RRT", rrt.search),
    "rrt_regularized": ("RRT + action cost", rrt.regularized),
}


def plan(cfg, geom, server, progress, algorithm="pathway"):
    start = perf_counter()
    goal = next(iter(cfg["goals"]), None)
    signs = [int(goal[0])] if goal else [-1, 1]
    hosts = server if isinstance(server, list) else [server]
    if not 1 <= len(hosts) <= 8:
        raise ValueError("Select one to eight digital twins.")
    for host in hosts:
        if host is not None:
            twin_compute.check_host(host)

    def solve(i):
        try:
            study = Search(cfg, geom, hosts[i % len(hosts)], signs[i], goal, progress)
            return study.search(algorithm)
        except ValueError as exc:
            return str(exc)

    with ThreadPoolExecutor(min(len(hosts), len(signs))) as pool:
        results = list(pool.map(solve, range(len(signs))))
    rows = [r for r in results if isinstance(r, dict)]
    if not rows:
        raise ValueError(" · ".join(results))
    if len(rows) < len(results):
        rows[0]["path_note"] += " · Other direction unavailable"
    return dict(trials=rows, speed=cfg["speed"], elapsed_s=perf_counter()-start,
                algorithm=algorithm)
