"""R16 experiment. Backward reference search, forward graph search and CEM."""

import argparse
from datetime import datetime, timezone
import heapq
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from path_rollout import HZ, NEWTONS_PER_KGF, POINT_TARGET, command_table, unpack
from posture import CASES, held
from target import ROOT
import twin_compute


def pull(angle, peak):
    w = np.maximum(0, np.cos(np.radians(np.arange(6)*60 - angle)))
    return peak * (w / w.max())


def knots(entries, hold=0.0):
    out = [[*pull(theta, strength), 0.0] for theta, strength in entries]
    if hold:
        out.append([*out[-1][:6], hold])
    return np.array(out)


def rms(p, q):
    return np.sqrt(np.square(p-q).sum(-1).mean(-1))


class Study:
    def __init__(self, folder, host, reference, sign):
        self.folder = folder
        self.host = host
        self.sign = sign
        self.ref = json.loads((reference / f"horizontal-{sign:+}.json").read_text())
        c, a, r = CASES["horizontal"]
        if (self.ref["sign"] != sign or not self.ref["audit"]["held"]
                or self.ref["geom"] != dict(center_mm=c, axis=a)
                or self.ref["cfg"] != dict(cylinder=f"arm_cyl_{r}mm", length_mm=180)):
            raise ValueError("Supply audited horizontal R16 holds for both directions")
        self.target = np.asarray(self.ref["audit"]["pose"])[:, :3]*1000
        self.clock = perf_counter()
        self.log = []

    def run(self, label, paths, backward=False, full=False, replay=False):
        t = perf_counter()
        request = {k: self.ref[k] for k in ("q", "force_n")} if backward else None
        shared = {}
        if not replay and not backward:
            if hasattr(self, "_preload"):
                shared["origin"] = self._preload
            if getattr(self, "knot_cache", False):
                shared["checkpoints"] = "knots"
        if isinstance(self.host, list) and len(self.host) > 1 and not replay:
            # Compute the preload once on a single worker. Even minor CPU/GPU
            # rounding differences in the fitted material state can alter a wrap.
            if not hasattr(self, "_origins"):
                self._origins = {}
            if backward not in self._origins:
                for host in self.host:
                    try:
                        state = twin_compute.compute(host, "path_rollout", self.ref["cfg"],
                            self.ref["geom"], 1, lambda _: None, paths=[], backward=request)
                    except (OSError, RuntimeError, ValueError):
                        if host == self.host[-1]:
                            raise
                        continue
                    self._origins[backward] = {k: state[k] for k in ("state", "start_pose")}
                    break
            shared["origin"] = self._origins[backward]
        resume = getattr(self, "return_origin", None)
        freeze = getattr(self, "freeze_knot", None)
        if resume:
            shared.update(origin=resume["origin"], checkpoints=resume["seam"])
        elif freeze:
            shared["checkpoints"] = dict(knot=freeze)
        result = twin_compute.compute(
            self.host, "path_rollout", self.ref["cfg"], self.ref["geom"], 1,
            lambda s: print(s, flush=True) if "Loading" in s else None,
            paths=[np.asarray(p).tolist() for p in paths], backward=request, full=full,
            replay=replay, **shared)
        if not replay and not backward and not resume:
            self._preload = {k: result[k] for k in ("state", "start_pose")}
        if not resume:
            self.state = unpack(result["state"])
            self.start = result["start_pose"]
        runs = [unpack(trace) for trace in result["traces"]]
        if freeze:
            trace, = runs
            self.held_origin = dict(
                origin=dict(state=trace.pop("held_state").item(), start_pose=self.start),
                seam=dict(knot=freeze, ticks=int(trace["ends"][freeze-1]),
                          digest=trace.pop("held_digest").item()))
        elapsed = perf_counter()-t
        self.log.append(dict(label=label, count=len(paths), worker_s=result["seconds"],
                             device_rows=result.get("device_rows", {}),
                             wall_s=elapsed, device=result["device"],
                             saved_ticks=result["saved_ticks"], total_ticks=result["total_ticks"]))
        if freeze:
            self.log[-1].update(approach_hold_s=float(trace["hold_seconds"]),
                                direct_return_s=float(trace["return_seconds"]))
        shards = result.get("shards", [])
        self.log[-1]["shards"] = shards
        self.log[-1]["overhead_s"] = elapsed-result["seconds"]
        reuse = result["saved_ticks"]/result["total_ticks"]
        print(f"{self.sign:+} {label} {len(paths)} in {elapsed:.1f} s · reused {reuse:.1%}", flush=True)
        return runs

    def save(self, name, data):
        path = self.folder / f"{name}-{self.sign:+}.json"
        path.write_text(json.dumps(data, indent=2, allow_nan=False))


def unwrap(study, compact=False):
    """Shoot from a known loaded posture. Test reclosure on each branch."""
    f = np.asarray(study.ref["force_n"]) / NEWTONS_PER_KGF
    bearing = np.angle(f @ np.exp(1j*np.radians(60*np.arange(6))), deg=True)
    paths = []
    for delta in ((-65, 0, 65) if compact else (-65, -25, 0, 25, 65)):
        for strength in (0.5, 1.2, 2.2):
            open_load = pull(bearing+180+delta, strength)
            paths.append(np.array([[*(f*.7), 1], [*(f*.35+open_load*.3), 1],
                                   [*open_load, 1], [*open_load, .6], [*f, 2], [*f, 1]]))
    reports = []
    for path, t in zip(paths, study.run("Unwrap and reclose", paths, backward=True), strict=True):
        ids = t["ends"] - 1
        turns = study.sign * t["turn"][ids]
        poses = t["xyz"][np.searchsorted(t["ticks"], ids+1)]
        close = (study.sign * t["turn"][-HZ:]).min()
        stages = study.ref["audit"]["hold"]["turn"] * np.array([.72, .34, .08, 0])
        loss = (abs(turns[:4]-stages).mean() + .45*rms(poses[3], study.target)
                + .55*max(0, 180-close) - min(5, t["gap"][ids[3]])*4
                + 40*(t["gap"][ids[3]] < 1)
                + 300*(t["sep"].min() <= 0) + 300*max(0, -t["gap"].min()-.6))
        reports.append(dict(cost=float(loss), turn=turns.tolist(), closed_deg=float(close),
                            clearance_mm=float(t["gap"][ids[3]]), knots=path.tolist(),
                            poses=poses[:4].tolist()))
    reports.sort(key=lambda r: r["cost"])
    study.save("backward", reports)
    return np.asarray(reports[0]["poses"])[::-1].copy()


def nearest_target(study, trace):
    return min(getattr(study, "targets", [study.target]),
               key=lambda target: rms(trace["xyz"][-1], target))


def measure(t, sign, target):
    ids = t["ticks"] > len(t["turn"])-HZ
    end = t["xyz"][-1]
    return dict(turn=float((sign*t["turn"][-HZ:]).min()),
                links=int(t["links"][-HZ:].min()),
                drift_mm=float(np.linalg.norm(t["xyz"][ids]-end, axis=-1).max()),
                overlap_mm=float(max(0, -t["gap"].min())),
                nonlocal_gap_mm=float(t["sep"].min()),
                admissible=bool(t["gap"].min() > -.6 and t["sep"].min() > 0),
                rms_mm=float(rms(end, target)),
                duration_s=len(t["turn"])/HZ)


def primitives(sign):
    """Cylinder axis +X, barrel at +Y. Headings in base XY, peaks in kgf."""
    if sign == -1:
        # Swing out along the free end, curl above the barrel, unroll over it.
        for high in (2.48, 2.55):
            for yaw in (90, 95, 100, 106):
                for reverse in (205, 210, 215):
                    yield knots([(0, 2.45), (45, 2.3), (90, high), (yaw, high),
                                 (reverse, 2.95), (267, 2.99)])
    else:
        # Under the barrel. Sweep laterally while closing to slide the contacts.
        for bearing in (80, 90, 100, 110):
            for side in (30, 50, 130):
                for back in (90, 110):
                    yield knots([(bearing, 2.97), (90, 2.99), (side, 2.99), (back, 2.99)])


def closings(sign):
    if sign == -1:
        for a, b in [(270, 270), (252, 268), (300, 270), (299, 270),
                     (306, 276), (325, 270)]:
            yield knots([(a, 2.99), (b, 2.99)])
    else:
        for a, b in [(45, 86), (135, 94), (45, 90), (55, 92), (90, 90), (130, 86)]:
            yield knots([(a, 2.99), (b, 2.99)])


def cylinder_cost(trace, target, geom, sign):
    """Match link positions in barrel coordinates at entry, sliding and closure."""
    axis = np.asarray(geom["axis"], dtype=float)
    axis = axis / np.linalg.norm(axis)
    center = np.asarray(geom["center_mm"])
    ticks = trace["ticks"]-1
    contact = trace["links"][ticks] > 0
    # The entry may be near the free end. Require progress towards the
    # target station as more of the arm winds, without excluding attempts.
    arc = sign*trace["turn"][ticks]
    stages = np.array([0., 90., 180.])
    ids = []
    start = 0
    for value in stages:
        reached = np.flatnonzero(contact[start:] & (arc[start:] >= value))
        start = start + reached[0] if len(reached) else len(ticks)-1
        ids.append(start)
    xyz = trace["xyz"][ids] - center
    goal = target - center
    station = xyz @ axis
    z = goal @ axis
    radial = xyz - station[...,None]*axis
    ref = goal - z[:,None]*axis
    radius = np.linalg.norm(ref, axis=1)
    distance = np.linalg.norm(radial, axis=2)
    # atan2 gives the short arc at the +/-pi seam, independent of cylinder roll.
    angle = np.arctan2(np.cross(ref, radial) @ axis, (ref*radial).sum(2))
    # Focus on links near the target contact band. At entry the proximal
    # links matter more than the tip, which still has to swing around.
    weights = np.exp(-(radius-radius.min())/12)
    weights = weights * np.exp(-(distance-distance.min(1,keepdims=True)) /
                               np.array([[12.], [24.], [60.]]))
    weights /= np.maximum(weights.sum(1,keepdims=True), 1e-12)
    error = (abs(station-z) + .35*abs(distance-radius) + .25*radius*abs(angle))
    deficit = np.maximum(0, stages-arc[ids])
    return float(np.array([.1,.35,.55]) @ ((weights*error).sum(1)+.15*deficit))


def route_cost(t, guide, target, sign, geom=None):
    # A* priority g+h on the forward tree. Compare to reference postures in
    # their original order, allowing the approach to reach them at any time.
    shape = t["xyz"]
    g = len(t["turn"])/HZ + 150*max(0, -t["gap"].min()-.55)
    g += 500*max(0, .2-t["sep"].min())
    d = np.array([rms(shape, waypoint) for waypoint in guide])
    for j in range(1, len(d)):
        d[j] += np.minimum.accumulate(d[j-1])
    h = .3*d[-1].min() + 1.5*rms(shape[-1], target)
    h += .4*np.linalg.norm(shape[-1,-1]-target[-1])
    h -= .2*(sign*t["turn"][-120:]).mean()
    if geom is not None:
        h += 1.6*cylinder_cost(t, target, geom, sign)
    return float(g+h)


def approach(study, guide, hold, compact=False):
    # Bounded best-first expansion. Nodes are entire command histories so
    # two geometrically similar shapes never share their hidden material state.
    family = getattr(study, "family", study.sign)
    paths = list(primitives(family))
    suffixes = list(closings(family))
    if compact:
        paths = [paths[i] for i in np.linspace(0, len(paths)-1, 16, dtype=int)]
        suffixes = [suffixes[i] for i in (0, 1, 3, 5)]
    if hasattr(study, "orient"):
        paths = [study.orient(p) for p in paths]
    queue = []
    for i, trace in enumerate(study.run("Approaches", paths)):
        priority = route_cost(trace, guide, nearest_target(study, trace), study.sign,
                              study.ref["geom"])
        heapq.heappush(queue, (priority, i))
    edges = []
    for _ in range(4):
        priority, i = heapq.heappop(queue)
        print("Expand", i, round(priority, 2), flush=True)
        for suffix in suffixes:
            if hasattr(study, "orient"):
                suffix = study.orient(suffix)
            edges.append(np.vstack((paths[i], suffix, [*suffix[-1,:6], hold])))
    return np.array(edges)


def objective(t, sign, target, guide, geom=None):
    r = measure(t, sign, target)
    arc = sign*t["turn"][-HZ:]
    # Rank a sustained, correctly wound grasp first. Use a continuous shape
    # term when the loaded arc jumps between adjacent contact links.
    score = (r["turn"]*.52 + .38*arc.mean() + .1*arc[-1]
             + 4*min(5, r["links"]) - .42*r["rms_mm"]
             - .14*route_cost(t, guide, target, sign)
             - 4*min(8, r["drift_mm"]) - 110*max(0, r["overlap_mm"]-.58)
             - 500*max(0, .1-r["nonlocal_gap_mm"]))
    if geom is not None:
        r["cylinder_cost"] = cylinder_cost(t, target, geom, sign)
        score -= .75*r["cylinder_cost"]
    return float(score + 60*held(r)), r


def optimize(study, guide, population, generations, rng, accepts=None):
    archive = []
    for gen in range(generations+1):
        runs = study.run(f"Closing {gen}", population)
        for path, t in zip(population, runs, strict=True):
            score, report = objective(t, study.sign, nearest_target(study, t), guide,
                                      study.ref["geom"])
            if hasattr(study, "goal_cost"):
                score -= study.goal_cost(t)
            archive.append(dict(score=score, report=report, path=path.tolist()))
            if accepts and accepts(report, t):
                archive[-1]["matched"] = True
        archive.sort(key=lambda item: (item.get("matched", False), item["score"]), reverse=True)
        print(archive[0]["report"], flush=True)
        study.save("candidates", archive)
        if archive[0].get("matched"):
            break
        # Diagonal CEM. Include the incumbent and local samples to retain
        # narrow contact transitions even if the elite mean loses its wrap.
        elite = np.array([v["path"] for v in archive[:5]])[:, :-1]
        mean = elite.mean(0)
        spread = np.maximum(elite.std(0), .09*.86**gen)
        for i, row in enumerate(population):
            if i % 3 == 0:
                row[:-1] = rng.normal(mean, spread)
            else:
                base = elite[i % 4] if i % 2 else elite[0]
                scale = rng.choice([.035, .09, .2, .4])
                delta = rng.normal(0, scale, base.shape)
                # Most samples vary one or two primitives at a time.
                active = rng.choice(len(base), size=rng.integers(1, 4), replace=False)
                row[:-1] = base
                row[active] += delta[active]
            row[:-1,:6] = np.clip(row[:-1,:6], 0, POINT_TARGET)
            row[:-1,6] = np.clip(row[:-1,6], 0, 3)
            row[-1,:6] = row[-2,:6]
    return archive


def relief(path, index, sign, orient=None, first_loaded=None):
    """Vary entry and dwell for the upper route, closing load for the lower."""
    def heading(angle, strength):
        load = pull(angle, strength)
        return load if orient is None else orient(np.array([[*load, 0]]))[0, :6]

    trials = []
    if sign == 1:
        # Relax into a holding load after closure to reduce late slip.
        for angle in (78, 82, 86, 90, 94, 98, 102, 106):
            for strength in (2.3, 2.55, 2.8, 2.99):
                load = heading(angle, strength)
                trials.append(np.vstack([path[:-1], [*load, 1], [*load, 8]]))
    elif index >= len(path)-2:
        # Peak overlap can occur during the hold itself. Keep the entry
        # trajectory and separately unload the sliding and closing segments.
        first = min(len(path)-3, first_loaded if first_loaded is not None else len(path)-4)
        for slide in (.75, .8, .85, .9, .94, .97, .99, 1.):
            for close in (.8, .88, .95, 1.):
                trial = path.copy()
                trial[first:-2,:6] *= slide
                trial[-2:,:6] *= close
                trials.append(trial)
    else:
        # Change where the arm first bears against the cylinder and ease
        # the load on both sides of the peak before resuming closure.
        for yaw in (88, 90, 91, 92, 93, 94, 95, 96):
            for wait, scale in ((0, 1), (.5, .95), (1.5, .9), (2, 1)):
                trial = path.copy()
                trial[index-2,:6] = heading(yaw, 2.52)
                trial[index-1:index+1,:6] *= scale
                trials.append(np.insert(trial,index-1,[*trial[index-2,:6], wait],axis=0))
    return np.asarray(trials)


def contact_segments(trace):
    gap = trace["gap"]
    peak = int(np.searchsorted(trace["ends"], gap.argmin()+1))
    loaded = np.flatnonzero(gap < -.55)
    first = int(np.searchsorted(trace["ends"], loaded[0]+1)) if len(loaded) else None
    return peak, first


def solve(study, args):
    if args.polish:
        # Reuse only the backward guide and commands. Every rollout still
        # starts from the identical straight-reference preload state.
        with np.load(args.polish/f"motion-{study.sign:+}.npz") as previous:
            guide = previous["guide"]
            index, first = contact_segments(previous)
        result = json.loads((args.polish/f"result-{study.sign:+}.json").read_text())
        path = np.asarray(result["knots"])
        if study.sign < 0 and index < 2:
            raise ValueError("Contact peak precedes the adjustable entry")
        population = relief(path, index, study.sign, first_loaded=first)
        archive = optimize(study, guide, population, args.rounds, np.random.default_rng(args.seed))
        paths = np.array([c["path"] for c in archive[:6]])
    else:
        guide = unwrap(study)
        population = approach(study, guide, args.hold)
        archive = optimize(study, guide, population, args.rounds, np.random.default_rng(args.seed))
        paths = np.array([c["path"] for c in archive[:10]])
    paths[:, -1, 6] = 8
    runs = study.run("8 s holds", paths)
    rank = [objective(t, study.sign, study.target, guide, study.ref["geom"]) for t in runs]
    i = max(range(len(paths)), key=lambda j: (held(rank[j][1]), rank[j][0]))
    plan, = study.run("Selected trajectory", [paths[i]], full=True)
    table, ends = command_table(paths[i])
    t, = study.run("Independent motor replay", [table], full=True, replay=True)
    t["ends"] = ends
    reference = runs[i]
    for key in ("links", "turn", "gap", "sep"):
        np.testing.assert_array_equal(t[key], reference[key])
    np.testing.assert_array_equal(t["xyz"][reference["ticks"]-1], reference["xyz"])
    report = measure(t, study.sign, study.target)
    delta = t["xyz"] - plan["xyz"]
    report.update(replay_rms_mm=float(np.sqrt(np.mean(np.sum(delta**2, axis=-1)))),
                  replay_max_mm=float(np.linalg.norm(delta, axis=-1).max()),
                  tip_error_mm=float(np.linalg.norm(t["xyz"][-1,-1]-study.target[-1])))
    print("Final", report, flush=True)
    np.savez_compressed(study.folder/f"motion-{study.sign:+}.npz",
                        **t, **study.state, start_pose=study.start, target=study.target, guide=guide)
    study.save("result", dict(report=report, held=held(report), knots=paths[i].tolist(),
                              log=study.log, wall_s=perf_counter()-study.clock, finals=rank))
    return study.state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("--host", default="kole")
    parser.add_argument("--signs", nargs="+", type=int, choices=(-1,1), default=[-1,1])
    parser.add_argument("--hold", type=float, default=3)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=18)
    parser.add_argument("--polish", type=Path, help="Refine the peak contact of a prior path")
    args = parser.parse_args()
    if not 1 <= args.hold <= 8 or args.rounds < 0:
        parser.error("Expected 1–8 s hold and nonnegative generations")
    folder = ROOT/"data/grab-cylinder"/datetime.now(timezone.utc).strftime("paths-%Y%m%dT%H%M%S.%fZ")
    folder.mkdir(parents=True)
    print(folder, flush=True)
    (folder / "settings.json").write_text(json.dumps(vars(args), default=str, indent=2))
    previous = None
    start = perf_counter()
    for sign in args.signs:
        study = Study(folder, None if args.host == "local" else args.host, args.reference, sign)
        state = solve(study, args)
        if previous is not None:
            for key in state:
                np.testing.assert_array_equal(state[key], previous[key])
        previous = state
    print(f"Total {perf_counter()-start:.1f} s")


if __name__ == "__main__":
    main()
