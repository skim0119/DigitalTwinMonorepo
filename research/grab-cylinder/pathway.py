"""Shared forward simulation, RRT seed motions and grasp scoring."""

from time import perf_counter

import numpy as np

from path_rollout import HZ, unpack
from posture import held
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
    def run(self, label, paths, backward=False, full=False, replay=False, *,
            freeze_knot=None, resume=None, checkpoint=lambda: None):
        """Simulate from preload unless a release checkpoint is supplied."""
        if freeze_knot is not None and (
            len(paths) != 1 or not 0 < freeze_knot < len(paths[0]) or resume is not None
        ):
            raise ValueError("Capture one hold boundary before release.")
        t = perf_counter()
        request = {k: self.ref[k] for k in ("q", "force_n")} if backward else None
        shared = {}
        if hasattr(self, "screen_hz") and not full and not replay:
            shared["screen_hz"] = self.screen_hz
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
        if resume is not None:
            shared.update(origin=resume["origin"], checkpoints=resume["seam"])
        elif freeze_knot is not None:
            shared["checkpoints"] = dict(knot=freeze_knot)
        checkpoint()
        result = twin_compute.compute(
            self.host, "path_rollout", self.ref["cfg"], self.ref["geom"], 1,
            lambda s: print(s, flush=True) if "Loading" in s else None,
            checkpoint=checkpoint,
            paths=[np.asarray(p).tolist() for p in paths], backward=request, full=full,
            replay=replay, **shared)
        checkpoint()
        if not replay and not backward and resume is None:
            self._preload = {k: result[k] for k in ("state", "start_pose")}
        if resume is None:
            self.state = unpack(result["state"])
            self.start = result["start_pose"]
        runs = [unpack(trace) for trace in result["traces"]]
        if freeze_knot is not None:
            trace, = runs
            trace["held_origin"] = dict(
                origin=dict(state=trace.pop("held_state").item(), start_pose=self.start),
                seam=dict(knot=freeze_knot, ticks=int(trace["ends"][freeze_knot-1]),
                          digest=trace.pop("held_digest").item()))
        elapsed = perf_counter()-t
        self.log.append(dict(label=label, count=len(paths), worker_s=result["seconds"],
                             device_rows=result.get("device_rows", {}),
                             wall_s=elapsed, device=result["device"],
                             saved_ticks=result["saved_ticks"], total_ticks=result["total_ticks"]))
        if freeze_knot is not None:
            self.log[-1].update(approach_hold_s=float(trace["hold_seconds"]),
                                direct_return_s=float(trace["return_seconds"]))
        shards = result.get("shards", [])
        self.log[-1]["shards"] = shards
        self.log[-1]["overhead_s"] = elapsed-result["seconds"]
        reuse = result["saved_ticks"]/result["total_ticks"]
        print(f"{self.sign:+} {label} {len(paths)} in {elapsed:.1f} s · reused {reuse:.1%}", flush=True)
        return runs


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
    # Score passage through ordered reference postures over the full trace.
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
