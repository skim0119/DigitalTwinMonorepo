"""Deterministic six-tendon shooting in the local dynamic twin. No rig jobs."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from time import perf_counter

import numpy as np

import cylinder_r20
import preview
from batch import outcome
from goals import BASE, FPS, HZ, WARM, Goal, forces, predict_map, tendon_ramp, trace
from opposite import PLANS
from plant import LENGTHS, RADII
from policy import DEMO, MAX_TENDON_FORCE_N, pulls
from rig_plan import scene

SEARCH_SEED = 18


class NoSolution(ValueError):
    """This seed produced no admissible trajectory on a healthy worker."""


@dataclass
class Motion:
    """Knot times in control ticks and six guide tensions above preload in N."""

    ticks: np.ndarray
    effort: np.ndarray
    release: int  # knot index
    family: str

    @classmethod
    def from_trial(cls, trial):
        ticks = np.asarray(trial["knots_60hz"])
        if "tendon_knots_n" in trial:
            effort = np.asarray(trial["tendon_knots_n"]) - BASE
        else:
            effort = pulls(trial["bend_knots_N_deg"])
        return cls(
            ticks,
            effort,
            int(np.searchsorted(ticks, trial["release"])),
            trial.get("family", "Quick"),
        )

    def bounds(self):
        release = int(self.ticks[self.release])
        return dict(
            start=0, hold=release - FPS, release=release, stop=int(self.ticks[-1])
        )

    def steps(self):
        return tendon_ramp(self.ticks / FPS, self.effort)

    def vary(self, rng, scale):
        """Vary all phases, keeping a flat hold and the last two knots at rest."""
        e = self.effort.copy()
        k = self.release
        # Some mutations change only one phase, retaining a good contact path.
        ids = [*range(1, k), *range(k + 1, len(e) - 2)]
        if rng.random() < 0.55:
            ids = [rng.choice(ids)]
        delta = rng.normal(0, scale, (len(ids), 6))
        if rng.random() < 0.35:
            # Common-mode load on opposite guides changes joint friction.
            delta[:, 3:] = delta[:, :3]
        e[ids] += delta * (rng.random(delta.shape) < rng.choice([0.35, 1.0]))
        e = e.clip(0, MAX_TENDON_FORCE_N - BASE - 0.02)
        e[k] = e[k - 1]
        return replace(self, effort=e)


def global_routes(cfg, geom, rng):
    """Try the established families and fan out about the bearing to the barrel."""
    normal = cylinder_r20.approach_normal(geom, cfg["length_mm"])
    center = np.asarray(geom["center_mm"])
    yaw = np.degrees(np.arctan2(normal[1], normal[0]))
    speed = cfg["speed"]
    tip_yaw = None
    if "r20_side_z_mm" in cfg:
        tip = center + (cfg["length_mm"] / 2 + cfg["r20_tip_offset_mm"]) * np.asarray(
            geom["axis"]
        )
        tip_yaw = np.degrees(np.arctan2(tip[1], tip[0]))
    for ticks, v, k in preview.routes(yaw, speed, np.random.default_rng(18), tip_yaw,
                                      vertical=preview.upright(geom["axis"])):
        if v.shape[1] == 6:
            yield Motion(ticks, v, k, "High sweep")
            continue
        family = "Direct" if k == 4 else "Over" if len(v) > k + 3 else "Tip sweep"
        if preview.upright(geom["axis"]) and len(v) == 2 * k + 1 and k in (4, 5):
            family = "Side sweep"
        # Give a passive release its own free counterbend knot.
        e = pulls(v)
        if len(v) == k + 3:
            ticks = np.insert(ticks, k + 1, (ticks[k] + ticks[k + 1]) // 2)
            e = np.insert(e, k + 1, e[k] / 2, axis=0)
        yield Motion(ticks, e, k, family)
    bearing = np.degrees(np.arctan2(center[1], center[0]))
    for seed, ref in [(DEMO, 50.33), (PLANS[-1][:3], 47.73), (PLANS[1][:3], 47.73)]:
        for i in range(24):
            # Both sweep directions and different points of entry, including
            # large offsets outside the local perturbation of the old routes.
            v = np.array(seed, float)
            v[:, 1] = bearing + (v[:, 1] - ref) * (-1 if i % 2 else 1)
            if i >= 2:
                v[:, 1] += rng.uniform(-1, 1, 3) * [64, 40, 23]
                v[:, 0] = (v[:, 0] + rng.normal(size=3) * [8, 10, 4]).clip(0, 49)
            durations = [round(t / speed) for t in (54, 39, 36, 36, 36)]
            ticks = np.cumsum([0, *durations[:3], 75, *durations[3:], 144])
            e = pulls(v)
            opening = pulls([[24, bearing + 180]])[0] if i % 4 >= 2 else e[-1] / 2
            yield Motion(
                ticks,
                np.vstack((np.zeros(6), e, e[-1], opening, np.zeros((2, 6)))),
                4,
                "Sweep",
            )


def contact_metrics(sim, hold, release):
    """Geometric gaps *inside* the loaded arc. Never count them as contact."""
    a = sim["active"][hold:release]
    gaps = sim["gap_mm"][hold:release]
    between = (
        np.maximum.accumulate(a, axis=1)
        & np.maximum.accumulate(a[:, ::-1], axis=1)[:, ::-1]
    )
    mask = between & (a.sum(1) >= 2)[:, None]
    positive = np.maximum(0, gaps[mask])
    return dict(
        gap_max_mm=float(positive.max()) if positive.size else None,
        gap_mean_mm=float(positive.mean()) if positive.size else None,
        tip_gap_mm=float(np.maximum(0, gaps[:, -1]).mean()),
        peak_n=float(sim["forces_n"].max()),
        peak_total_n=float(sim["forces_n"].sum(1).max()),
    )


def openings(motion, speed):
    """Keep the grasp identical. Try active opening pulses opposite its net pull."""
    k = motion.release
    bend = motion.effort[k] @ np.exp(1j * np.deg2rad(60 * np.arange(6)))
    opposite = round((np.angle(bend, deg=True) + 180) / 15) * 15
    for ramp, dwell in ((36, 15), (60, 42)):
        times = [round(x / speed) for x in (ramp, dwell, 48)]
        ticks = np.r_[motion.ticks[: k + 1], motion.ticks[k] + np.cumsum([*times, 105])]
        for magnitude in (14, 20, 28):
            for delta in (0, -15, 15, -30, 30):
                pulse = pulls([[magnitude, opposite + delta]])
                effort = np.vstack(
                    [motion.effort[: k + 1], pulse, pulse, np.zeros((2, 6))]
                )
                yield replace(motion, ticks=ticks, effort=effort)


def assess(target, sim, trial, requested, cfg, geom, hz=HZ):
    """Recompute sign, contact and clearance on the actual simulated motion."""
    step = hz // FPS
    a, b = trial["hold"] * step, trial["release"] * step
    turns = sim["turn_deg"][a:b]
    sign = 1 if turns.min() > 0 else -1 if turns.max() < 0 else 0
    goal = Goal(*(requested or [sign or 1, 0, 90]))
    p = outcome(target, sim, trial, goal, hz)
    p["marker_cost"] = preview.marker_cost(p, sim["poses"], cfg, geom)
    p.update(contact_metrics(sim, a, b))
    p["winding"] = sign
    p["turn"] = float((sign * turns).min())
    p["wrapped"] = p["turn"] > 180 and p["min_links"] >= 3
    p["side"] = preview.contact_side(
        sim,
        a,
        b,
        np.asarray(geom["center_mm"]),
        cylinder_r20.approach_normal(geom, cfg["length_mm"]),
        geom["axis"],
    )
    p["clearance_error"] = None
    if cfg["cylinder"] == cylinder_r20.NAME or "r20_side_z_mm" in cfg:
        margins = {}
        try:
            via = cylinder_r20.check_path(
                sim["poses"], geom, cfg, RADII, margins=margins
            )
            p["via_tip"] = bool(via[:a].any())
        except ValueError as exc:
            p["clearance_error"] = str(exc)
            p["success"] = False
        p["guard_mm"] = margins
    if not requested:
        p["matched"] = p["success"] = None
    return p


def feasible(p):
    return bool(p["admissible"] and p["rest"]["ready"] and not p["clearance_error"])


def quality(p, requested):
    """Higher is better. Reward actual sustained turn, not a fleeting contact."""
    if not p["winding"]:
        return -200 - p["tip_gap_mm"] - p.get("marker_cost", 0)
    score = min(220, p["turn"]) + 7 * min(p["min_links"], 5)
    score -= p.get("marker_cost", 0)
    score += 30 * p["wrapped"] + 20 * bool(p["success"])
    score -= 1.1 * p["gap_mean_mm"] + 0.45 * p["gap_max_mm"] + 0.3 * p["variation"]
    score -= 0.08 * p["peak_total_n"] + 30 * max(0, p["overlap_mm"] - 0.4)
    score -= 0.07 * max(0, p["rest"]["displacement_mm"] - 70)
    score -= 10 * max(0, 3 - p["approach_gap_mm"])
    score -= 5 * max(0, 4 - min(p.get("guard_mm", {}).values(), default=4))
    if requested:
        _, z, a = requested
        score -= 2 * abs(p["axial_mm"] - z) + 3 * abs(p["angle_deg"] - a)
    return score


@dataclass
class Candidate:
    motion: Motion
    report: dict
    shape: np.ndarray
    score: float

    def key(self):
        return (
            self.report["winding"],
            self.report["side"],
            self.report.get("via_tip", False),
        )

    def rank(self, winding, novelty=0):
        """Do not trade the requested direction or sustained wrap for position."""
        p = self.report
        return (
            p["winding"] == winding,
            not any(p.get("friction_check", {}).values()),
            p["wrapped"],
            round(p["turn"]),
            self.score + novelty,
        )


def distance(x, y):
    return float(
        1000 * np.sqrt(np.average(((x.shape - y.shape) ** 2).sum(1), weights=LENGTHS))
    )


def diverse(choices, count, requested):
    """Prefer distinct windings and hold shapes, without duplicating a single optimum."""
    remaining = list(choices)
    selected = []
    while remaining and len(selected) < count:

        def rank(i):
            item = remaining[i]
            d = min((distance(item, s) for s in selected), default=0)
            novelty = min(35, d) * (0.35 if requested else 1.2)
            if requested:
                return item.rank(requested[0], novelty)
            # Keep a parent and a finalist for both actual windings even
            # when the first viable overhand grasp scores far below the rest.
            sign = item.key()[0]
            unseen = bool(sign) and all(s.key()[0] != sign for s in selected)
            if selected and all(item.key() != s.key() for s in selected):
                novelty += 20
            return unseen, item.score + novelty

        item = remaining.pop(max(range(len(remaining)), key=rank))
        if all(item.key() != s.key() or distance(item, s) > 1.5 for s in selected):
            selected.append(item)
    return selected


def search(
    cfg,
    geom,
    requested,
    workers,
    *,
    generations=8,
    population=72,
    seed=SEARCH_SEED,
    shard=None,
    selected_trial=None,
    progress=lambda message: None,
):
    """Parallel shooting, then full-rate checks with independent friction variants."""
    start = perf_counter()
    target = scene(cfg, geom)
    fit = cfg.get("simulation_fit", "vfp")
    arm = preview.preload(target, fit)
    rng = np.random.default_rng(seed)
    anchor = None
    change_side = False
    preference = requested
    if selected_trial is not None:
        anchor = Motion.from_trial(selected_trial)
        original = selected_trial["prediction"]
        preference = requested or [original["winding"]]
        change_side = original["winding"] != preference[0]

    def evaluate(motion, model=arm, hz=FPS, sim=None):
        trial = motion.bounds()
        try:
            if sim is None:
                sim = trace(model.fork(), forces(motion.steps(), WARM), HZ // hz)
            p = assess(model.target, sim, trial, requested, cfg, geom, hz)
            if not feasible(p):
                return None
            if anchor is not None and hz == HZ:
                reached_other = change_side and p["winding"] == preference[0]
                same_route = (
                    p["winding"] == original["winding"]
                    and p["side"] == original["side"]
                    and p.get("via_tip", False) == original.get("via_tip", False)
                )
                if not (same_route or reached_other):
                    return None
            sl = slice(trial["hold"] * (hz // FPS), trial["release"] * (hz // FPS))
            shape = sim["poses"][sl, :, :3].mean(0)
            score = quality(p, requested)
            # Discourage abrupt reversals and needless tendon excursions.
            rates = (
                np.diff(motion.effort, axis=0) * FPS / np.diff(motion.ticks)[:, None]
            )
            score -= 0.01 * np.abs(np.diff(rates, axis=0)).sum()
            return Candidate(motion, p, shape, score)
        except (RuntimeError, ValueError, FloatingPointError):
            return None

    def validate(candidate):
        motion = candidate.motion
        return combine(
            evaluate(motion, arm, HZ),
            lambda delta: evaluate(motion, variants[delta], HZ),
        )

    def combine(nominal, variant):
        if nominal is None or not nominal.report["winding"]:
            return None
        tests = {}
        scores = [nominal.score]
        for delta in variants:
            result = variant(delta)
            issues = []
            if result is None:
                issues.append("clearance, limits or release failed")
            else:
                p = result.report
                if p["winding"] != nominal.report["winding"] or (
                    nominal.report["wrapped"] and not p["wrapped"]
                ):
                    issues.append("wrap lost")
                if nominal.report["success"] and not p["success"]:
                    issues.append("goal missed")
                scores.append(result.score)
            tests[delta] = issues
        nominal.report["friction_check"] = tests
        nominal.score = (
            0.55 * nominal.score
            + 0.45 * min(scores)
            - 60 * sum(map(bool, tests.values()))
        )
        return nominal

    with ThreadPoolExecutor(workers) as pool:

        def predict(motions, model, hz):
            return list(
                predict_map(
                    pool, model, motions, lambda m: forces(m.steps(), WARM),
                    lambda m, sim=None: evaluate(m, model, hz, sim), HZ // hz,
                )
            )

        def screen(motions):
            return [x for x in predict(motions, arm, FPS) if x is not None]

        routes = [anchor] if anchor is not None else []
        if anchor is None or change_side:
            routes.extend(global_routes(cfg, geom, rng))
        if shard:
            index, count = shard
            routes = routes[index::count]
            # Partition only after generating the same routes everywhere.
            # Independent mutations keep the islands from evolving in lockstep.
            rng = np.random.default_rng([seed, index, count])
        progress("Checking selected motion" if len(routes) == 1 else f"Searching {len(routes)} approaches")
        initial = screen(routes)
        if anchor is not None and not any(x.motion is anchor for x in initial):
            exact = evaluate(anchor, arm, HZ)
            if exact is not None:
                initial.append(exact)
        if not initial and not shard:
            raise NoSolution(
                "No clear route to preload. Change the placement or speed."
            )
        archive = initial.copy()
        evaluations = len(routes)
        # Keep separate parents from multiple final postures. Small updates
        # exploit contact, broad ones can change which links touch first.
        for generation in range(generations):
            if not archive:
                break
            parents = diverse(archive, 5, preference)
            progress(f"Optimizing six tendons · {generation + 1} of {generations}")
            n = max(16, round(population * cfg["speed"]))
            if shard:
                n = len(range(index, n, count))
            motions = []
            leaders = parents[:1]
            if not preference and {p.key()[0] for p in parents[:2]} == {-1, 1}:
                leaders = parents[:2]
            for i in range(n):
                if i % 3 == 0:
                    parent = leaders[(i // 3) % len(leaders)]
                else:
                    parent = parents[rng.integers(len(parents))]
                scale = rng.choice([1.0, 2.5, 5.0, 9.0]) * (
                    1 - 0.5 * generation / generations
                )
                motions.append(parent.motion.vary(rng, scale))
            archive.extend(screen(motions))
            evaluations += n
        # Do not let the coarse pass displace an otherwise valid seed.
        shortlist = diverse(archive, 14, preference)
        for entry in diverse(initial, 5, preference):
            if all(entry is not other for other in shortlist):
                shortlist.append(entry)
        if anchor is not None and not any(x.motion is anchor for x in shortlist):
            shortlist.extend(x for x in initial if x.motion is anchor)
        progress("Checking hold and release at 240 Hz · friction ±1%")
        variants = {}
        for percent in (-1, 1):
            variant = replace(target, friction=target.friction * (1 + percent / 100))
            variants[f"{percent:+}%"] = preview.preload(variant, fit)
        nominal = predict([x.motion for x in shortlist], arm, HZ)
        finalists = [x for x in nominal if x is not None and x.report["winding"]]
        checks = {
            delta: predict([x.motion for x in finalists], model, HZ)
            for delta, model in variants.items()
        }
        for i, candidate in enumerate(finalists):
            combine(candidate, lambda delta: checks[delta][i])
        selected = diverse(finalists, 1 if anchor is not None else 8, preference)
        if not selected and shard:
            return dict(
                trials=[],
                search=dict(
                    seed=seed,
                    global_count=len(routes),
                    candidates=evaluations,
                    finalists=len(shortlist),
                ),
            )
        if not selected:
            raise NoSolution(
                "No sustained contact with a clear release. Try another placement or speed."
            )

        # Changing the constitutive law can alter both capture and release.
        alternates = {}
        for other, label in preview.fits().items():
            if other == fit:
                continue
            progress(f"Replaying the same targets · {label}")
            try:
                alternates[other] = preview.preload(target, other)
            except (ValueError, OSError, RuntimeError):
                alternates[other] = None

        def cross_check(items):
            for item in items:
                item.report["model_check"] = {}
            for name, alternate in alternates.items():
                if alternate is None:
                    for item in items:
                        item.report["model_check"][name] = dict(error="Fit unavailable")
                    continue

                def check(item, sim=None):
                    m = item.motion
                    try:
                        if sim is None:
                            sim = trace(alternate.fork(), forces(m.steps(), WARM))
                        p = assess(target, sim, m.bounds(), requested, cfg, geom)
                        return dict(
                            turn=p["turn"],
                            min_links=p["min_links"],
                            winding=p["winding"],
                            wrapped=p["wrapped"],
                            clear=p["clearance_error"] is None,
                            admissible=p["admissible"],
                            ready=p["rest"]["ready"],
                            guard_mm=p.get("guard_mm", {}),
                            gap_max_mm=p["gap_max_mm"],
                        )
                    except (RuntimeError, ValueError, FloatingPointError):
                        return dict(error="Simulation failed")

                checks = predict_map(pool, alternate, items, candidate_forces, check)
                for item, report in zip(items, checks, strict=True):
                    item.report["model_check"][name] = report

        def candidate_forces(item):
            return forces(item.motion.steps(), WARM)

        cross_check(selected)
        best = selected[0]
        checks = best.report["model_check"].values()
        if (
            best.report["wrapped"]
            and all(
                c.get("wrapped") and c["winding"] == best.report["winding"]
                for c in checks
            )
            and any(not c["ready"] for c in checks)
        ):
            progress("Checking active releases across material fits")
            pulses = list(openings(best.motion, cfg["speed"]))
            evaluations += len(pulses)

            def repair(item):
                checks = item.report["model_check"].values()
                if all(
                    c.get("wrapped") and c["clear"] and c["admissible"] and c["ready"]
                    for c in checks
                ):
                    guards = [item.report, *checks]
                    margin = min(
                        (d for p in guards for d in p.get("guard_mm", {}).values()),
                        default=4,
                    )
                    rank = item.rank(preference[0]) if preference else (item.score,)
                    return (min(4, margin), rank), item

            repairs = [x for x in predict(pulses, arm, HZ) if x is not None]
            cross_check(repairs)
            options = [o for o in map(repair, repairs) if o]
            for _, item in sorted(options, key=lambda row: row[0], reverse=True):
                verified = validate(item)
                if verified and not any(verified.report["friction_check"].values()):
                    verified.report["model_check"] = item.report["model_check"]
                    verified.report["active_opening"] = True
                    selected[0] = verified
                    break

        def playback(item, sim=None):
            if sim is None:
                sim = trace(arm.fork(), candidate_forces(item))
            return preview.frames(sim["poses"], item.motion.bounds())

        frames = list(predict_map(pool, arm, selected, candidate_forces, playback))

    trials = []
    for item, preview_frames in zip(selected, frames, strict=True):
        m = item.motion
        trial = m.bounds()
        if anchor is not None:
            trial["targets_changed"] = not np.array_equal(m.steps(), anchor.steps())
        if shard:
            trial["_rank"] = [float(item.score), item.shape.tolist()]
        trial.update(
            fit=fit,
            goal=requested,
            prediction=item.report,
            family=m.family,
            knots_60hz=m.ticks.tolist(),
            tendon_knots_n=(BASE + m.effort).tolist(),
            frames=preview_frames,
        )
        trials.append(trial)
    result = dict(
        trials=trials,
        speed=cfg["speed"],
        distances=[[distance(i, j) for j in selected] for i in selected],
        search=dict(
            seed=seed,
            global_count=len(routes),
            candidates=evaluations,
            finalists=len(shortlist),
            elapsed_s=perf_counter() - start,
        ),
    )
    if anchor is not None:
        result["rank"] = selected[0].rank(preference[0])
    return result
