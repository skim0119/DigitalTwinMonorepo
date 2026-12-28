"""Offline inverse grasp search. No motion to the seeded posture is implied."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares, lsq_linear
from scipy.spatial.transform import Rotation

import goals
from plant import Arm, GUIDES, LENGTHS, RADII, parameters
from policy import MOTOR, NEWTONS_PER_KGF, observe
from rig import POINT_SLEW, POINT_TARGET
from rig_plan import scene
from target import ROOT, axis

STEP = MOTOR["force_kgf_per_step"] * NEWTONS_PER_KGF
MAXIMUM = POINT_TARGET * NEWTONS_PER_KGF
L = 1000 * LENGTHS
R = 1000 * RADII
HZ = 240


def frames(joints):
    rot = np.empty((20, 3, 3))
    rot[0] = np.eye(3)
    for i, m in enumerate(joints):
        rot[i + 1] = rot[i] @ m
    ends = np.cumsum(-rot[:, :, 2] * L[:, None], axis=0)
    centers = ends + rot[:, :, 2] * L[:, None] / 2
    return rot, centers, ends


def geometry(target, sign, start, slope, offset, padding=1.0, station=None, *, preview=False):
    """Fit a tapered helical arc from the tip back to a free entry phase.

    Solve for the proximal bridge to the fixed base with soft bending limits.
    Joint axes are local X then Y. Twist becomes free in the VFP solve.
    """
    z = axis(target)
    c = target.position * 1000
    origin = np.array([0, 0, -50])
    u = origin - c
    u -= (u @ z) * z
    if np.linalg.norm(u) < 1e-6:
        u = target.rotation.as_matrix()[:, 0]
    radius = target.radius_mm + R + padding
    phase = sign * np.arccos(min(1, radius[start] / np.linalg.norm(u)))
    u /= np.linalg.norm(u)
    v = np.cross(z, u)
    s = np.cumsum(L) - L / 2
    # Integrate local curvature backwards along the distal centerline.
    delta = np.diff(s) * np.sqrt(1 - slope**2) / ((radius[1:] + radius[:-1]) / 2)
    angles = -sign * np.r_[np.cumsum(delta[::-1])[::-1], 0]
    angles -= angles[start]
    heights = slope * (s - s[start])
    axial = (np.array([0, 0, -s[start]]) - c) @ z + offset
    if station is not None:
        axial = station - np.average(heights[start:19], weights=L[start:19])
    half = target.height_mm / 2 - 10
    axial = np.clip(axial, -half - min(0, heights[-1]), half - max(0, heights[-1]))
    arc = slice(start, 19)
    fold = parameters("vfp")[0][819:838]

    def target_points(a, b):
        t = (angles + a)[:, None]
        return c + radius[:, None] * (np.cos(t) * u + np.sin(t) * v) + (heights + b)[:, None] * z

    # Parallel transport a no-twist starting frame along the fitted arc.
    points = target_points(phase, axial)
    initial = np.zeros((19, 2))
    rot = np.eye(3)
    for i in range(1, 20):
        if i < start:
            direction = points[start] - [0, 0, -L[0]]
        else:
            direction = points[i] - points[i - 1]
        x, y, w = direction @ rot / np.linalg.norm(direction)
        initial[i - 1] = [np.arctan2(y, -w), -np.arcsin(np.clip(x, -1, 1))]
        rot = rot @ Rotation.from_euler("XY", initial[i - 1]).as_matrix()

    clearance = 20 if preview else start
    gap_weight = 8 if preview else 2
    boundary = radius[:clearance] - (padding-.4 if preview else 0)

    def residual(x):
        q = x[:-2].reshape(19, 2)
        _, centers, _ = frames(Rotation.from_euler("XY", q).as_matrix())
        rel = centers[:clearance] - c
        gap = np.linalg.norm(rel - (rel @ z)[:, None] * z, axis=1) - boundary
        return np.r_[
            (centers[arc] - target_points(x[-2], x[-1])[arc]).ravel(),
            np.minimum(gap, 0) * gap_weight,
            4 * q.ravel(), 6 * np.diff(q, axis=0).ravel(),
            45 * np.maximum(0, np.linalg.norm(q, axis=1) - fold),
            2 * (x[-2] - phase), (4 if preview else 0.14) * (x[-1] - axial),
        ]

    if preview:
        # Spatial revolute joint Jacobian. Each intrinsic X,Y axis rotates all
        # subsequent centers about the endpoint of its parent link.
        eye = np.eye(38)
        smooth = 6 * (eye[2:] - eye[:-2])
        downstream = np.arange(20)[:, None] > np.arange(19)

        def jac(x):
            q = x[:-2].reshape(19, 2)
            rot, centers, ends = frames(Rotation.from_euler("XY", q).as_matrix())
            axes = np.stack((rot[:-1, :, 0], rot[1:, :, 1]), axis=1)
            lever = centers[:, None] - ends[None, :-1]
            dc = np.cross(axes, lever[:, :, None]) * downstream[:, :, None, None]
            dc = dc.reshape(20, 38, 3).transpose(0, 2, 1)
            rel = centers[:clearance] - c
            radial = rel - (rel @ z)[:, None] * z
            dist = np.linalg.norm(radial, axis=1)
            normal = radial / np.maximum(dist[:, None], 1e-9)
            gap = gap_weight * np.einsum("ij,ijk->ik", normal, dc[:clearance])
            gap[dist >= boundary] = 0
            size = np.linalg.norm(q, axis=1)
            bend = q / np.maximum(size[:, None], 1e-9)
            bend[size <= fold] = 0
            joint = np.vstack((dc[arc].reshape(-1, 38), gap, 4*eye, smooth,
                               45*np.einsum("ij,ijk->ik", bend, eye.reshape(19, 2, 38))))
            out = np.zeros((len(joint)+2, 40))
            out[:-2, :38] = joint
            n = 19-start
            out[:3*n, -2] = np.cross(target_points(x[-2], x[-1])[arc]-c, z).ravel()
            out[:3*n, -1] = np.tile(-z, n)
            out[-2, -2], out[-1, -1] = 2, 4
            return out

    x = np.r_[initial.ravel(), phase, axial]
    if preview:
        # First find the wrapping side, then enforce clearance on the full arc.
        for gap_weight, steps in ((.5, 12), (8, 9)):
            x = least_squares(residual, x, jac=jac, max_nfev=steps, ftol=1e-5).x
        return Rotation.from_euler("XY", x[:-2].reshape(19, 2)).as_rotvec(), residual(x)
    x = least_squares(residual, x, max_nfev=35, ftol=1e-5).x
    return Rotation.from_euler("XY", x[:-2].reshape(19, 2)).as_rotvec()


def inverse_load(target, q, start):
    """Approximate inverse statics for seeding, using the VFP guide geometry.

    Balance gravity, linear elastic torques and compressive side reactions.
    The full nonlinear friction and plasticity laws apply during relaxation.
    """
    m, gain, _ = parameters("vfp")
    joints = Rotation.from_rotvec(q).as_matrix()
    rot, centers, ends = frames(joints)
    parent = m[59:401].reshape(19, 6, 3)
    child = m[401:743].reshape(19, 6, 3)
    direction = parent @ joints - child
    direction /= np.linalg.norm(direction, axis=-1, keepdims=True)
    guide = np.cross(child, direction) * gain[None, :6, None]
    # World moments about each proximal joint, mapped to child coordinates.
    lever = (centers[None, :, :] - ends[:-1, None, :]) * 0.001
    lever *= (np.arange(20)[None, :] > np.arange(19)[:, None])[:, :, None]
    gravity = np.cross(lever, m[None, 20:40, None] * [0, 0, -1]).sum(1)
    elastic = m[743:800].reshape(19, 3) * q
    rhs = elastic - np.einsum("ij,ijk->ik", gravity, rot[1:])
    radial = centers[start:] - target.position * 1000
    radial -= (radial @ axis(target))[:, None] * axis(target)
    normals = radial / np.maximum(np.linalg.norm(radial, axis=1, keepdims=True), 1e-9)
    contact = np.cross(lever[:, start:], normals) @ rot[1:]
    a = np.concatenate([guide, contact], axis=1).transpose(0, 2, 1).reshape(57, -1)
    scale = np.repeat(m[743:800:3] ** -0.5, 3)
    a = np.vstack((scale[:, None] * a, np.eye(a.shape[1]) * 0.001))
    b = np.r_[scale * rhs.ravel(), np.zeros(a.shape[1])]
    upper = np.r_[np.full(6, MAXIMUM), np.full(len(normals), 10)]
    result = lsq_linear(a, b, bounds=(0, upper))
    return result.x[:6][np.argsort(GUIDES)]


def seeded(arm, q):
    """Place the joints, preserving a straight, unplasticized reference."""
    out = arm.fork()
    out.reset()
    # reset() may share storage between the neutral pose and reference.
    # Replace the joint array outright so the reference stays at identity.
    _, velocity, reference, history, held = out.state
    angles = Rotation.from_rotvec(q).as_quat().astype(np.float32).ravel()
    out.state = (angles, velocity, reference, history, held)
    history[:, 1] = q
    history[:, 6] = q
    return out


def quantized(f):
    return np.clip(np.rint(f / STEP), 0, np.floor(MAXIMUM / STEP)) * STEP


def seed_pose(q):
    rot, _, ends = frames(Rotation.from_rotvec(q).as_matrix())
    return np.c_[ends / 1000, Rotation.from_matrix(rot).as_quat()][None]


def seeds(arm, sign, goal=None):
    """Bracket the distal bend direction as well as the whole-arm torque fit."""
    options = ((5, -0.12), (6, -0.12), (6, -0.32), (7, -0.12))
    if goal:
        slope = np.cos(np.radians(goal.angle_deg))
        options = [(i, slope) for i in (5, 6, 7)]
    for start, slope in options:
        for padding in (1.0, 1.8, 3.0):
            q = geometry(arm.target, sign, start, slope, 0, padding,
                         None if goal is None else goal.axial_mm)
            pose = seed_pose(q)
            info = metrics(arm, pose, np.zeros((1, 20)), sign)
            if info["admissible"] and info["overlap_mm"] == 0:
                break
        else:
            continue
        yield q, inverse_load(arm.target, q, start)
        x, y, _ = q[10:18].mean(0)
        heading = np.arctan2(x, -y)
        for delta in (-25, 0, 25):
            w = np.maximum(0, np.cos(np.arange(6) * np.pi / 3 - heading - np.radians(delta)))
            yield q, MAXIMUM * w / w.max()


def metrics(arm, p, n, sign):
    hits = arm.surface(p)
    sim = observe(arm.target, p, n, hits)
    turn = sign * sim["turn_deg"]
    drift = np.linalg.norm(p[:, :, :3] - p[-1, :, :3], axis=2).max() * 1000
    contact = goals.measure(arm.target, dict(sim, poses=p), goals.Goal(sign, 0, 90), len(p))
    return dict(turn=float(turn.min()), links=int(sim["active"].sum(1).min()),
                axial_mm=contact["axial_mm"], angle_deg=contact["angle_deg"],
                drift_mm=float(drift), **goals.limits(sim))


def _evaluate_rows(rows, arm, sign, ticks, window, stride, poses=False):
    """Independent worlds start from distinct configurations and histories."""
    starts, forces = zip(*rows)
    traces = arm.predict_from(starts, [np.tile(f, (ticks, 1)) for f in forces], stride)
    reports = [metrics(arm, p[-window:], n[-window:], sign) for p, n in traces]
    if poses:
        return [(report, p[-1].tolist()) for report, (p, _) in zip(reports, traces, strict=True)]
    return reports


def evaluate(arm, rows, sign, ticks, window, stride, poses=False):
    groups = goals.schedule_rows(_evaluate_rows, list(rows), arm, sign, ticks, window, stride, poses)
    return [item for _, _, items in groups for item in items]


def search(arm, sign, progress, rounds):
    rng = np.random.default_rng(42)
    candidates = list(seeds(arm, sign))
    if not candidates:
        raise ValueError("No clear terminal seed for this placement.")
    archive = []
    for generation in range(rounds):
        rows = [(seeded(arm, q), quantized(f)) for q, f in candidates]
        reports = evaluate(arm, rows, sign, 256, 16, 4)
        for (q, _), (_, f), info in zip(candidates, rows, reports, strict=True):
            score = (info["turn"] + 4 * min(info["links"], 6)
                     - 9 * info["drift_mm"] - 400 * (not info["admissible"])
                     - 20 * max(0, 1 - info["nonlocal_gap_mm"]))
            archive.append((score, q, f, info))
        archive.sort(key=lambda item: -item[0])
        progress(f"{sign:+} round {generation+1} {archive[0][3]} N {archive[0][2].round(1)}")
        candidates = []
        for i in range(16):
            _, q, f, _ = archive[i % min(5, len(archive))]
            delta = rng.normal(size=6) * (2, 6, 12)[i % 3]
            candidates.append((q, f + delta))
    return archive


def held(r):
    return r["admissible"] and r["drift_mm"] <= 2 and r["turn"] > 180 and r["links"] >= 3


def goal_rank(report, goal, final=True):
    """Rank actual loaded contact, in units of the two matching tolerances."""
    r = report
    valid = r["axial_mm"] is not None and r["angle_deg"] is not None
    distance = 1e6
    matched = False
    if valid:
        dz = (r["axial_mm"]-goal.axial_mm)/5
        da = (r["angle_deg"]-goal.angle_deg)/5
        distance = dz*dz + da*da
        matched = max(abs(dz), abs(da)) <= 1
    wrap = r["turn"] > 180 and r["links"] >= 3 and r["admissible"]
    ok = wrap and (not final or held(r))
    return (ok, wrap, r["turn"] > 0, r["admissible"], matched,
            -distance - .12*r["drift_mm"] + .003*min(300, r["turn"]))


def score_rows(arm, rows, sign, final, shapes=False):
    inputs = [(seeded(arm, np.asarray(q)), np.asarray(f)) for q, f in rows]
    if final:
        return evaluate(arm, inputs, sign, 8*HZ, HZ, 1, True)
    return evaluate(arm, inputs, sign, 384, 32, 4, poses=shapes)


def conditioned(arm, sign, requests, rounds, progress, dispatch=None, compact=False):
    """Each requested grasp gets its own elites, sharing physical evaluations."""
    targets = [goals.Goal(*row) for row in requests]
    if any(g.winding != sign or abs(g.axial_mm) >= arm.target.height_mm/2 for g in targets):
        raise ValueError("Check winding and axial position")
    rng = np.random.default_rng(42)
    pool = list(seeds(arm, sign))
    for goal in targets:
        pool.extend(seeds(arm, sign, goal))
    if not pool:
        raise ValueError("No clear terminal seed for this placement.")
    if compact:
        # Cover the seed range, then spend the remaining budget around the elites.
        pool = [pool[i] for i in np.linspace(0, len(pool)-1, min(8, len(pool)), dtype=int)]
        rounds = 2
    archive = []
    for generation in range(rounds):
        progress(f"Evaluating {len(pool)} posture candidates · {generation+1} of {rounds}")
        inputs = [(q, quantized(f)) for q, f in pool]
        reports = dispatch(inputs, False) if dispatch else score_rows(arm, inputs, sign, False)
        archive.extend((q, f, r) for (q, f), r in zip(inputs, reports, strict=True))
        pool = []
        for goal in targets:
            elite = sorted(archive, key=lambda a: goal_rank(a[2], goal, False), reverse=True)
            mutations = 16-len(archive) if compact else max(8, 24//len(targets))
            for i in range(mutations):
                q, f, _ = elite[i % min(4, len(elite))]
                pool.append((q, f+rng.normal(0, (1.5, 4, 8)[i%3], 6)))

    keep = set()
    for goal in targets:
        ranked = sorted(range(len(archive)), key=lambda i: goal_rank(archive[i][2], goal, False),
                        reverse=True)
        keep.update(ranked[:8 if compact else max(6, 18//len(targets))])
    finalists = [archive[i] for i in sorted(keep)]
    progress(f"Checking {len(finalists)} constant loads for eight seconds")
    inputs = [(q, f) for q, f, _ in finalists]
    runs = dispatch(inputs, True) if dispatch else score_rows(arm, inputs, sign, True)
    results = []
    for (q, f, _), (report, pose) in zip(finalists, runs, strict=True):
        results.append(dict(q=q.tolist(), force_n=f.tolist(), pose=pose,
                            sign=sign, report=report, held=held(report)))
    choices = []
    for goal in targets:
        best = []
        for row in sorted(results, key=lambda r: goal_rank(r["report"], goal), reverse=True):
            if best and not row["held"]:
                continue
            shape = np.array(row["pose"])[:, :3]
            if any(np.sqrt(np.mean(np.sum((shape-np.array(prev["pose"])[:, :3])**2, 1)))
                   < .003 for prev in best):
                continue
            best.append(row)
            if len(best) == 3:
                break
        choices.append(best)
    return dict(choices=choices, screened=len(archive), verified=len(results))


def diverse_references(arm, sign, archive, limit=4):
    """Retain different quantized tensions even for nearly identical shapes."""
    candidates = []
    for _, q, f, _ in archive:
        if all(np.max(abs(f-prev)) >= .15*NEWTONS_PER_KGF for _, prev in candidates):
            candidates.append((q, f))
        if len(candidates) == 12:
            break
    checks = score_rows(arm, candidates, sign, True)
    refs = [dict(q=q.tolist(), force_n=f.tolist(), pose=pose, report=r, held=held(r))
            for (q, f), (r, pose) in zip(candidates, checks, strict=True)]
    refs.sort(key=lambda x: (x["held"], x["report"]["admissible"],
                            x["report"]["turn"]-4*x["report"]["drift_mm"]), reverse=True)
    # Partial references remain useful for guidance when no seeded hold survives.
    pool = [x for x in refs if x["held"]] or refs
    selected = [pool.pop(0)]
    while pool and len(selected) < limit:
        def novelty(i):
            f = np.asarray(pool[i]["force_n"])
            return min(np.linalg.norm(f-x["force_n"]) for x in selected)
        selected.append(pool.pop(max(range(len(pool)), key=novelty)))
    return dict(references=selected, checked=len(checks))


def solve(cfg, geom, progress, sign=None, rounds=3, audit=None, requests=None, compact=False,
          diverse=False):
    arm = Arm(scene(cfg, geom), fit=cfg.get("simulation_fit", "vfp"))
    if requests:
        return conditioned(arm, sign, requests, rounds, progress, compact=compact)
    if audit is not None:
        return verify(arm, audit, progress)
    archive = search(arm, sign, progress, rounds)
    if diverse:
        return diverse_references(arm, sign, archive)
    top = archive[:8]
    rows = [(seeded(arm, q), f) for _, q, f, _ in top]
    reports = evaluate(arm, rows, sign, 768, HZ, 1)
    def rank(r):
        return (held(r), r["admissible"], r["turn"] - 4 * r["drift_mm"])
    i = max(range(len(top)), key=lambda i: rank(reports[i]))
    _, q, f, _ = top[i]
    a = seeded(arm, q)
    p, n = a.advance(np.tile(f, (768, 1)))
    info = metrics(a, p[-HZ:], n[-HZ:], sign)
    return dict(sign=sign, q=q.tolist(), force_n=f.tolist(), report=info, held=held(info),
                pose=p[-1].tolist(), loads=n[-1].tolist(), checks=reports)


def continuation(f, bias):
    """Decrease tendon loading in five stages, with different unloading orders."""
    commands = []
    previous = f
    for level in (0.8, 0.6, 0.4, 0.2, 0.0):
        load = quantized(f * (level + bias * level * (1 - level)))
        # Include a settling plateau after every change. No hardware playback.
        change = np.max(np.abs(previous - load))
        # Strictly below the slew cap even with interpolation roundoff.
        n = int(change * HZ / (POINT_SLEW * NEWTONS_PER_KGF)) + 1
        commands.append(np.linspace(previous, load, n + 1)[1:])
        commands.append(np.tile(load, (384 - n, 1)))
        previous = load
    return np.vstack(commands)


def verify(arm, cases, progress):
    """Independent long holds and backward searches with history carried forward."""
    rows = []
    for d in cases:
        q = np.array(d["q"])
        f = np.array(d["force_n"])
        if f.shape != (6,) or not np.allclose(f, quantized(f)):
            raise ValueError("Outside the research hold envelope")
        start = seeded(arm, q)
        bias = (f - f.mean()) / MAXIMUM * 0.55
        for b in (np.zeros(6), bias, -bias):
            rows.append((start, np.vstack([np.tile(f, (8 * HZ, 1)), continuation(f, b)])))
        rows.append((start, np.zeros_like(rows[-1][1])))
    progress("Replaying 8 s holds, unloaded controls and three unloading branches")
    traces = arm.predict_from(*zip(*rows))
    results = []
    for i, d in enumerate(cases):
        sign = d["sign"]
        k = 8 * HZ
        p, n = traces[4 * i]
        r = metrics(arm, p[k-HZ:k], n[k-HZ:k], sign)
        sustained = metrics(arm, p[768-HZ:k], n[768-HZ:k], sign)
        error = np.max(np.abs(p[767] - d["pose"]))
        pose = seed_pose(d["q"])
        initial = metrics(arm, pose, np.zeros((1, 20)), sign)
        free, zero = traces[4*i+3]
        passive = metrics(arm, free[k-HZ:k], zero[k-HZ:k], sign)
        stages = []
        for j in range(4*i, 4*i+3):
            poses, loads = traces[j]
            branch = []
            for end in range(k+384, k+1921, 384):
                sl = slice(end-120, end)
                report = metrics(arm, poses[sl], loads[sl], sign)
                branch.append(dict(report=report, pose=poses[end-1].tolist(),
                                   force_n=rows[j][1][end-1].tolist()))
            turns = [step["report"]["turn"] for step in branch]
            error_deg = np.abs(np.asarray(turns) - np.linspace(r["turn"], 0, 6)[1:]).sum()
            violations = sum(not step["report"]["admissible"] for step in branch)
            stages.append((violations, error_deg, branch))
        _, _, best = min(stages, key=lambda item: item[:2])
        results.append(dict(sign=sign, initial=initial, hold=r, sustained=sustained,
                            held=held(r), passive=passive, replay_error=float(error),
                            pose=p[k-1].tolist(), unload=best))
        progress(f"{sign:+} 8 s {r} · zero load {passive['turn']:.1f} degrees")
    return dict(results=results)


CASES = {
    "upright": ([56, 0, -138], [0, 0, 1], 20),
    "inclined": ([38, -55, -137], [-0.75, -0.41, 0.52], 20),
    "horizontal": ([10, 66, -105], [1, 0, 0], 16),
}


def main():
    import twin_compute

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="kole")
    parser.add_argument("--cases", nargs="+", choices=CASES, default=list(CASES))
    parser.add_argument("--signs", nargs="+", type=int, choices=(-1, 1), default=[-1, 1])
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--audit", type=Path,
                        help="Check the saved terminal postures and unwind from each")
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("Use at least one round")
    folder = ROOT / "data/grab-cylinder" / datetime.now(timezone.utc).strftime("postures-%Y%m%dT%H%M%S.%fZ")
    folder.mkdir(parents=True)
    print(folder, flush=True)
    for name in args.cases:
        center, z, radius = CASES[name]
        cfg = dict(cylinder=f"arm_cyl_{radius}mm", length_mm=180)
        geom = dict(center_mm=center, axis=(z / np.linalg.norm(z)).tolist())
        if args.audit:
            cases = [json.loads((args.audit / f"{name}-{sign:+}.json").read_text())
                     for sign in args.signs]
            if any(d["geom"] != geom or d["cfg"] != cfg for d in cases):
                raise ValueError("Saved cylinder differs from the selected case")
            data = twin_compute.compute(
                None if args.host == "local" else args.host, "posture", cfg, geom, 1,
                lambda msg: print(name, msg, flush=True), audit=cases,
            )
            for original, report in zip(cases, data["results"], strict=True):
                original["audit"] = report
                path = folder / f"{name}-{original['sign']:+}.json"
                path.write_text(json.dumps(original, allow_nan=False))
            continue
        for sign in args.signs:
            print(name, sign, flush=True)
            data = twin_compute.compute(
                None if args.host == "local" else args.host, "posture", cfg, geom, 1,
                lambda msg: print(msg, flush=True), sign=sign, rounds=args.rounds,
            )
            print(data["report"], flush=True)
            path = folder / f"{name}-{sign:+}.json"
            path.write_text(json.dumps(dict(cfg=cfg, geom=geom, **data), allow_nan=False))


if __name__ == "__main__":
    main()
