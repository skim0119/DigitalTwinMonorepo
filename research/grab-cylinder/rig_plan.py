"""Workstation planning from a single tracked setup. Never opens hardware."""

from concurrent.futures import ThreadPoolExecutor
from time import perf_counter
from uuid import uuid4

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

import rig
import cylinder_r20
from batch import outcome, compare
from goals import Goal, HZ, WARM, plan, trace, forces
from plant import Arm, LENGTHS, RADII
from policy import FPS, MOTOR, MAPPING, NEWTONS_PER_KGF, pulls, inputs
from target import Asset


def scene(cfg, geom):
    z = np.array(geom["axis"], dtype=float)
    # Set the otherwise free roll about the cylinder to keep the x axis horizontal.
    y = (
        np.cross(z, np.cross([0, 0, 1], z))
        if np.linalg.norm(z[:2]) > 1e-8
        else np.array([0.0, 1.0, 0.0])
    )
    y /= np.linalg.norm(y)
    orientation = Rotation.from_matrix(np.column_stack((np.cross(y, z), y, z)))
    return Asset(
        "cylinder",
        "Cylinder",
        position_mm=geom["center_mm"],
        rotation_deg=orientation.as_euler("xyz", degrees=True).tolist(),
        radius_mm=rig.radius(cfg["cylinder"]),
        height_mm=cfg["length_mm"],
    )


def rest_fit(cfg, geom):
    """Fit low-curvature, twist-free local rotations to tracked link endpoints."""
    n = len(LENGTHS) - 1
    rows = list(cfg["marker_links"].values())
    obs = np.array([geom["markers_mm"][k] for k in cfg["marker_links"]])

    def angles(x):
        return np.column_stack((x.reshape(n, 2), np.zeros(n)))

    def residual(x):
        rv = angles(x)
        mats = Rotation.from_rotvec(rv).as_matrix()
        orientation = np.eye(3)
        directions = [orientation[:, 2]]
        for m in mats:
            orientation = orientation @ m
            directions.append(orientation[:, 2])
        p = np.cumsum(-1000 * LENGTHS[:, None] * directions, axis=0)
        return np.r_[(p[rows] - obs).ravel(), 2 * x, 15 * np.diff(rv, axis=0).ravel()]

    result = least_squares(
        residual, np.zeros(n * 2), bounds=(-0.35, 0.35), max_nfev=250
    )
    err = np.linalg.norm(result.fun[: 3 * len(rows)].reshape(-1, 3), axis=1).max()
    # The rigid links cannot account for axial stretch. Record the residual.
    if not np.isfinite(err) or not np.isfinite(result.x).all():
        raise ValueError(
            f"Rest fit error {err:.1f} mm. Check arm markers and registration."
        )
    return angles(result.x), float(err)


def warm_start(arm, bends=None):
    if bends is not None:
        arm.reset_curved(bends)
    return trace(arm, inputs(WARM, MOTOR, HZ))


def motor_forces(table):
    """Apply the same motor order, delay and interpolation to every kgf table."""
    return forces(np.asarray(table) / MOTOR["force_kgf_per_step"], WARM)


class Program:
    """Convert each candidate to feasible tension ramps BEFORE simulation."""

    def __init__(self, cfg, geom):
        self.cfg, self.geom = cfg, geom
        self.bends, self.error = rest_fit(cfg, geom)
        x, y, _ = geom["center_mm"]
        self.azimuth = np.degrees(np.arctan2(y, x) - np.arctan2(55, 50))
        self.scale = min(
            1.0, (cfg["target_limit_kgf"] - rig.PRELOAD) * NEWTONS_PER_KGF / 49
        )
        # A guide can traverse the full envelope in the shortest 0.60 s ramp.
        self.stretch = max(
            1 / cfg["speed"],
            49 * self.scale / (NEWTONS_PER_KGF * 0.6 * cfg["slew_kgf_s"]),
        )
        self.approach = [self.frames(dt) for dt in (0.9, 0.65, 0.6)] + [
            round(1.25 * FPS)
        ]
        self.grab = 1 + sum(self.approach)

    def frames(self, dt):
        return int(np.ceil(dt * FPS * self.stretch))

    def initialize(self, arm):
        return warm_start(arm, self.bends)

    def check_route(self, sim):
        if self.cfg["cylinder"] == cylinder_r20.NAME:
            return cylinder_r20.check_path(sim["poses"], self.geom, self.cfg, RADII)

    def ramp(self, vectors, frames):
        knots = np.cumsum([0, *frames])
        levels = rig.PRELOAD + pulls(vectors) * self.scale / NEWTONS_PER_KGF
        u = np.arange(knots[-1] + 1)
        table = np.empty((len(u), 6))
        for motor, column in zip(MAPPING, levels.T, strict=True):
            table[:, motor] = np.interp(u, knots, column)
        # The predictor expects a virtual motor coordinate. This is internal only.
        return table / MOTOR["force_kgf_per_step"]

    def commands(self, previous, row, final=False):
        chunks = []
        if previous is not None:
            op = row[:2]
            chunks.append(
                self.ramp(
                    [previous, op, op, [0, 0], [0, 0]],
                    [self.frames(1), round(row[2] * FPS), self.frames(0.8), FPS],
                )[1:]
            )
        if not final:
            v = row[3:].reshape(3, 2)
            chunks.append(self.ramp([[0, 0], *v, v[-1]], self.approach))
        return np.vstack(chunks)


def prepare(cfg, snapshot, workers=6, seed=8):
    start = perf_counter()
    rig.check_config(cfg)
    geom = rig.geometry(snapshot["bodies"], cfg)
    target = scene(cfg, geom)
    program = Program(cfg, geom)
    nominal = Arm(target)
    initial = program.initialize(nominal)
    notes = []
    if initial["gap_mm"].min() < 1 or initial["separation_mm"].min() <= 0:
        notes.append("Twin predicts contact at the start")
    indices = list(cfg["marker_links"].values())
    pts = np.array([geom["markers_mm"][k] for k in cfg["marker_links"]])
    bias = np.linalg.norm(initial["poses"][-1, indices, :3] * 1000 - pts, axis=1).max()
    if bias > 6:
        notes.append(f"Settled twin differs from measured start by {bias:.1f} mm")
    goals = [Goal(*row) for row in cfg["goals"]] * cfg["rounds"]
    print(
        f"Planning {len(goals)} trials at {1 / program.stretch:.2f}× ramp speed, rest error {bias:.2f} mm",
        flush=True,
    )
    with ThreadPoolExecutor(max_workers=workers) as pool:
        timeline, trials = plan(target, goals, pool, seed, program)
    steps = timeline[len(WARM) :]
    sim = trace(nominal, forces(steps, WARM))
    try:
        via = program.check_route(sim)
    except ValueError as exc:
        notes.append(str(exc))
        via = None
    ids = {g: str(uuid4()) for g in goals}
    for i, (t, g) in enumerate(zip(trials, goals, strict=True)):
        for key in ("start", "hold", "release", "stop"):
            t[key] -= len(WARM)
        report = outcome(target, sim, t, g)
        if via is not None:
            report["via_tip"] = bool(via[t["start"] * 4 : t["hold"] * 4].any())
        issues = list(notes)
        if not report["rest"]["ready"]:
            issues.append("Twin predicts incomplete release")
        if not report["admissible"]:
            issues.append("Twin predicts overlap")
        t.update(
            uuid=str(uuid4()),
            goal_id=ids[g],
            goal=[g.winding, g.axial_mm, g.angle_deg],
            repetition=goals[: i + 1].count(g),
            prediction=report,
            path_note=" · ".join(issues),
        )
    job = dict(
        schema="grab-cylinder/1",
        session=str(uuid4()),
        setup=str(uuid4()),
        units="kgf_motor_order",
        rate=FPS,
        config=cfg,
        snapshot=snapshot,
        mapping=list(MAPPING),
        geometry=geom,
        model="VFP 2026-12-20",
        planning_s=perf_counter() - start,
        seed=seed,
        rest_fit_mm=program.error,
        rest_bias_mm=float(bias),
        ramp_scale=program.stretch,
        bend_scale=program.scale,
        posture_distance_mm=compare(sim, trials).tolist(),
        trials=trials,
        targets=(steps * MOTOR["force_kgf_per_step"]).tolist(),
    )
    if cfg.get("marker_clip") is not None:
        from marker_plan import solve

        result = solve(sim["poses"], geom, cfg)
        if "blocked" in result:
            # No recommendation. Preserve and recheck the registered mounting
            # directions instead of inventing a simulated clearance.
            geom["clip_targets"] = {
                name: dict(link=cfg["marker_links"][name]+1, front=front, up=up)
                for name, (front, up) in geom["clip_axes"].items()
            }
            for trial in trials:
                warning = f"No predicted clip clearance for {result['blocked']}. Check mounts."
                trial["path_note"] = " · ".join(filter(None, (trial["path_note"], warning)))
        else:
            geom["clip_targets"] = result["mounts"]
            job["min_ball_spacing_mm"] = result["min_ball_spacing_mm"]
        job["planning_s"] = perf_counter() - start
    rig.validate(job)
    return job, sim["poses"]


def fixture():
    """Synthetic registration and example limits solely for offline tests."""
    from opposite import case
    from target import axis

    obj = case()
    cfg = rig.profile()
    cfg.update(
        cylinder="arm_cyl_10mm",
        center_in_body_mm=[0, 0, 0],
        axis_in_body=axis(obj).tolist(),
        length_mm=obj.height_mm,
        model_to_base_yaw_deg=0,
        target_limit_kgf=5.2,
        trip_kgf=5.5,
        slew_kgf_s=9.0,
    )

    def body(xyz):
        return [*xyz, 0, 0, 0, 1]

    return cfg, dict(
        synthetic=True,
        bodies={
            "arm_base": body([0, 0, 0]),
            "arm_tip": body([0.0, 0.0, -float(sum(LENGTHS[:19]))]),
            cfg["cylinder"]: body(obj.position),
        },
    )
