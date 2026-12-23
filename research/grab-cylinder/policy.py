"""Shooting in tendon space for a known finite cylinder. Simulation only."""

from concurrent.futures import ThreadPoolExecutor
import json
import numpy as np
from plant import Arm, RADII, native
from target import ROOT
from spirob.data import NEWTONS_PER_KGF
from spirob.geometry import MAX_TENDON_FORCE_N
from spirob.twin_config import load_settings, motor_mapping

# Magnitude in N and direction in the base XY plane in degrees. These are
# reference solutions for seed 47. An optional fourth vector actively opens.
DEMO = np.array([[13.2, 45.0], [27.9, 66.8], [45.5, 21.2]])
SLOW = np.array([[0.0, 0.0], [33.54, 34.17], [43.64, 17.83]])
PROFILE_DEMO = np.vstack((DEMO, [19.0, 216.0]))
TIMES = np.array([0, 0.2, 0.9, 1.55, 2.15, 3.4, 4.9, 6.5])
FPS = 60
MAPPING = motor_mapping(ROOT / "experiment-runner/experiment_runner/config.ini")
PINS = json.loads((ROOT / "pins.json").read_text())
MOTOR = load_settings(ROOT / "digital-twin/settings.json")["motor"]


def pulls(vectors):
    """Resolve each desired bend between adjacent, pull-only guide directions."""
    magnitude, direction = np.asarray(vectors).T
    distance = abs((np.arange(6) * 60 - direction[:, None] + 180) % 360 - 180)
    weights = np.sin(np.deg2rad(np.maximum(60 - distance, 0))) / np.sin(np.pi / 3)
    return weights * magnitude[:, None]


def tendons(vectors, time, *, unwind=False):
    if np.shape(vectors) not in ((3, 2), (4, 2)):
        raise ValueError("Expected three bend vectors and an optional release vector")
    f = pulls(vectors)
    if unwind:
        if len(f) != 4:
            raise ValueError("Unwinding needs a fourth bend vector")
        # Steer out of the wrap while reducing the closing command. Holding
        # the counterbend until 5.15 s clears the cylinder before unloading.
        knots = [*TIMES[:6], 4.4, 5.15, 5.85, TIMES[-1]]
        return np.column_stack(
            [
                np.interp(
                    time,
                    knots,
                    [
                        0,
                        0.98,
                        *(0.98 + c[:3]),
                        0.98 + c[2],
                        0.98 + c[3],
                        0.98 + c[3],
                        0.98,
                        0,
                    ],
                )
                for c in f.T
            ]
        )
    # A small simulated baseline, removed smoothly at the end.
    tension = np.column_stack(
        [
            np.interp(time, TIMES, [0, 0.98, *(0.98 + c), 0.98 + c[-1], 0.98, 0])
            for c in f[:3].T
        ]
    )
    if len(f) == 4:
        pulse = np.interp(time, [4.3, 5.05, 5.8], [0, 1, 0])
        tension += pulse[:, None] * f[3]
    return tension


def schedule(vectors, motor=MOTOR, *, slow=False, unwind=False):
    stretch = 4 if slow else 1
    times = np.arange(1, round(TIMES[-1] * FPS * stretch) + 1) / FPS
    f = tendons(vectors, times / stretch, unwind=unwind)
    return quantize(f, motor)


def quantize(f, motor=MOTOR):
    scale = motor["force_kgf_per_step"] * NEWTONS_PER_KGF
    steps = np.empty_like(f)
    steps[:, MAPPING] = np.rint(f / scale)
    return steps, checked_rates(steps, motor)


def checked_rates(steps, motor=MOTOR):
    scale = motor["force_kgf_per_step"] * NEWTONS_PER_KGF
    if steps.ndim != 2 or steps.shape[1] != 6 or not len(steps):
        raise ValueError("Expected a nonempty sequence of six motor positions")
    rate = np.diff(steps, axis=0, prepend=np.zeros((1, 6))) * FPS
    if (
        not np.isfinite(steps).all()
        or not np.array_equal(steps, np.rint(steps))
        or steps.min() < 0
        or steps.max() > PINS["max_tightening_steps"]
        or abs(rate).max() > PINS["max_step_rate"]
        or steps.max() * scale
        > min(MAX_TENDON_FORCE_N, PINS["max_force_kgf"] * NEWTONS_PER_KGF)
    ):
        raise ValueError("Outside the simulated travel, rate or tension envelope")
    return rate


def inputs(steps, motor, hz):
    """Vectorized equivalent of Plant for a zero-backlash force model."""
    if hz % FPS or hz < FPS or motor["backlash_steps"]:
        raise ValueError("Use a multiple of 60 Hz and a zero-backlash motor model")
    delay = int(np.ceil(motor["command_delay_s"] * FPS))
    applied = np.pad(
        np.asarray(steps, dtype=float)[:, MAPPING], ((delay + 1, 0), (0, 0))
    )[: len(steps) + 1]
    # Match Plant.advance's two conversions exactly. Changing the rounding
    # order can select a different active contact during the unwind.
    applied *= motor["force_kgf_per_step"]
    applied *= NEWTONS_PER_KGF
    fraction = (np.arange(1, hz // FPS + 1) / (hz // FPS))[None, :, None]
    return (
        applied[:-1, None, :] + np.diff(applied, axis=0)[:, None, :] * fraction
    ).reshape(-1, 6)


def observe(target, poses, loads, hits):
    """Measure the arc between loaded side contacts in centerline order."""
    center = (
        poses[:, :, :3] + np.pad(poses[:, :-1, :3], ((0, 0), (1, 0), (0, 0)))
    ) * 0.5
    rot = target.rotation.as_matrix()
    local = (center - target.position) @ rot * 1000
    xyz = (hits[:, :, :3] - target.position) @ rot * 1000
    theta = np.unwrap(np.arctan2(local[..., 1], local[..., 0]), axis=1)
    # Pick the same angular branch as the corresponding link, even at a seam.
    phi = np.arctan2(xyz[..., 1], xyz[..., 0])
    angle = np.degrees(theta + np.angle(np.exp(1j * (phi - theta))))
    active = (
        (loads > 0.08)
        & (abs(xyz[..., 2]) < target.height_mm / 2 - 3)
        & (hits[..., 6] < 0.0002)
    )
    spread = np.maximum(
        0,
        np.where(active, angle, -1e3).max(axis=1)
        - np.where(active, angle, 1e3).min(axis=1),
    )
    # Follow the arm from proximal to distal, with the same cylinder frame
    # for both trials. No contact or a single loaded link has zero turn.
    rows = np.arange(len(active))
    first = active.argmax(axis=1)
    last = active.shape[1] - 1 - active[:, ::-1].argmax(axis=1)
    turn = np.where(active.any(axis=1), angle[rows, last] - angle[rows, first], 0.0)
    i, j = np.triu_indices(20, 3)
    sep = np.linalg.norm(center[:, i] - center[:, j], axis=2) - RADII[i] - RADII[j]
    return dict(
        span_deg=spread,
        turn_deg=turn,
        active=active,
        axial_mm=local[..., 2],
        gap_mm=hits[..., 6] * 1000,
        separation_mm=sep.min(axis=1) * 1000,
    )


def run(
    target,
    vectors,
    *,
    fit="vfp",
    hz=240,
    slow=False,
    motor=MOTOR,
    search=False,
    dynamic=True,
    stiffness=20000.0,
    unwind=False,
):
    steps, _ = schedule(vectors, motor, slow=slow, unwind=unwind)
    arm = Arm(target, fit=fit, hz=hz, dynamic=dynamic, stiffness=stiffness)
    if search:
        steps = steps[: round(3.4 * FPS) * (4 if slow else 1)]
    stride = hz // 30 if search else 1
    return rollout(arm, steps, motor, stride=stride)


def rollout(arm, steps, motor=MOTOR, *, stride=1):
    """Advance a persistent arm. Begin with idle motors and an empty delay queue."""
    hz = arm.hz
    rate = checked_rates(steps, motor)
    f = inputs(steps, motor, hz)
    p, loads = arm.advance(f, stride)
    h = arm.surface(p)
    t = np.arange(1, len(p) + 1) * stride / hz
    stats = observe(arm.target, p, loads, h)
    return dict(
        t=t,
        poses=p,
        normal_n=loads,
        contact=h,
        forces_n=f[stride - 1 :: stride],
        steps=steps,
        rate=rate,
        **stats,
    )


def summary(sim, slow=False):
    t = sim["t"] / (4 if slow else 1)
    hold = (t > 2.4) & (t <= 3.4)
    end = t >= 6
    span = sim["span_deg"][hold]
    turn = sim["turn_deg"][hold]
    links = sim["active"][hold]
    gap = sim["gap_mm"]
    return dict(
        min_span_deg=float(span.min()),
        winding=1 if turn.min() > 180 else -1 if turn.max() < -180 else 0,
        min_abs_turn_deg=float(np.abs(turn).min()),
        mean_span_deg=float(span.mean()),
        peak_overlap_mm=float(max(0, -gap.min())),
        min_loaded_links=int(links.sum(axis=1).min()),
        sustained_links=(np.flatnonzero(links.all(axis=0)) + 1).tolist(),
        min_nonlocal_gap_mm=float(sim["separation_mm"].min()),
        peak_tendon_n=float(sim["forces_n"].max()),
        release_gap_mm=float(gap[end].min()),
        released=bool(gap[end].min() > 5 and sim["normal_n"][end].max() == 0),
    )


def passed(stats):
    return (
        stats["min_span_deg"] > 180
        and stats["min_loaded_links"] >= 3
        and stats["peak_overlap_mm"] < 0.6
        and stats["min_nonlocal_gap_mm"] > 0
        and stats["released"]
    )


def search(target, *, seed=9, workers=6, slow=False, fit="vfp", iterations=7):
    """Cross-entropy search over a wind-up, approach and closing vector."""
    rng = np.random.default_rng(seed)
    native()
    az = np.degrees(np.arctan2(*target.position[1::-1]))
    mean = np.array([[16, az], [30, az], [40, az]])
    sd = np.array([[10, 32], [9, 24], [7, 32]])

    def score(vec):
        try:
            s = run(target, vec, fit=fit, slow=slow, search=True, dynamic=False)
        except (ValueError, RuntimeError):
            return -np.inf
        k = s["t"] > 2.4 * (4 if slow else 1)
        span = s["span_deg"][k]
        gap = s["gap_mm"]
        # Reward sustained opposing contacts and tight fit. Penalize running
        # out of barrel, deep indentation, high loads and potential self hits.
        return (
            0.6 * span.min()
            + 0.4 * span.mean()
            + 2 * s["active"][k].sum(axis=1).mean()
            - 3 * gap[k, 6:].clip(0).mean()
            - 0.45 * s["forces_n"].max()
            - 3 * max(0, abs(s["axial_mm"][k, 6:]).max() - target.height_mm / 2 + 8)
            - 10 * max(0, 4 - s["separation_mm"].min())
            - 50 * max(0, -gap.min() - 0.36)
        )

    candidates = []
    with ThreadPoolExecutor(workers) as pool:
        for gen in range(iterations):
            batch = rng.normal(mean, sd, (72, 3, 2))
            batch[:, :, 0] = np.clip(batch[:, :, 0], [0, 4, 18], [33, 43, 49])
            candidates.extend(zip(pool.map(score, batch), batch))
            candidates.sort(key=lambda pair: -pair[0])
            elite = np.stack([v for _, v in candidates[:16]])
            mean = elite.mean(axis=0)
            sd = np.maximum([1, 2], elite.std(axis=0) * 1.12)
            print(f"Round {gen + 1}   best score {candidates[0][0]:.1f}", flush=True)
    for score_value, vec in candidates[:30]:
        if not np.isfinite(score_value):
            break
        if fit == "profile":
            vec = np.vstack((vec, [19, vec[-1, 1] + 195]))
        if all(
            passed(summary(run(target, vec, hz=hz, slow=slow, fit=fit), slow))
            for hz in (240, 480, 960)
        ):
            return vec
    raise RuntimeError("No verified wrap and release in this search budget")
