"""Plan from an unloaded VFP state. All candidate motion runs on private copies."""

from dataclasses import asdict, dataclass

import numpy as np

from opposite import PLANS
from plant import LENGTHS
from policy import FPS, MOTOR, TIMES, pulls, quantize, rollout, schedule
from task import INDICES, decode, encode, evaluate

GRASP_FRAMES = round(TIMES[-1] * FPS)
ENTRY_FRAMES = round(0.9 * FPS)
CLEAR_MM = 3.0


def idle(seconds):
    return np.zeros((round(seconds * FPS), 6))


def pulse(magnitude, direction, dwell, *, settle=0.4):
    """A quantized bend, unload and dwell. Finish with the motor delay drained."""
    if not (0 <= magnitude <= 48 and 0 <= dwell <= 2 and 0.4 <= settle <= 60):
        raise ValueError("Invalid simulation pulse")
    ramp = round(0.7 * FPS)
    end = ramp + round(dwell * FPS)
    frames = np.arange(1, end + ramp + round(settle * FPS) + 1)
    envelope = np.interp(frames, [0, ramp, end, end + ramp], [0, 1, 1, 0])
    force = 0.98 + pulls([[magnitude, direction]])
    return quantize(envelope[:, None] * force)[0]


@dataclass(frozen=True)
class Move:
    winding: int
    vectors: list
    clear: list | None = None

    def commands(self):
        grasp = schedule(decode(encode(self.vectors)), unwind=True)[0]
        return grasp if self.clear is None else np.vstack((pulse(*self.clear), grasp))


def rest_info(sim, hz):
    """Qualify a recent observed window. A stationary marker needn't be centered."""
    window = round(0.25 * hz)
    tail = round(0.25 * FPS) + int(np.ceil(MOTOR["command_delay_s"] * FPS))
    if (
        len(sim["steps"]) < tail
        or sim["steps"][-tail:].any()
        or sim["forces_n"][-window:].any()
    ):
        raise ValueError("Rest requires unloaded motors and a drained command queue")
    markers = sim["poses"][-window:, INDICES, :3] * 1000
    drift = np.linalg.norm(markers - markers[-1], axis=2).max()
    gap = sim["gap_mm"][-window:].min()
    if drift > 3:
        raise ValueError("Markers still moving more than 3 mm in 250 ms")
    if gap <= 5 or sim["normal_n"][-window:].any():
        raise ValueError("Resting arm is in contact or too near the cylinder")
    if sim["separation_mm"].min() <= 0 or sim["gap_mm"].min() <= -0.6:
        raise ValueError(
            "History exceeds the simulated overlap or self-separation limit"
        )
    return dict(
        markers_mm=markers[-1].tolist(), drift_mm=float(drift), gap_mm=float(gap)
    )


def clearance(sim, window=slice(None)):
    gap = float(sim["gap_mm"][window].min())
    clear = (
        gap > CLEAR_MM
        and not sim["normal_n"][window].any()
        and sim["separation_mm"][window].min() > 0
    )
    return dict(entry_gap_mm=gap, entry_clear=bool(clear))


def assess(target, sim, hz, winding, start=0, stop=None):
    """Score a complete segment, keeping the original hold and release windows."""
    stop = len(sim["steps"]) if stop is None else stop
    grip = stop - GRASP_FRAMES
    if not 0 <= start <= grip or stop > len(sim["steps"]):
        raise ValueError("Incomplete maneuver")
    k = hz // FPS
    data = {
        key: val[grip * k : stop * k]
        for key, val in sim.items()
        if key not in ("steps", "rate")
    }
    data["t"] = np.arange(1, GRASP_FRAMES * k + 1) / hz
    report = evaluate(target, data, hz)
    opening = slice(start * k, (grip + ENTRY_FRAMES) * k)
    report.update(clearance(sim, opening))
    report["success"] = (
        report["entry_clear"] and report["success"] and report["winding"] == winding
    )
    return report


def verify(arms, move):
    """Require the requested direction, clean approach, sustained wrap and release."""
    reports = {}
    steps = move.commands()
    for arm in arms:
        sim = rollout(arm.fork(), steps)
        report = assess(arm.target, sim, arm.hz, move.winding)
        reports[arm.hz] = report
        if not report["success"]:
            return None
    return reports


def rank(arm, move):
    """Fast screen only. Subsample contact output, keep the full integration rate."""
    try:
        steps = move.commands()[: -(GRASP_FRAMES - round(3.4 * FPS))]
        sim = rollout(arm.fork(), steps, stride=arm.hz // FPS)
    except (ValueError, RuntimeError):
        return -np.inf, False
    hold = slice(-FPS, None)
    turn = move.winding * sim["turn_deg"][hold]
    links = sim["active"][hold].sum(1).min()
    gap = sim["gap_mm"]
    clear = gap[: -round(2.5 * FPS)].min()
    overlap = -gap.min()
    sep = sim["separation_mm"].min()
    score = (
        0.7 * turn.min()
        + 0.3 * turn.mean()
        + 2 * links
        - 30 * max(0, 4 - clear)
        - 150 * max(0, overlap - 0.4)
        - 40 * max(0, 1 - sep)
        - gap[hold, 10:].clip(0).mean()
        - 35 * max(0, 3 - links)
    )
    possible = (
        turn.min() > 180
        and links >= 3
        and clear > CLEAR_MM
        and overlap < 0.6
        and sep > 0
    )
    return score, possible


def solve(arms, rest, winding, pool, *, seed=8, rounds=6):
    """Cross-entropy shooting for the demo cylinder, conditioned on the current state."""
    if winding not in PLANS:
        raise ValueError("Choose +1 or -1")
    direct = Move(winding, PLANS[winding])
    checks = verify(arms, direct)
    if checks:
        return dict(move=asdict(direct), checks=checks, candidates=0)
    arm = arms[0]
    markers = np.asarray(rest["markers_mm"])
    delta = markers.copy()
    delta[:, 2] += np.cumsum(LENGTHS)[INDICES] * 1000
    displacement = np.linalg.norm(delta, axis=1).max()
    opposite = np.degrees(np.arctan2(*(-markers[-1, 1::-1])))
    away = np.degrees(np.arctan2(*(-arm.target.position[1::-1])))
    offset = (opposite - away + 180) % 360 - 180
    # Center the initial clearing samples opposite the residual tip bend.
    # Explore lighter corrections and skipping the pulse when already far away.
    mean = np.array(
        [
            min(47, 0.65 * displacement + 8),
            away + offset,
            0.61,
            *np.ravel(PLANS[winding][:2]),
            48,
            PLANS[winding][2][1],
        ]
    )
    sd = [8, 21, 0.26, 8, 42, 8, 28, 3, 14]
    rng = np.random.default_rng(seed)
    elite = []
    best, best_arc = None, 180
    for generation in range(rounds):
        batch = rng.normal(mean, sd, size=(64, 9))
        cols = [0, 2, 3, 5, 7]
        batch[:, cols] = np.clip(
            batch[:, cols], [4, 0.1, 1, 3, 28], [48, 1.6, 30, 43, 49]
        )
        if generation == 0 and abs(offset) > 80:
            batch[:24, 0] = 0
        moves = [
            Move(
                winding,
                [*row[3:].reshape(3, 2).tolist(), PLANS[winding][-1]],
                row[:3].tolist() if row[0] else None,
            )
            for row in batch
        ]
        results = pool.map(lambda m: rank(arm, m), moves)
        scored = sorted(zip(results, batch, moves), key=lambda r: -r[0][0])
        for (_, possible), _, move in scored:
            if possible and (checks := verify(arms, move)):
                arc = min(r["min_abs_turn_deg"] for r in checks.values())
                if arc > best_arc:
                    best, best_arc = dict(move=asdict(move), checks=checks), arc
                break
        # Spend a few more rounds seeking a 10 degree margin on marginal wraps.
        if best and (best_arc >= 190 or generation >= 2 or generation == rounds - 1):
            return dict(**best, candidates=(generation + 1) * len(batch))
        elite = sorted(elite + scored, key=lambda r: -r[0][0])[:10]
        top = np.stack([row for _, row, _ in elite])
        mean = top.mean(0)
        sd = np.maximum([2, 5, 0.12, 2, 10, 1.5, 5, 1, 3], top.std(0) * 1.1)
    return None
