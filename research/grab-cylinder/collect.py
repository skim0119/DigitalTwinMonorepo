"""Collect independent dynamic trials with a MAP-Elites archive per cylinder."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import itertools
import json
import numpy as np
from plant import native
from policy import run, FPS, MAPPING, MOTOR
from target import ROOT, axis, sample, read_target
from task import encode, decode, evaluate, transitions, ZONES, INDICES, BOUNDARIES
from environment import scene_data
from spirob.paths import CONFIGS


def propose(rng, target, parents, n):
    """Keep fresh global samples and mutate parents from cells uniformly."""
    az = np.degrees(np.arctan2(*target.position[1::-1]))
    # Include both off-axis wind-ups and approaches crossing the bearing.
    vectors = rng.uniform(
        [4, -180, 8, az - 110, 34, az - 52],
        [31, 180, 41, az + 110, 49, az + 52],
        (n, 6),
    ).reshape(n, 3, 2)
    # Bias half the fresh proposals toward a sweeping approach. Start to
    # one side of the center bearing, then steer toward the high end.
    # Include the reflected sweep for nearly horizontal and reversed poses.
    m = (n - (3 * n // 4 if parents else 0)) // 2
    if m:
        tilt = axis(target)
        side = np.sign(np.cross(target.position, tilt)[2] * tilt[2]) or 1
        toward = rng.choice([side, -side], m, p=[0.75, 0.25])
        sweep = rng.uniform(
            [16, -85, 16, 25, 41, 12], [32, 10, 39, 64, 49, 39], (m, 6)
        ).reshape(m, 3, 2)
        sweep[:, :, 1] = az + toward[:, None] * sweep[:, :, 1]
        vectors[-m:] = sweep
    if parents:
        ids = rng.choice(len(parents), 3 * n // 4)
        for i, j in enumerate(ids):
            vectors[i] = parents[j] + rng.normal(0, [[3, 16], [3.5, 14], [2, 4.5]])
        vectors[:, :, 0] = np.clip(vectors[:, :, 0], [3, 3, 18], [33, 43, 49])
    return [encode(np.round(v, 2)) for v in vectors]


def quality(d):
    # Rank only within a behavior cell. Prefer generous contact margin, and
    # reduce tendon load, tip speed and proximity to an end cap.
    return (
        min(200, d["min_span_deg"])
        + 2 * min(4, d["min_loaded_links"])
        - 0.45 * d["peak_tendon_n"]
        - 8 * d["speed_m_s"]
        - 2 * max(0, 8 - d["end_margin_mm"])
    )


def measure(target, action):
    s = run(target, decode(action))
    d = evaluate(target, s)
    speed = np.linalg.norm(np.diff(s["poses"][:, -1, :3], axis=0), axis=1) * 240
    h = (s["t"] > 2.4) & (s["t"] <= 3.4)
    a = s["active"][h]
    z = (s["contact"][h, :, :3][a] - target.position) @ axis(target)
    outmost = float(np.abs(z).max(initial=0)) * 1000
    d.update(speed_m_s=float(speed.max()), end_margin_mm=target.height_mm / 2 - outmost)
    frames = slice(240 // FPS - 1, None, 240 // FPS)
    trace = dict(
        marker_m=s["poses"][frames][:, INDICES, :3].astype("f"),
        motor_steps=s["steps"].astype(np.int32),
        tendon_n=s["forces_n"][frames].astype("f"),
        normal_n=s["normal_n"][frames].astype("f"),
        span_deg=s["span_deg"][frames].astype("f"),
    )
    return d, *transitions(target, s, d), trace


def choose_examples(winners):
    """Choose one per occupied third. Prefer distinct initial guides."""
    groups = [[w for w in winners if w["zone"] == z] for z in range(3)]
    choices = itertools.product(*(g for g in groups if g))

    def key(choice):
        return (len(set(w["guide"] for w in choice)), sum(quality(w) for w in choice))

    return [w["id"] for w in max(choices, key=key)]


def collect(target, *, seed=842, rounds=5, batch=384, workers=6):
    if min(rounds, batch, workers) < 1:
        raise ValueError("Choose a positive round count, batch size and worker count")
    native()
    rng = np.random.default_rng(seed)
    out = (
        ROOT
        / "data/grab-cylinder"
        / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    )
    out.mkdir(parents=True)
    print(out, flush=True)
    (out / "scene.json").write_text(json.dumps(scene_data([target]), indent=2))
    config = dict(
        seed=seed,
        rounds=rounds,
        batch=batch,
        fit="vfp",
        hz=240,
        material=json.loads((CONFIGS / "vfp.json").read_text())["fit"],
        fps=FPS,
        marker_indices=INDICES,
        guide_to_motor=MAPPING,
        motor=MOTOR,
        decision_times_s=BOUNDARIES,
        zones=ZONES,
    )
    (out / "settings.json").write_text(json.dumps(config, indent=2))
    cells = {}
    actions, states, rewards, reports = [], [], [], []
    with (out / "episodes.jsonl").open("x") as log, ThreadPoolExecutor(workers) as pool:
        for gen in range(rounds):
            parents = [
                decode(actions[entries[0]["id"]])[:3] for entries in cells.values()
            ]
            batch_actions = propose(rng, target, parents, batch)
            traces = []
            for action, (r, obs, rews, trace) in zip(
                batch_actions, pool.map(lambda a: measure(target, a), batch_actions)
            ):
                r.update(id=len(actions), generation=gen)
                actions.append(action)
                states.append(obs)
                rewards.append(rews)
                reports.append(r)
                traces.append(trace)
                print(json.dumps(dict(**r, actions=action.tolist())), file=log)
                if r["success"] and r["zone"] >= 0:
                    cell = cells.setdefault((r["zone"], r["guide"]), [])
                    cell.append(r)
                    cell.sort(key=quality, reverse=True)
                    del cell[6:]
            log.flush()
            np.savez_compressed(
                out / f"motion-{gen:03d}.npz",
                id=np.arange(gen * batch, (gen + 1) * batch),
                t=np.arange(1, len(traces[0]["motor_steps"]) + 1) / FPS,
                **{k: np.stack([tr[k] for tr in traces]) for k in traces[0]},
            )
            print(
                f"Round {gen + 1}  {len(actions)} episodes  {sum(r['success'] for r in reports)} successful  {len(cells)} cells",
                flush=True,
            )

    winners = []
    with (out / "refinement.jsonl").open("x") as log:
        for key, ranked in sorted(cells.items()):
            for r in ranked:
                idx = r["id"]
                v = decode(actions[idx])
                checks = [
                    evaluate(target, run(target, v, hz=hz), hz) for hz in (480, 960)
                ]
                print(json.dumps(dict(id=idx, checks=checks)), file=log)
                if all(
                    c["success"]
                    and (c["zone"], c["guide"]) == key
                    and c["link"] == r["link"]
                    for c in checks
                ):
                    winners.append(dict(**r, vectors=v[:3].tolist(), checks=checks))
                    break
    examples = choose_examples(winners)
    np.savez_compressed(
        out / "episodes.npz",
        observations=states,
        actions=actions,
        rewards=rewards,
        success=[r["success"] for r in reports],
        zone=[r["zone"] for r in reports],
        guide=[r["guide"] for r in reports],
        elite=np.isin(np.arange(len(actions)), [w["id"] for w in winners]),
    )
    (out / "archive.json").write_text(
        json.dumps(dict(examples=examples, winners=winners), indent=2)
    )
    print(f"Verified {len(winners)} cells", flush=True)
    for idx in examples:
        s = reports[idx]
        np.savez_compressed(
            out / f"trial-{idx}.npz", **run(target, decode(actions[idx]))
        )
        print(
            f"{ZONES[s['zone']]}  trial {idx}  guide {s['guide']}  link {s['link']}  {s['touch_mm']:+.1f} mm  {s['min_span_deg']:.1f} deg",
            flush=True,
        )
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scene", help="One fixed cylinder in digital twin scene format")
    p.add_argument("--seed", type=int, default=842, help="Proposal seed")
    p.add_argument("--rounds", type=int, default=5)
    p.add_argument("--batch", type=int, default=384)
    p.add_argument("--workers", type=int, default=6)
    args = p.parse_args()
    target = read_target(args.scene) if args.scene else sample(47)
    collect(
        target,
        seed=args.seed,
        rounds=args.rounds,
        batch=args.batch,
        workers=args.workers,
    )


if __name__ == "__main__":
    main()
