"""Offline tension primitives and independent Newton/Warp replays."""

import base64
from collections import OrderedDict
from hashlib import sha256
from io import BytesIO
from threading import local
from time import perf_counter

import numpy as np

import goals
from plant import Arm
from policy import MAPPING, MOTOR, NEWTONS_PER_KGF, observe
from posture import HZ, seeded
from rig import POINT_SLEW, POINT_TARGET, PRELOAD, RATE
from rig_plan import motor_forces, scene, warm_start

STEP = MOTOR["force_kgf_per_step"]
SLEW = int(POINT_SLEW / RATE / STEP)
SUB = HZ // RATE
REST = np.full(6, PRELOAD)


def controls(path, initial=REST, *, fixed_timing=False):
    """Six loads in kgf plus minimum segment duration in seconds per row."""
    path = np.asarray(path, dtype=float)
    if (path.ndim != 2 or path.shape[1] != 7 or not len(path)
            or not np.isfinite(path).all() or path.min() < 0
            or path[:, :6].max() > POINT_TARGET or path[:, 6].max() > 30):
        raise ValueError("Expected bounded tendon knots and durations")
    prev = np.rint(initial / STEP)
    values = [prev[None]]
    ends = []
    elapsed = 0
    for row in path:
        target = np.rint(row[:6] / STEP)
        n = max(1, round(row[6] * RATE))
        if not fixed_timing:
            n = max(n, int(np.ceil(abs(target - prev).max() / SLEW)))
        values.append(np.rint(np.linspace(prev, target, n + 1)[1:]))
        elapsed += n * SUB
        ends.append(elapsed)
        prev = target
    kgf = np.vstack(values) * STEP
    part = np.arange(1, SUB+1)[None, :, None] / SUB
    return (kgf[:-1, None] + np.diff(kgf, axis=0)[:, None] * part).reshape(-1, 6), ends


def pack(**fields):
    buf = BytesIO()
    np.savez_compressed(buf, **fields)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def unpack(blob):
    with np.load(BytesIO(base64.b64decode(blob)), allow_pickle=False) as data:
        return dict(data)


def command_table(path, *, fixed_timing=False):
    kgf, ends = controls(path, fixed_timing=fixed_timing)
    table = np.empty((len(kgf)//SUB + 1, 6))
    table[:, MAPPING] = np.vstack([REST, kgf[SUB-1::SUB]])
    return table, np.asarray(ends) + SUB


_worker = local()
BLOCK = 640  # 20 complete Warp graph launches
CACHE_LIMIT = 160  # about 126 MiB of state and motion per worker
KNOT_BYTES = 128 * 1024**2


def cache_for(arm):
    context = (arm.target, arm.fit, arm.hz, arm.stiffness, arm.device, arm.dynamic,
               tuple(x.tobytes() for x in arm.state))
    if getattr(_worker, "context", None) != context:
        _worker.context = context
        _worker.cache = OrderedDict()
        _worker.knots = OrderedDict()
    return _worker


def knot_keys(forces, ends):
    # Hash expanded forces, including the motor delay. Each child retains
    # its own pending commands because expansion precedes slicing.
    digest = sha256()
    keys = {}
    prev = 0
    for end in ends:
        digest.update(forces[prev:end].tobytes())
        keys[int(end)] = digest.digest()
        prev = end
    return keys


def knot_runs(arm, cmds):
    """Resume each branch at its longest exact, unpadded motor prefix."""
    cache = cache_for(arm).knots
    runs = [None] * len(cmds)
    pending, states, stops = [], [], set()
    saved = 0
    for i, (forces, ends) in enumerate(cmds):
        keys = knot_keys(forces, ends)
        start = next((n for n in reversed(keys) if keys[n] in cache), 0)
        state = arm.state
        if start:
            cache.move_to_end(keys[start])
            poses, loads, state = cache[keys[start]]
            saved += start
            if start == len(forces):
                runs[i] = poses, loads
                continue
        pending.append((i, start, keys))
        states.append(state)
        stops.update(n-start for n in keys if n > start)
        if start:
            runs[i] = [np.empty((len(forces), *a.shape[1:]), a.dtype) for a in (poses, loads)]
            runs[i][0][:start], runs[i][1][:start] = poses, loads
    if not pending:
        return runs, saved
    # All worlds advance together. Capture a state before its world is padded,
    # even when siblings have different durations or different starting knots.
    controls = np.zeros((len(pending), max(stops), 6))
    for dest, (i, start, _) in zip(controls, pending, strict=True):
        suffix = cmds[i][0][start:]
        dest[:len(suffix)] = suffix
    prev = 0
    for stop in sorted(stops):
        parts, states = arm.branch(states, list(controls[:, prev:stop]))
        for (i, start, keys), part, state in zip(pending, parts, states, strict=True):
            length = len(cmds[i][0])
            if start+prev >= length:
                continue
            if runs[i] is None:
                runs[i] = [np.empty((length, *a.shape[1:]), a.dtype) for a in part]
            end = start+stop
            for dest, values in zip(runs[i], part, strict=True):
                dest[start+prev:end] = values
            if end in keys:
                cache[keys[end]] = (*(a[:end].copy() for a in runs[i]), state)
        prev = stop
        while sum(p.nbytes+n.nbytes for p, n, _ in cache.values()) > KNOT_BYTES or len(cache) > 48:
            cache.popitem(last=False)
    return runs, saved


def checkpointed(arm, commands):
    """Share exact prefixes within a batch and across consecutive worker requests."""
    cache = cache_for(arm).cache
    states = [arm.state] * len(commands)
    keys = [b""] * len(commands)
    parts = [[] for _ in commands]
    saved = 0
    for start in range(0, max(map(len, commands)), BLOCK):
        missing = {}
        ready = {}
        for i, f in enumerate(commands):
            if start >= len(f):
                continue
            block = f[start:start+BLOCK]
            # motor_forces already expanded the entire delayed table. The next
            # block therefore includes each branch's own pending commands.
            key = sha256(keys[i] + block.tobytes()).digest()
            keys[i] = key
            if key in cache:
                cache.move_to_end(key)
                ready[i] = cache[key]
                saved += len(block)
            else:
                missing.setdefault(key, []).append(i)
        if missing:
            ids = [group[0] for group in missing.values()]
            size = min(BLOCK, max(len(commands[i])-start for i in ids))
            rows = np.zeros((len(ids), size, 6))
            for row, i in zip(rows, ids, strict=True):
                block = commands[i][start:start+size]
                row[:len(block)] = block
            runs, final = arm.branch([states[i] for i in ids], list(rows))
            for (key, group), (poses, loads), state in zip(missing.items(), runs, final, strict=True):
                n = min(size, len(commands[group[0]])-start)
                entry = (poses[:n].copy(), loads[:n].copy(), state)
                if n == BLOCK:  # never resume from padding
                    cache[key] = entry
                    if len(cache) > CACHE_LIMIT:
                        cache.popitem(last=False)
                saved += (len(group)-1)*n
                for i in group:
                    ready[i] = entry
        for i, (poses, loads, state) in ready.items():
            states[i] = state
            parts[i].append((poses, loads))
    return [(np.concatenate(p), np.concatenate(n)) for p, n in
            (zip(*chunks, strict=True) for chunks in parts)], saved


def batch(arm, paths, initial, full, replay=False, checkpoints=True, screen_hz=10):
    cmds = []
    seam = checkpoints if isinstance(checkpoints, dict) else {}
    skip = seam.get("ticks", 0)
    extra = {}
    for path in paths:
        if initial is not None:
            # Backward unwrapping is a geometric guide, never a deployable path.
            kgf, ends = controls(path, initial)
            cmds.append((kgf * NEWTONS_PER_KGF, ends))
        else:
            table, ends = (path, [len(path)*SUB]) if replay else command_table(path)
            # Expand delayed commands before slicing. Check both the motor
            # history and the boundary before reusing a held material state.
            if skip and (skip != ends[seam["knot"]-1] or
                         sha256(table[:skip//SUB].tobytes()).hexdigest() != seam["digest"]):
                raise ValueError("Release prefix differs from the held checkpoint")
            cmds.append((motor_forces(table)[skip:], ends))
    commands = [f for f, _ in cmds]
    saved = skip*len(commands)
    if seam and not skip:
        (forces, ends), = cmds
        boundary = int(ends[seam["knot"]-1])
        start = perf_counter()
        before = arm.advance(forces[:boundary])
        extra.update(hold_seconds=perf_counter()-start,
                     held_state=pack(**{f"field{i}": x for i, x in enumerate(arm.state)}),
                     held_digest=sha256(table[:boundary//SUB].tobytes()).hexdigest())
        start = perf_counter()
        after = arm.advance(forces[boundary:])
        extra["return_seconds"] = perf_counter()-start
        runs = [tuple(np.concatenate(pair) for pair in zip(before, after, strict=True))]
    elif checkpoints and not skip and initial is None and not replay:
        if checkpoints == "knots":
            runs, saved = knot_runs(arm, cmds)
        else:
            runs, saved = checkpointed(arm, commands)
    else:
        runs = arm.predict_many(commands)
    output = []
    for (f, ends), (p, n) in zip(cmds, runs, strict=True):
        hits = arm.surface(p)
        sim = observe(arm.target, p, n, hits)
        step = 1 if full else HZ // screen_hz
        boundaries = np.asarray(ends)-skip
        ids = np.unique(np.r_[np.arange(step-1, len(p), step), boundaries[boundaries>0]-1])
        fields = dict(ticks=ids+1+skip, ends=ends, xyz=p[ids, :, :3]*1000, **extra,
                      turn=sim["turn_deg"], links=sim["active"].sum(1).astype("u1"),
                      gap=sim["gap_mm"].min(1), sep=sim["separation_mm"])
        if len(p) >= HZ:
            g = goals.measure(arm.target, dict(sim, poses=p), goals.Goal(1, 0, 90), HZ)
            if g["angle_deg"] is not None:
                fields["grasp"] = [g["axial_mm"], g["angle_deg"]]
        if full:
            fields.update(poses=p, normal=n, kgf=f/NEWTONS_PER_KGF, active=sim["active"])
        output.append(pack(**fields))
    return output, saved, sum(map(len, commands))+skip*len(commands)


def _batch_rows(paths, arm, initial, full, checkpoints, screen_hz):
    return batch(arm, paths, initial, full, False, checkpoints, screen_hz)


def _free_rows(paths, arm):
    """Exact motor-table replays for the whole-body viewer, without grasp scoring."""
    commands = [motor_forces(table) for table in paths]
    runs = arm.predict_many(commands, stride=SUB)
    return ([pack(xyz=(poses[:, :, :3] * 1000).astype("f4")) for poses, _ in runs],
            0, sum(map(len, commands)))


def restore(arm, state):
    snapshot = unpack(state)
    fields = tuple(snapshot[f"field{i}"] for i in range(len(arm.state)))
    if any(x.shape != ref.shape or x.dtype != ref.dtype or not np.isfinite(x).all()
           for x, ref in zip(fields, arm.state, strict=True)):
        raise ValueError("Invalid shared initial state")
    arm.state = fields


def run(cfg, geom, paths, backward=None, full=False, replay=False, checkpoints=True, origin=None,
        screen_hz=10, free_space=False):
    if type(screen_hz) is not int or screen_hz <= 0 or HZ % screen_hz:
        raise ValueError("Screening rate must divide the physics rate.")
    start = perf_counter()
    if free_space:
        # Batched Newton requires a cylinder allocation. Zero stiffness skips
        # the entire contact solve, including during preload.
        from target import sample

        arm = Arm(sample(47), fit=cfg["simulation_fit"], stiffness=0)
    else:
        arm = Arm(scene(cfg, geom), fit=cfg.get("simulation_fit", "vfp"))
    initial = None if backward is None else np.asarray(backward["force_n"]) / NEWTONS_PER_KGF
    if origin is not None:
        restore(arm, origin["state"])
        p = np.asarray([origin["start_pose"]])
    elif backward is None:
        p = warm_start(arm, cfg.get("rest_bends"))["poses"]
    else:
        arm = seeded(arm, np.asarray(backward["q"]))
        force = np.asarray(backward["force_n"])
        p, _ = arm.advance(np.tile(force, (8*HZ, 1)))
    state = pack(**{f"field{i}": x for i, x in enumerate(arm.state)})
    if not paths:
        return dict(state=state, start_pose=p[-1].tolist())
    if free_space:
        groups = goals.schedule_rows(_free_rows, paths, arm)
    elif replay:
        groups = [(0, len(paths), batch(arm, paths, initial, full, True, checkpoints))]
    else:
        groups = goals.schedule_rows(_batch_rows, paths, arm, initial, full, checkpoints, screen_hz)
    traces, counts = [], {}
    saved = total = 0
    for device, size, (items, skipped, ticks) in groups:
        counts[str(device)] = counts.get(str(device), 0) + size
        traces.extend(items)
        saved += skipped
        total += ticks
    return dict(traces=traces, saved_ticks=saved, total_ticks=total, device_rows=counts,
                seconds=perf_counter()-start, state=state,
                start_pose=p[-1].tolist(), device=arm.device)
