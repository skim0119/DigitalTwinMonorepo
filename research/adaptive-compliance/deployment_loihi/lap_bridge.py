"""Private Pi stdio relay to a resident dual-compartment Loihi 1 network."""

from contextlib import ExitStack, contextmanager
from collections import deque
from pathlib import Path
import argparse
import json
import select
import shlex
import subprocess
import time
import re
import numpy as np
from dotenv import dotenv_values
from client_session import ROOT, directory
from loihi_client import LoihiClient, ControllerError
from loihi_protocol import Status
from clock_sync import clock_offset

NAME = "spirob_dual_add_v1"


@contextmanager
def board(folder):
    offset = clock_offset()
    client = LoihiClient(
        port=18765, token=dotenv_values(ROOT / ".env", interpolate=False)["LOIHI_TOKEN"]
    )
    with ExitStack() as stack:
        stack.callback(client.close)
        state = client.status()
        cfg = state["config"]
        if (
            state["backend"] != "loihi1"
            or state["state"] != "empty"
            or state["logging"]
            or state["fault"]
            or cfg["mode"] != "external"
            or cfg["ticks"] != 1
            or cfg["max_age_ms"] != 100
        ):
            raise RuntimeError(
                "Need idle, empty Loihi 1 in external one-tick mode with 100 ms age limit"
            )
        client.load_network(NAME)
        stack.callback(client.shutdown)
        client.initialize()
        recording = client.start_logging(level=3)
        stack.callback(client.stop_logging)
        info = client.start()
        stack.callback(client.stop)
        if (info["inputs"], info["outputs"]) != (6, 6):
            raise RuntimeError("Wrong network dimensions")
        stream = stack.enter_context(open(folder / "board.jsonl", "x"))
        print(
            json.dumps(dict(recording=recording, network=NAME, offset=offset)),
            file=stream,
            flush=True,
        )
        seq = tick = 0

        def step(q, source=None):
            nonlocal seq, tick
            if len(q) != 6 or any(type(n) is not int or not 0 <= n <= 32 for n in q):
                raise ValueError("Invalid drives")
            start = time.monotonic()
            try:
                r = client.step(
                    [n / 32 for n in q],
                    sequence=seq,
                    timestamp_us=int((time.time() + offset) * 1e6),
                    timeout_ms=450,
                )
            except ControllerError as exc:
                if exc.status != Status.STALE:
                    raise
                bits = None
            else:
                if (
                    r.network_tick != tick + 1
                    or r.source_sequence != seq
                    or r.payout_mm != 0
                    or not all(x in (0, 1) for x in r.output)
                ):
                    raise RuntimeError("Unexpected chip reply")
                tick += 1
                bits = list(map(int, r.output))
            print(
                json.dumps(
                    dict(
                        request=source,
                        seq=seq,
                        tick=tick,
                        q=q,
                        bits=bits,
                        ms=(time.monotonic() - start) * 1000,
                    )
                ),
                file=stream,
                flush=True,
            )
            # STALE consumes neither a server sequence number nor a chip tick.
            seq += int(bits is not None)
            return bits

        if step([0] * 6) != [0] * 6:
            raise RuntimeError("No quiet tick")
        yield step


RECEIVER = """
source ~/ros2_spirob_ws/install/setup.bash
p=$(ros2 pkg prefix motion_capture_tracking)
"$p/lib/motion_capture_tracking/spirob_natnet_receiver" --ros-args --params-file "$p/share/motion_capture_tracking/config/natnet.yaml" -r __node:=spirob_natnet -r /poses:=/spirob_natnet/poses -r /tf:=/spirob_natnet/tf -r /tf_static:=/spirob_natnet/tf_static -r /pointCloud:=/spirob_natnet/pointCloud >/dev/null &
rx=$!
trap 'kill -INT "$rx" 2>/dev/null || true' EXIT
sleep 5
kill -0 "$rx"
"""


def stream(poll, post, step, teacher, clock=time.monotonic):
    """Buffer historical frames only. Never insert a tick inside a teaching trace."""
    waiting = deque()
    seq = accepted = 0
    started = last = clock()
    due = None
    while True:
        now = clock()
        # Replenish the reserve after a slow tick before deciding to sleep.
        # Hardware service time counts towards pacing, including STALE retries.
        if teacher and waiting:
            while len(waiting) < 6:
                extra = poll(0)
                if extra is False:
                    break
                if extra is None:
                    raise RuntimeError("Pi closed with queued frames")
                waiting.append(extra)
            now = clock()
        if waiting and (now >= due or (teacher and len(waiting) >= 5)):
            i, q = waiting.popleft()
            if i != seq:
                raise RuntimeError("Pi sequence gap")
            bits = step(q, i)
            if teacher:
                # STALE leaves the board tick and sequence unchanged.
                for _ in range(3):
                    if bits is not None:
                        break
                    bits = step(q, i)
                if bits is None:
                    raise RuntimeError("Teaching frame repeatedly rejected")
            seq += 1
            accepted += int(bits is not None)
            post([i, accepted if bits is not None else None, bits])
            last = clock()
            # Drain bursts quickly and retain a small reserve for Wi-Fi gaps.
            due = now + 0.065 if teacher else last
            continue
        if not seq and now - started > 35:
            raise RuntimeError("No Pi samples")
        if not seq and now - last >= 0.025:
            # STALE did not refresh the hardware watchdog. Do not add
            # another polling interval before the next silent keepalive.
            for _ in range(3):
                quiet = step([0] * 6)
                if quiet is not None:
                    break
            if quiet != [0] * 6:
                raise RuntimeError("Loihi idle stream failed")
            last = clock()
            continue
        if seq and not waiting and now - last > 0.30:
            break
        timeout = 0.075 if not waiting else min(0.075, max(0, due - now))
        packet = poll(min(timeout, 0.025) if not seq else timeout)
        if packet is None:
            if waiting:
                raise RuntimeError("Pi closed with queued frames")
            break
        if packet is False:
            continue
        if due is None:
            due = clock() + (0.25 if teacher else 0.0)
        waiting.append(packet)
    return accepted, seq


def relay(kind, revision, folder, teacher=False, block=None, state="zero", copy=False, rigid_tip=False):
    if not re.fullmatch("[0-9a-f]{40}", revision):
        raise ValueError("Pass the full verified Pi commit")
    cmd = f'set -e\ncd ~/spirob_py_code\ntest "$(git rev-parse HEAD)" = {revision}\ngit diff --quiet HEAD -- research/adaptive-compliance/experiment research/adaptive-compliance/support control_core pins.json\n'
    if kind != "check":
        cmd += "flock -n ~/.spirob-experiment-hardware.lock true\n" + RECEIVER
    cmd += ".venv/bin/python -u research/adaptive-compliance/experiment/" + (
        "adaptive_laps.py --check"
        if kind == "check"
        else f"adaptive_laps.py --live {kind}"
    )
    if teacher:
        cmd += " --teacher"
    if rigid_tip:
        cmd+=" --rigid-tip"
    if copy:
        cmd+=" --copy"
    if block is not None:
        if block not in (2, 3) or kind not in ("clear", "adaptive") or not teacher:
            raise ValueError("Invalid physical block")
        cmd += f" --block {block} --state " + shlex.quote(state)
    proc = subprocess.Popen(
        [
            "ssh",
            "-T",
            "-o",
            "BatchMode=yes",
            "-o",
            "ConnectTimeout=5",
            "spirob",
            "bash -c " + shlex.quote(cmd),
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        bufsize=0,
    )

    recording = None

    def read():
        nonlocal recording
        line = proc.stdout.readline()
        if not line:
            return None
        if line.startswith(b"LOIHI "):
            return json.loads(line[6:])
        if line.startswith(b"Recording "):
            recording = line.decode().strip().split()[-1].split("/")[-1]
        print(line.decode().strip(), flush=True)
        return False

    def post(packet):
        proc.stdin.write((json.dumps(packet) + "\n").encode())

    try:
        request = read()
        while request is False:
            request = read()
        if request != [-1, [0] * 6]:
            raise RuntimeError("Pi handshake failed before motion")
        with board(folder) as step:
            post([-1, 0, [0] * 6])

            def poll(timeout):
                return (
                    read()
                    if select.select([proc.stdout], [], [], timeout)[0]
                    else False
                )

            accepted, seq = stream(poll, post, step, teacher)
            if teacher and kind == "check" and seq != 2600:
                raise RuntimeError(f"Teacher probe ended at {seq}/2600 frames")
    finally:
        proc.stdin.close()
        for line in proc.stdout:
            if not line.startswith(b"LOIHI "):
                print(line.decode().strip(), flush=True)
        print("Pi exit", proc.wait())
        if recording and re.fullmatch(
            r"adaptive-loihi-[a-z-]+-[0-9TZ.]+\.jsonl", recording
        ):
            import hashlib

            path = folder / recording
            subprocess.run(
                ["scp", "-q", "spirob:marker-pilot/" + recording, str(path)], check=True
            )
            digest = subprocess.check_output(
                [
                    "ssh",
                    "-T",
                    "spirob",
                    "cd ~/marker-pilot && sha256sum "
                    + recording
                    + " && flock -n ~/.spirob-experiment-hardware.lock true",
                ],
                text=True,
            ).split()[0]
            if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
                raise RuntimeError("Pi recording hash mismatch")
            import sys

            subprocess.run(
                [
                    sys.executable,
                    str(ROOT.parent / "experiment/lap_metrics.py"),
                    str(path),
                ],
                check=True,
            )
        elif kind != "check" and proc.returncode == 0:
            raise RuntimeError("Pi recording missing")
    if proc.returncode:
        raise RuntimeError("Check Pi logs and actual preload")
    return accepted, seq


def check_board(folder):
    # Six independent pulse responses. No Pi connection.
    with board(folder) as step:
        d = np.zeros(6, int)
        v = d.copy()
        matches = 0
        for i in range(6):
            for n in (10, 10, 0, 32, *([0] * 16)):
                q = np.eye(6, dtype=int)[i] * n
                # Only synthetic probes may be resubmitted after explicit STALE.
                # The server has not advanced, and the next tick is verified.
                for _ in range(3):
                    actual = step(q.tolist())
                    if actual is not None:
                        break
                if actual is None:
                    raise RuntimeError("Stale board probe")
                d = 3 * d // 4 + 32 * q
                v = v // 8 + 144 * q + d
                fired = v > 2048
                v[fired] = 0
                np.testing.assert_array_equal(actual, fired)
                matches += 6
        print("Matching board decisions", matches)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "mode", choices=("board", "check", "clear", "fixed", "adaptive")
    )
    parser.add_argument("--revision")
    parser.add_argument("--teacher", action="store_true")
    parser.add_argument("--block", type=int, choices=[2, 3])
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--copy",action="store_true")
    args = parser.parse_args()
    state = "zero"
    if args.resume:
        if not args.block or args.mode != "adaptive":
            parser.error("Resume only adaptive series")
        import sys

        sys.path.insert(0, str(ROOT.parent / "experiment"))
        from lap_metrics import audit

        prior = audit(args.resume)
        if not prior["complete_and_valid"] or prior["condition"] != "adaptive":
            raise ValueError("Invalid previous recording")
        with args.resume.open() as f:
            (state,) = [
                r["state"]
                for r in map(json.loads, f)
                if r["kind"] == "phase_checkpoint"
            ]
    dest = directory()
    if args.mode == "board":
        check_board(dest)
    elif args.revision:
        print(
            "Accepted / submitted",
            relay(args.mode, args.revision, dest, args.teacher, args.block, state,args.copy),
        )
    else:
        parser.error("Specify verified revision")
