"""Private, single-stream planning service and its in-container SSH relay.

The launcher runs this file with python -c. Only the relay reads SSH stdin.
One connection carries one request. Solver logging stays on the server's stdout.
"""

import hashlib
import json
import os
from pathlib import Path
import shutil
import socket
import sys
import time
import traceback


ADDRESS = "/tmp/planner.sock"


def relay():
    job = sys.stdin.buffer.readline()
    if not job:
        raise EOFError("Missing planner request")
    with socket.socket(socket.AF_UNIX) as connection:
        deadline = time.monotonic() + 10
        while True:
            try:
                connection.connect(ADDRESS)
                break
            except (FileNotFoundError, ConnectionRefusedError):
                if time.monotonic() >= deadline:
                    raise
                time.sleep(0.05)
        connection.sendall(job)
        with connection.makefile("rb") as stream:
            for line in stream:
                sys.stdout.buffer.write(b"TWIN " + line)
                if line == b'{"upload":true}\n':
                    connection.sendall(sys.stdin.buffer.readline())


def install(bundle):
    if hashlib.sha256(bundle).hexdigest() != os.environ["PLANNER_VERSION"]:
        raise ValueError("Planner bundle checksum mismatch")
    files = json.loads(bundle)["files"]
    root = Path("/tmp/study")
    root.mkdir()
    shutil.copytree(
        "/repo/numeric-rigidlink",
        root / "numeric-rigidlink",
        ignore=shutil.ignore_patterns(
            "research", "__pycache__", ".venv", ".git", "output*"
        ),
        symlinks=True,
    )
    for name in ("digital-twin", "experiment-runner", "pins.json"):
        (root / name).symlink_to(Path("/repo") / name)
    (root / "data").mkdir()
    (root / "data/digital-twin").symlink_to("/repo/data/digital-twin")
    for name, content in files.items():
        path = (root / name).resolve()
        if not path.is_relative_to(root):
            raise ValueError("Invalid planner file path")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
    sys.path.insert(0, str(root / "research/grab-cylinder"))
    import warp as wp

    wp.config.enable_backward = False
    import twin_compute

    return twin_compute


def send(connection, **event):
    connection.sendall(json.dumps(event, allow_nan=False).encode() + b"\n")


def serve():
    planner = None
    warm = False
    with socket.socket(socket.AF_UNIX) as listener:
        listener.bind(ADDRESS)
        listener.listen(8)
        while True:
            connection, _ = listener.accept()
            with connection, connection.makefile("rb") as stream:
                try:
                    connection.settimeout(60)
                    job = json.loads(stream.readline())
                    if planner is None:
                        connection.sendall(b'{"upload":true}\n')
                        planner = install(stream.readline().rstrip(b"\n"))
                    result = planner.worker(
                        job, lambda msg: send(connection, progress=msg)
                    )
                    send(connection, result=result)
                except (BrokenPipeError, ConnectionResetError, TimeoutError):
                    if planner is None:
                        raise
                    continue
                except Exception as exc:
                    traceback.print_exc()
                    try:
                        send(connection, error=str(exc))
                    except (BrokenPipeError, ConnectionResetError, TimeoutError):
                        pass
                    # Discard incomplete imports and failed GPU contexts.
                    if planner is None or isinstance(exc, (RuntimeError, MemoryError)):
                        raise
                    continue
            # A UI probe returns immediately. Compile on this same thread while
            # the operator configures the scene, never concurrently with a job.
            if not warm:
                if job["request"] is None:
                    planner.warmup()
                warm = True


if __name__ == "__main__":
    {"serve": serve, "relay": relay}[sys.argv[1]]()
