"""Read-only, laptop-side monitor for marker-circle JSONL recordings."""

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
from pathlib import Path
import shlex
import subprocess
import threading
import time
from urllib.parse import parse_qs, urlsplit

# One SSH connection. Only reads existing logs. Never imports motor or ROS code.
FOLLOW = """
import time, pathlib, json
root=pathlib.Path.home()/'marker-pilot'
current=None
f=None
check=0
while True:
    if time.monotonic()>=check:
        files=list(root.glob('marker-*.jsonl'))
        latest=max(files,key=lambda p:p.stat().st_mtime_ns,default=None)
        if latest and latest!=current:
            if f: f.close()
            f=latest.open()
            current=latest
            print(json.dumps(dict(kind='file',name=current.name)))
        check=time.monotonic()+0.5
    if f:
        for _ in range(500):
            pos=f.tell()
            line=f.readline()
            if not line.endswith(chr(10)):
                f.seek(pos)
                print(json.dumps(dict(kind='caught_up',age=time.time()-current.stat().st_mtime)))
                break
            print(line,end='')
    time.sleep(0.04)
"""


class Session:
    def __init__(self, name):
        self.meta = dict(
            name=name, radius=35, start=0, period=40, end="", acquired=None
        )
        self.rows = []
        self.updated = None
        self.last_stamp = None
        self.pose_time = 0

    def add(self, r):
        m = self.meta
        kind = r["kind"]
        if kind == "caught_up":
            self.updated = time.monotonic() - max(0, r["age"])
        elif kind == "geometry":
            m.update(radius=r["radius_mm"], start=r["start_deg"])
        elif kind == "protocol":
            m["period"] = r["period_s"]
        elif kind in ("abort", "complete"):
            m["end"] = r.get("reason") or kind
        elif kind == "sample":
            t = r["t"]
            if r["acquired"] and m["acquired"] is None:
                m["acquired"] = t
            if r["stamp"] != self.last_stamp:
                self.pose_time = t
                self.last_stamp = r["stamp"]
            row = [
                t,
                r["phase"],
                *r["world_xyz_mm"],
                *r["command"],
                *r["load"],
                r.get("pose_age_s", t - self.pose_time),
                r["laps"],
            ]
            if len(row) != 19 or not all(math.isfinite(x) for x in row):
                raise ValueError("Bad sample")
            self.rows.append([round(x, 6) for x in row])


lock = threading.Lock()
session = Session("")
linked = False


def follow():
    global session, linked
    while True:
        try:
            with subprocess.Popen(
                [
                    "ssh",
                    "-T",
                    "-o",
                    "BatchMode=yes",
                    "-o",
                    "ConnectTimeout=5",
                    "-o",
                    "ServerAliveInterval=3",
                    "-o",
                    "ServerAliveCountMax=2",
                    "spirob",
                    "python3 -u -c " + shlex.quote(FOLLOW),
                ],
                stdout=subprocess.PIPE,
                text=True,
            ) as proc:
                try:
                    for line in proc.stdout:
                        r = json.loads(line)
                        with lock:
                            linked = True
                            if r["kind"] == "file":
                                session = Session(r["name"])
                            else:
                                session.add(r)
                finally:
                    proc.terminate()
        except (OSError, ValueError, KeyError) as exc:
            print("Stream interrupted", exc, flush=True)
        with lock:
            linked = False
        time.sleep(3)


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        u = urlsplit(self.path)
        if self.headers.get("Host") not in (
            "127.0.0.1:" + str(self.server.server_port),
            "localhost:" + str(self.server.server_port),
        ):
            return self.send_error(403)
        if u.path == "/":
            data = Path(__file__).with_name("index.html").read_bytes()
            mime = "text/html; charset=utf-8"
        elif u.path == "/frames":
            q = parse_qs(u.query)
            try:
                offset = max(0, int(q.get("after", ["0"])[0]))
            except ValueError:
                return self.send_error(400)
            with lock:
                s = session
                if q.get("name", [""])[0] != s.meta["name"] or offset > len(s.rows):
                    offset = 0
                response = dict(
                    meta=s.meta.copy(),
                    offset=offset,
                    rows=s.rows[offset:],
                    linked=linked,
                    age=None if s.updated is None else time.monotonic() - s.updated,
                )
            data = json.dumps(response, separators=(",", ":"), allow_nan=False).encode()
            mime = "application/json"
        else:
            return self.send_error(404)
        self.send_response(200)
        self.send_header("Content-Type", mime)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--file", type=Path, help="Offline replay only")
    parser.add_argument("--port", type=int, default=8766)
    args = parser.parse_args()
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    if args.file:
        session = Session(args.file.name)
        with args.file.open() as f:
            for line in f:
                session.add(json.loads(line))
        session.meta["end"] = session.meta["end"] or "Recording"
    else:
        threading.Thread(target=follow, daemon=True).start()
    print(f"http://127.0.0.1:{args.port}", flush=True)
    server.serve_forever()
