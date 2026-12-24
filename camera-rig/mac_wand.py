"""CW-500 registration using the running Mac lens preview and direct NatNet."""

import argparse
import base64
import subprocess
import shlex
from collections import deque
import json
import re
import socket
import select
import struct
import tempfile
import time
import urllib.request as request
from pathlib import Path
import numpy as np
import calibrate_pi as web
import wand_fit as wf
from mac_lens import DATA
import natnet
import stream_mocap as sm


class SnapshotTracking(web.Tracking):
    def point(self, when):
        return super().point(when, immediate=True)


class Direct(SnapshotTracking):
    def __init__(self, name, log, host):
        self.host = host
        self.issue = "Waiting for Motive"
        super().__init__(name, log)

    def run(self):
        while not self.done.is_set():
            try:
                self.listen()
            except (OSError, ValueError, struct.error) as e:
                self.issue = f"Motive {self.host} · {e} · retrying"
                self.done.wait(0.5)

    def listen(self):
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.settimeout(1.5)

            def send(kind, data=b""):
                sock.sendto(
                    struct.pack("<HH", kind, len(data)) + data, (self.host, 1510)
                )

            send(0, natnet.PING)
            names = None
            beat = time.monotonic()
            while not self.done.is_set():
                data, peer = sock.recvfrom(65535)
                now = time.monotonic_ns()
                if peer[0] != self.host or len(data) < 4:
                    continue
                if time.monotonic() - beat > 1:
                    send(10)
                    beat = time.monotonic()
                    if not names:
                        send(4)
                if data[0] == 1:
                    if data[264:266] != b"\x04\x02" or data[278]:
                        raise ValueError("Select NatNet 4.2 unicast")
                    send(4)
                elif data[0] == 5:
                    names = natnet.models(data)
                elif data[0] == 7 and names is not None:
                    if data[-6] & 2:
                        names = None
                        send(4)
                        continue
                    self.accept(data, names, now)

    def accept(self, data, names, now):
        _, poses, cloud = natnet.frame(data, names, now)
        bodies = sm.decode(poses)[2]
        if self.name in bodies:
            self.poses.append((now, bodies[self.name]))
        self.clouds.append(
            (
                now,
                np.frombuffer(cloud, "<f4", offset=sm.HEADER.size).reshape(-1, 3)
                * 1000,
            )
        )
        self.issue = (
            "" if self.name in bodies else f"Waiting for tracked body {self.name}"
        )


class Multicast(Direct):
    def __init__(self, name, log, group, interface, port):
        self.group, self.interface, self.port = group, interface, port
        super().__init__(name, log, f"{group}:{port}")

    def listen(self):
        with (
            socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as stream,
            socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as command,
        ):
            stream.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            stream.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEPORT, 1)
            stream.bind(("", self.port))
            stream.setsockopt(
                socket.IPPROTO_IP,
                socket.IP_ADD_MEMBERSHIP,
                socket.inet_aton(self.group) + socket.inet_aton(self.interface),
            )
            command.bind((self.interface, 0))
            source = None
            names = None
            last = requested = 0
            while not self.done.is_set():
                if time.monotonic() - last > 2:
                    self.issue = f"No multicast frames on {self.group}:{self.port}"
                    names = source = None
                for sock in select.select([stream, command], [], [], 0.25)[0]:
                    data, peer = sock.recvfrom(65535)
                    now = time.monotonic_ns()
                    if (
                        len(data) < 4
                        or struct.unpack_from("<H", data, 2)[0] != len(data) - 4
                    ):
                        continue
                    if sock is command:
                        if peer[0] == source and data[0] == 5:
                            names = natnet.models(data)
                        continue
                    if data[0] != 7 or source not in (None, peer[0]):
                        continue
                    source = peer[0]
                    self.host = source + " · multicast"
                    last = time.monotonic()
                    if data[-6] & 2:
                        names = None
                    if names is None:
                        self.issue = (
                            f"Receiving frames from {source} · waiting for body names"
                        )
                        if last - requested > 1:
                            command.sendto(struct.pack("<HH", 4, 0), (source, 1510))
                            requested = last
                    else:
                        self.accept(data, names, now)


class Relay(SnapshotTracking):
    host = "spirob · unicast"
    issue = "Connecting to spirob"

    def run(self):
        code = Path(__file__).with_name("wand_relay.py").read_text()
        command = (
            "cd ~/spirob_py_code && PYTHONPATH=stream-mocap .venv/bin/python -u -c "
            + shlex.quote(code)
            + " "
            + shlex.quote(self.name)
        )
        while not self.done.is_set():
            with subprocess.Popen(
                [
                    "ssh",
                    "-T",
                    "-o",
                    "BatchMode=yes",
                    "-o",
                    "ConnectTimeout=5",
                    "spirob",
                    command,
                ],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                text=True,
            ) as p:
                try:
                    self.receive(p)
                except (OSError, ValueError) as e:
                    self.issue = str(e)
                finally:
                    p.terminate()
            self.issue = "Pi link interrupted · reconnecting"
            self.done.wait(1)

    def receive(self, p):
        clocks = deque(maxlen=20)
        ping = 0
        while not self.done.is_set():
            now = time.monotonic_ns()
            if now - ping > (250_000_000 if len(clocks) < 5 else 2_000_000_000):
                p.stdin.write(str(now) + "\n")
                p.stdin.flush()
                ping = now
            if not select.select([p.stdout], [], [], 0.1)[0]:
                continue
            line = p.stdout.readline()
            arrival = time.monotonic_ns()
            if not line:
                return
            row = json.loads(line)
            if row[0] == "clock":
                clocks.append((arrival - row[1], (arrival + row[1]) // 2 - row[2]))
                continue
            if not clocks:
                continue
            rtt, offset = min(clocks)
            if rtt > 50_000_000:
                self.issue = "Synchronizing Pi clock"
                continue
            _, t, at, pose, raw = row
            cloud = np.frombuffer(base64.b64decode(raw), "<f4").reshape(-1, 3) * 1000
            self.clouds.append((t + offset, cloud))
            if pose:
                self.poses.append((at + offset, pose))
            self.issue = "" if pose else "Waiting for " + self.name

    def point(self, when):
        time.sleep(0.075)
        return super().point(when)


class Wand(web.Station):
    def __init__(self, host, group=None, interface="0.0.0.0", port=1511):
        self.url = "http://127.0.0.1:8770"
        self.key = re.search(
            "'X-Session':'([^']+)'",
            request.urlopen(self.url, timeout=3).read().decode(),
        )[1]
        status = json.loads(self.local("status"))
        if not status["live"]:
            self.local("open")
        name = status["name"]
        self.lens = json.loads((DATA / "intrinsics" / (name + ".json")).read_text())
        if self.lens["name"] != name or status["rms"] != self.lens["rms_px"]:
            raise ValueError("Finish lens calibration first")
        self.cam = dict(name=name, serial=self.lens["serial"])
        self.folder = Path(tempfile.mkdtemp(prefix="wand-", dir=DATA / name))
        self.log = (self.folder / "tracking.jsonl").open("w")
        self.tracking = (
            Relay(name, self.log)
            if host is None and not group
            else (
                Multicast(name, self.log, group, interface, port)
                if group
                else Direct(name, self.log, host)
            )
        )
        self.initial = None
        self.samples = []
        self.pending = self.solution = None
        self.settings = {}
        self.lock = False

    def local(self, cmd):
        r = request.Request(
            self.url,
            headers={"Origin": self.url, "X-Session": self.key},
            data=json.dumps(dict(action=cmd)).encode(),
        )
        return request.urlopen(r, timeout=3).read()

    def frame(self):
        data = json.loads(self.local("snapshot"))
        if "image" not in data:
            raise ValueError(data.get("error", "Restart the lens panel"))
        return data["stamp"], base64.b64decode(data["image"])

    def snapshot(self, sweep):
        stamp, jpg = self.frame()
        if self.samples and stamp <= self.samples[-1]["stamp"]:
            raise ValueError("Waiting for a new frame")
        if sweep and self.initial is None:
            self.initial = wf.seed(self.lens, self.samples)
        time.sleep(0.075)
        track = wf.history(self.tracking, stamp, sweep)
        pixels = None
        if sweep:
            gray = web.cv.imdecode(np.frombuffer(jpg, np.uint8), 0)
            pixels = wf.detect(
                gray, self.lens, np.array(self.initial["body_to_optical_mm"]), track
            )
        (self.folder / f"{stamp}.jpg").write_bytes(jpg)
        item = dict(
            stamp=stamp,
            track=track.tolist(),
            pixels=pixels,
            use=pixels is not None,
            automatic=sweep,
        )
        if sweep:
            self.samples.append(item)
            self.changed()
        else:
            self.pending = item
        return self.display(item, len(self.samples) - 1 if sweep else -1)

    def display(self, item, index):
        stamp = item["stamp"]
        return dict(
            stamp=str(stamp),
            index=index,
            image=base64.b64encode(
                (self.folder / f"{stamp}.jpg").read_bytes()
            ).decode(),
            pixels=item["pixels"],
            use=item["use"],
            sweep=len(item["track"]) > 1,
            rms=item.get("rms_px"),
            projected=item.get("projected"),
        )

    def changed(self):
        self.solution = None
        for row in self.samples:
            row.pop("rms_px", None)
            row.pop("projected", None)
        self.save("triplets", self.samples)

    def action(self, d):
        cmd = d["action"]
        if cmd == "status":
            issue = self.tracking.issue
            if not issue:
                try:
                    if (
                        not self.tracking.clouds
                        or time.monotonic_ns() - self.tracking.clouds[-1][0] > 200000000
                    ):
                        raise ValueError("Waiting for fresh mocap")
                    wf.triplet(self.tracking.clouds[-1][1])
                except ValueError as e:
                    issue = str(e)
            return dict(
                issue=issue,
                count=len(self.samples),
                seeds=sum(len(r["track"]) == 1 and r["use"] for r in self.samples),
                accepted=sum(len(r["track"]) > 1 and r["use"] for r in self.samples),
                rejected=sum(not r["use"] for r in self.samples),
                fit=bool(self.solution),
                name=self.cam["name"],
                host=self.tracking.host,
            )
        if cmd == "save" and self.solution:
            current = DATA / "intrinsics" / (self.cam["name"] + ".json")
            if json.loads(current.read_text()) != self.lens:
                raise ValueError("Lens changed. Restart wand calibration.")
            self.save("profile", self.solution)
            root = DATA / "mac-profiles"
            root.mkdir(exist_ok=True)
            dest = root / (self.cam["name"] + ".json")
            tmp = dest.with_suffix(".tmp")
            tmp.write_bytes((self.folder / "profile.json").read_bytes())
            tmp.replace(dest)
            return dict(message="Calibration saved · ready to record")
        if cmd in ("freeze", "sweep"):
            return self.snapshot(cmd == "sweep")
        if cmd in ("review", "edit", "exclude"):
            index = int(d["index"])
            if index < -1 or index >= len(self.samples):
                raise ValueError("Choose a saved frame")
            item = self.pending if index == -1 else self.samples[index]
            if item is None:
                raise ValueError("Capture again")
            if cmd == "review":
                return self.display(item, index)
            if str(item["stamp"]) != d["stamp"]:
                raise ValueError("Refresh this view")
            if cmd == "exclude":
                if index < 0:
                    raise ValueError("Choose a saved frame")
                item["use"] = False
            else:
                xy = np.array(d["pixels"], float)
                if xy.shape != (3, 2) or not np.all((xy >= 0) & (xy < [1280, 720])):
                    raise ValueError("Click all three centers")
                a, b, c = xy
                if (
                    np.linalg.norm(a - c) < 30
                    or np.dot(b - a, c - b) <= 0
                    or np.linalg.norm(b - a) + np.linalg.norm(b - c)
                    > np.linalg.norm(a - c) + 3
                ):
                    raise ValueError("Check order · short end, interior, long end")
                item.update(pixels=xy.tolist(), automatic=False, use=True)
                if index == -1:
                    self.samples.append(item)
                    self.pending = None
            if len(item["track"]) == 1:
                self.initial = None
            self.changed()
            return dict(message="View updated")
        if cmd == "fit":
            self.solution = None
            try:
                result = wf.fit(self.lens, self.samples)
            finally:
                self.save("triplets", self.samples)
            self.solution = dict(
                self.lens,
                **result,
                optics={},
                lock_focus=False,
                session=self.folder.name,
                kind="registration",
            )
            return dict(
                message=f"Delay {result['arrival_lag_ms']} ms · fit {result['registration_rms_px']:.2f} px · held out {result['validation_px']:.2f} px · {len(result['excluded_stamps'])} outliers"
            )
        raise ValueError("Unknown action")


class Page(web.Handler):
    def do_GET(self):
        if self.headers.get("Host") != "127.0.0.1:8771" or self.path != "/":
            return self.send_error(403)
        self.send(
            Path(__file__)
            .with_suffix(".html")
            .read_bytes()
            .replace(
                b"CALIBRATION_CSS",
                Path(__file__).with_name("calibration.css").read_bytes(),
            )
            .replace(b"SESSION_KEY", web.TOKEN.encode()),
            "text/html; charset=utf-8",
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--host", help="Use direct NatNet instead of the spirob relay")
    p.add_argument("--multicast", nargs="?", const="239.255.42.99")
    p.add_argument("--interface", default="0.0.0.0")
    p.add_argument("--port", type=int, default=1511)
    args = p.parse_args()
    web.PORT = 8771
    with web.ThreadingHTTPServer(("127.0.0.1", 8771), Page) as server:
        web.station = Wand(args.host, args.multicast, args.interface, args.port)
        try:
            server.serve_forever()
        finally:
            web.station.tracking.done.set()
            web.station.log.close()
