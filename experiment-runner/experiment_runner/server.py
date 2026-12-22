"""Serve uploaded force tables and synchronously return pose-aligned measurements."""
import argparse
import configparser
import csv
import fcntl
import json
import logging
import os
import re
import shutil
import sys
import threading
import time
from contextlib import contextmanager, nullcontext
from dataclasses import replace
from itertools import groupby
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlsplit

from .auxiliary import AUX_FIELDS
from .hardware import Calibration, Hardware
from .runner import CLOUD_DATA_FIELD, CLOUD_OFFSET_FIELD, POSE_SAMPLE_FIELD, Experiments, POSE_FIELDS, write_json
from .table import CSV_SIZE_ERROR, MAX_CSV, TENDONS, parse_table


def export(folder, mapping, *, filename="result.csv"):
    result = folder / filename
    cloud_path = folder / "point_clouds.csv"
    cloud_input = cloud_path.open(newline="") if cloud_path.is_file() else nullcontext()
    with cloud_input as clouds, (folder / "poses.csv").open() as poses, \
            (folder / "controls.csv").open() as controls, result.open("w", newline="") as out:
        writer = csv.writer(out)
        rows = csv.DictReader(poses)
        fields = ("target_kgf", "load_kgf", "sample_s")
        frame_fields = POSE_FIELDS[:3]
        pose_fields = POSE_FIELDS[4:]
        bodies = sorted({row["body"] for row in rows})
        poses.seek(0)
        rows = csv.DictReader(poses)
        cloud_columns = []
        cloud_rows = iter(())
        sync_columns = (POSE_SAMPLE_FIELD, CLOUD_OFFSET_FIELD) if POSE_SAMPLE_FIELD in rows.fieldnames else ()
        if clouds is not None:
            max_points = max((len(json.loads(row[CLOUD_DATA_FIELD])) for row in csv.DictReader(clouds)), default=0)
            clouds.seek(0)
            cloud_rows = csv.DictReader(clouds)
            cloud_columns = [*(f"cloud_{field}" for field in frame_fields), "point_cloud_count",
                             *(f"point_{index}_{axis}_m" for index in range(1, max_points + 1) for axis in "xyz")]
        writer.writerow([*frame_fields, *(f"{body}_{field}" for body in bodies for field in pose_fields),
                         *(f"{t}_{f}" for t in TENDONS for f in fields),
                         *(f"{t}_position_steps" for t in TENDONS), *cloud_columns, *sync_columns, *AUX_FIELDS])
        samples = csv.DictReader(controls)
        sample = next(samples, None)
        cloud = next(cloud_rows, None)
        latest = {}
        last_control = {}
        for _, frame_rows in groupby(rows, key=lambda row: row["elapsed_s"]):
            postures = {pose["body"]: pose for pose in frame_rows}
            row = next(iter(postures.values()))
            while sample and float(sample["elapsed_s"]) <= float(row["elapsed_s"]):
                last_control = sample
                latest[sample["tendon"]] = sample
                sample = next(samples, None)
            channels = [latest.get(TENDONS[motor], {}) for motor in mapping]
            cloud_values = []
            offset = ""
            if cloud and cloud[POSE_SAMPLE_FIELD] == row[POSE_SAMPLE_FIELD]:
                points = json.loads(cloud[CLOUD_DATA_FIELD])
                offset = cloud[CLOUD_OFFSET_FIELD]
                cloud_values = [*(cloud[k] for k in frame_fields), len(points), *(coordinate for point in points for coordinate in point)]
                cloud = next(cloud_rows, None)
            cloud_values.extend([""] * (len(cloud_columns) - len(cloud_values)))
            writer.writerow([*(row[k] for k in frame_fields),
                             *(postures.get(body, {}).get(k, "") for body in bodies for k in pose_fields),
                             *(channel.get(k, "") for channel in channels for k in ("setpoint", "load_kgf", "elapsed_s")),
                             *(channel.get("position_steps", "") for channel in channels),
                             *cloud_values, *((row[POSE_SAMPLE_FIELD], offset) if sync_columns else ()),
                             *(last_control.get(k, "") for k in AUX_FIELDS)])
    return result


HARDWARE_LOCK = Path.home() / ".spirob-experiment-hardware.lock"
FINISHED_RUNS = ("complete", "failed", "cancelled", "interrupted")


def prune_runs(runner, keep_runs, newest_id=None, *, eligible=None):
    candidates = []
    for manifest in runner.root.glob("*/run.json"):
        folder = manifest.parent
        if folder.is_symlink() or manifest.is_symlink():
            continue
        try:
            run = json.loads(manifest.read_text())
        except (OSError, ValueError):
            continue
        if (isinstance(run, dict) and run.get("id") == folder.name and run.get("label") == "LAN upload"
                and isinstance(run.get("created"), str) and run.get("status") in FINISHED_RUNS):
            candidates.append((folder.name == newest_id, run["created"], folder, run))
    for _, _, folder, run in sorted(candidates, key=lambda item: (item[0], item[1]), reverse=True)[keep_runs:]:
        if eligible is not None and not eligible(run):
            continue
        try:
            shutil.rmtree(folder)
        except OSError:
            logging.exception("Could not prune experiment run %s", folder.name)
        else:
            with runner.lock:
                runner.runs.pop(folder.name, None)
            logging.info("Pruned experiment run %s", folder.name)


@contextmanager
def natnet_capture(runner):
    from stream_mocap import Reader

    runner.cloud_ready.clear()
    stop = threading.Event()

    def listen():
        with Reader(cloud=runner.on_point_cloud) as reader:
            while not stop.is_set():
                reader.poll(.1)

    worker = threading.Thread(target=listen, name="marker-clouds", daemon=True)
    worker.start()
    try:
        if not runner.cloud_ready.wait(8) or not worker.is_alive():
            raise RuntimeError("NatNet did not provide a nonempty point cloud.")
        yield
    finally:
        stop.set()
        worker.join()


def handler(runner, mapping, *, live_mocap=False, keep_runs=0, prune_eligible=None):
    busy = threading.Lock()
    order = tuple(mapping.index(i) for i in range(6))

    def reply_json(request, status, data):
        body = json.dumps(data, allow_nan=False).encode()
        request.send_response(status)
        request.send_header("Content-Type", "application/json")
        request.send_header("Content-Length", str(len(body)))
        request.send_header("Cache-Control", "no-store")
        request.end_headers()
        request.wfile.write(body)

    def fail(request, status, message, detail=None):
        if request.headers.get("Accept") == "application/json":
            reply_json(request, status, {"error": detail or message})
        else:
            request.send_error(status, message, detail)

    def validate(raw):
        table = parse_table(raw, "force", "kgf", optional_tendons=True)
        table = replace(table, values=tuple(tuple(row[i] for i in order) for row in table.values))
        if not runner.simulated:
            runner.hardware.validate(table)
        return table

    class Upload(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == "/runs":
                runs = sorted((run for run in runner.list() if run.get("label") == "LAN upload"),
                              key=lambda run: run.get("created", ""), reverse=True)
                recent = []
                for run in runs:
                    run_id = run.get("id", "")
                    if not re.fullmatch(r"[0-9a-f]{32}", run_id):
                        continue
                    folder = runner.root / run_id
                    if folder.is_symlink() or not folder.is_dir():
                        continue
                    result = folder / "result.csv"
                    try:
                        size = (result.stat().st_size if not result.is_symlink()
                                and result.is_file() else None)
                    except OSError:
                        size = None
                    recent.append(dict(id=run_id, created=run.get("created"), status=run.get("status"),
                                       started=run.get("started"), recorded_duration_s=run.get("recorded_duration_s"),
                                       error=run.get("error"), filename=run.get("filename"),
                                       duration=run.get("table", {}).get("duration"),
                                       all_points_clouds=bool(run.get("all_points_clouds")),
                                       result_available=size is not None, result_size_bytes=size))
                    if len(recent) == 10:
                        break
                return reply_json(self, 200, {"runs": recent})
            match = re.fullmatch(r"/runs/([0-9a-f]{32})/result\.csv", self.path)
            if match:
                run_id = match.group(1)
                try:
                    run = runner.get(run_id)
                except KeyError:
                    return self.send_error(404)
                folder = runner.root / run_id
                result = folder / "result.csv"
                if (run.get("label") != "LAN upload" or folder.is_symlink()
                        or result.is_symlink() or not result.is_file()):
                    return self.send_error(404)
                try:
                    with result.open("rb") as stream:
                        self.send_response(200)
                        self.send_header("Content-Type", "text/csv")
                        self.send_header("Content-Disposition", f'attachment; filename="spirob-{run_id}.csv"')
                        self.send_header("Content-Length", str(os.fstat(stream.fileno()).st_size))
                        self.end_headers()
                        shutil.copyfileobj(stream, self.wfile)
                except FileNotFoundError:
                    self.send_error(404)
                return
            if self.path == "/observation":
                if live_mocap:
                    runner.request_mocap()
                with runner.lock:
                    data = dict(server_time_s=time.monotonic(),
                                poses=runner.live_poses.copy(), controls=runner.live_controls,
                                motor_mapping=list(mapping))
                body = json.dumps(data, allow_nan=False).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if self.path != "/status":
                return self.send_error(404)
            with HARDWARE_LOCK.open("a") as lock:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    state = "ready"
                except BlockingIOError:
                    state = "paused"
                if busy.locked():
                    state = "running"
            body = json.dumps({"state": state}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_request(self, code="-", size="-"):
            if self.path not in ("/status", "/runs") or code != 200:
                super().log_request(code, size)

        def do_POST(self):
            try:
                url = urlsplit(self.path)
                params = parse_qs(url.query, keep_blank_values=True)
                if (url.path not in ("/run", "/validate") or url.fragment or params.keys() - {"unit", "all-points-clouds"}
                        or params.get("unit", ["N"]) not in (["N"], ["kgf"])
                        or params.get("all-points-clouds", [""]) not in ([""], ["1"])
                        or (url.path == "/validate" and params)):
                    raise ValueError("Use POST /validate or POST /run with optional unit=N or unit=kgf and all-points-clouds=1")
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= MAX_CSV:
                    raise ValueError(CSV_SIZE_ERROR)
                self.connection.settimeout(15)
                raw = self.rfile.read(length)
                if len(raw) != length:
                    raise ValueError("Incomplete upload")
                table = validate(raw)
                if url.path == "/validate":
                    return reply_json(self, 200, {"valid": True, "rows": len(table.times),
                                                  "duration_s": table.duration, "unit": "kgf"})
                if not busy.acquire(False):
                    fail(self, 409, "Experiment already running")
                    return
                try:
                    with HARDWARE_LOCK.open("a") as lock:
                        try:
                            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                        except BlockingIOError:
                            fail(self, 409, "Experiment runner paused: motors in use")
                            return
                        if live_mocap:
                            runner.request_mocap()
                        clouds = "all-points-clouds" in params
                        receiver = natnet_capture(runner) if clouds and live_mocap else nullcontext()
                        with receiver:
                            if live_mocap:
                                # Cold starts must pass the same arm pose check before motion.
                                deadline = time.monotonic() + 8
                                runner.request_mocap()
                                while True:
                                    try:
                                        runner.check_required_bodies((), time.monotonic(), "arm_")
                                        break
                                    except RuntimeError:
                                        if time.monotonic() >= deadline:
                                            raise
                                        time.sleep(.05)
                            previous_worker = runner.worker
                            try:
                                run, = runner.submit(table, raw, "LAN upload", 1, body_prefix="arm_",
                                                     all_points_clouds=clouds)
                                filename = unquote(self.headers.get("X-Experiment-Filename", ""))
                                filename = filename.replace("\\", "/").rsplit("/", 1)[-1][:255]
                                if filename and not any(ord(char) < 32 or ord(char) == 127 for char in filename):
                                    try:
                                        with runner.lock:
                                            saved = runner.runs[run["id"]]
                                            saved["filename"] = filename
                                            write_json(runner.root / run["id"] / "run.json", saved)
                                    except OSError:
                                        logging.exception("Could not save uploaded filename for %s", run["id"])
                            finally:
                                # Keep the hardware lock even if writing metadata fails
                                # after the worker has already started.
                                worker = runner.worker
                                if worker is not None and worker is not previous_worker:
                                    worker.join()
                        run = runner.get(run["id"])
                        if keep_runs:
                            prune_runs(runner, keep_runs, run["id"], eligible=prune_eligible)
                        if run["status"] != "complete":
                            self.log_error("Experiment %s %s: %r", run["id"], run["status"], run.get("error"))
                            fail(self, 503, run["status"], run.get("error"))
                            return
                        folder = runner.root / run["id"]
                        pending = export(folder, mapping, filename="result.csv.part")
                        pending.replace(folder / "result.csv")
                        stream = (folder / "result.csv").open("rb")
                finally:
                    busy.release()
            except ValueError as error:
                fail(self, 400, str(error))
                return
            except RuntimeError as error:
                fail(self, 503, "Experiment unavailable", str(error))
                return
            with stream:
                if self.headers.get("Prefer") == "return=minimal":
                    return reply_json(self, 200, {"complete": True})
                self.send_response(200)
                self.send_header("Content-Type", "text/csv")
                self.send_header("Content-Disposition", 'attachment; filename="result.csv"')
                self.send_header("Content-Length", str(os.fstat(stream.fileno()).st_size))
                self.end_headers()
                shutil.copyfileobj(stream, self.wfile)
    return Upload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("config.ini"))
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--runs", type=Path, default=Path("server-runs"))
    parser.add_argument("--keep-runs", type=int, metavar="N", default=0,
                        help="Physical run cleanup is disabled; 0 preserves all run files")
    args = parser.parse_args()
    if args.keep_runs != 0:
        parser.error("Physical runs must be verified in a local archive before cleanup; use --keep-runs 0")
    logging.basicConfig(level=logging.INFO, stream=sys.stdout, format="%(asctime)s %(levelname)s %(message)s")
    config = configparser.ConfigParser()
    with args.config.open() as stream:
        config.read_file(stream)
    mapping = tuple(map(int, config["actuation"]["motors"].split(",")))
    if sorted(mapping) != list(range(6)):
        parser.error("motors must list each motor 0 through 5 exactly once")
    pins = json.loads(Path("pins.json").read_text())
    hardware = Hardware(Calibration.force_only(pins))
    runner = Experiments(args.runs, hardware)
    try:
        upload = handler(runner, mapping, live_mocap=True)
        with ThreadingHTTPServer((args.host, args.port), upload) as server:
            logging.info("Experiment runner listening on %s:%s. NatNet poses available on demand.", *server.server_address)
            runner.start_mocap(on_demand=True)
            server.serve_forever()
    finally:
        runner.close()
