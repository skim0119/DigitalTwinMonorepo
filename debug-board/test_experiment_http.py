"""Exercise one simulated experiment through the control board HTTP proxy."""
import csv
import io
import json
from concurrent.futures import ThreadPoolExecutor
from http.server import ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
import unittest
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from board_http import Handler
from experiment_runner import server as experiment_server
from experiment_runner.runner import Experiments


class ExperimentHttpTest(unittest.TestCase):
    def test_validation_run_and_saved_download(self):
        class Board:
            def action(self, _action, _values):
                return {"running": False, "tool": None}

        with TemporaryDirectory() as directory, \
                patch.object(experiment_server, "HARDWARE_LOCK", Path(directory) / "hardware.lock"), \
                patch("experiment_runner.diagnostics.save_diagnostics"):
            runner = Experiments(Path(directory) / "runs")
            upstream = ThreadingHTTPServer(("127.0.0.1", 0),
                                           experiment_server.handler(runner, tuple(range(6))))
            board = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
            board.board = Board()
            board.extra_status = dict
            board.experiment_port = upstream.server_port
            servers = (upstream, board)
            for server in servers:
                threading.Thread(target=server.serve_forever, daemon=True).start()
            base = f"http://127.0.0.1:{board.server_port}"

            def request(path, data=None, *, direct=False):
                headers = {"X-Spirob-Experiment": "1", "X-Experiment-Filename": "demo.csv",
                           "Accept": "application/json"}
                address = f"http://127.0.0.1:{upstream.server_port}" if direct else base
                try:
                    with urlopen(Request(address + path, data=data, headers=headers), timeout=20) as response:
                        return response.status, response.read()
                except HTTPError as error:
                    return error.code, error.read()

            try:
                status, page = request("/experiment-panel")
                self.assertEqual(status, 200)
                self.assertIn(b"Upload CSV", page)
                self.assertIn(b"Design profile", page)
                invalid = b"time_s,tendon_1\n0,0\n0.1,-1\n"
                status, error = request("/api/experiment/validate", invalid)
                self.assertEqual(status, 400)
                self.assertIn("Row 3", json.loads(error)["error"])
                valid = b"time_s,tendon_1\n0,0\n0.1,0.1\n0.2,0\n"
                status, info = request("/api/experiment/validate", valid)
                self.assertEqual(status, 200)
                self.assertEqual(json.loads(info)["rows"], 3)
                acquiring, allow_acquire = threading.Event(), threading.Event()
                running, allow_finish = threading.Event(), threading.Event()
                flock = experiment_server.fcntl.flock
                open_hardware = runner.hardware.open

                def delay_first_lock(fd, flags):
                    if not acquiring.is_set():
                        acquiring.set()
                        if not allow_acquire.wait(10):
                            raise TimeoutError("Timed out waiting to acquire the hardware lock")
                    return flock(fd, flags)

                def hold_run(*args):
                    open_hardware(*args)
                    running.set()
                    if not allow_finish.wait(10):
                        raise TimeoutError("Timed out waiting to finish the simulated run")

                with patch.object(experiment_server.fcntl, "flock", side_effect=delay_first_lock), \
                        patch.object(runner.hardware, "open", side_effect=hold_run), \
                        ThreadPoolExecutor(max_workers=1) as executor:
                    first = executor.submit(request, "/api/experiment/run?all-points-clouds=1", valid)
                    try:
                        self.assertTrue(acquiring.wait(5))
                        _, state = request("/api/experiment/status")
                        self.assertEqual(json.loads(state)["state"], "running")
                        status, error = request("/api/experiment/run", valid)
                        self.assertEqual((status, json.loads(error)["error"]), (409, "Experiment already running"))
                        allow_acquire.set()
                        self.assertTrue(running.wait(5))
                        for path, direct in (("/api/experiment/run", False), ("/run?unit=kgf", True)):
                            status, error = request(path, valid, direct=direct)
                            self.assertEqual((status, json.loads(error)["error"]), (409, "Experiment already running"))
                        _, history = request("/api/experiment/runs")
                        self.assertEqual(len(json.loads(history)["runs"]), 1)
                    finally:
                        allow_acquire.set()
                        allow_finish.set()
                    status, result = first.result(timeout=15)
                self.assertEqual(status, 200)
                self.assertEqual(json.loads(result), {"complete": True})
                _, history = request("/api/experiment/runs")
                run, = json.loads(history)["runs"]
                self.assertEqual(run["filename"], "demo.csv")
                self.assertTrue(run["all_points_clouds"] and run["result_available"])
                status, download = request(f"/api/experiment/runs/{run['id']}/result.csv")
                self.assertEqual(status, 200)
                self.assertIn(b"point_cloud_count", download)
                self.assertEqual(run["result_size_bytes"], len(download))
                self.assertIsNotNone(run["started"])
                rows = list(csv.DictReader(io.StringIO(download.decode())))
                self.assertAlmostEqual(run["recorded_duration_s"],
                                       float(rows[-1]["elapsed_s"]) - float(rows[0]["elapsed_s"]))
                status, _ = request("/api/experiment/run", valid)
                self.assertEqual(status, 200)
            finally:
                for server in servers:
                    server.shutdown()
                    server.server_close()
                runner.close()


if __name__ == "__main__":
    unittest.main()
