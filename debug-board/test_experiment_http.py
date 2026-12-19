"""Exercise one simulated experiment through the control board HTTP proxy."""
import csv
import io
import json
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

            def request(path, data=None):
                headers = {"X-Spirob-Experiment": "1", "X-Experiment-Filename": "demo.csv"}
                try:
                    with urlopen(Request(base + path, data=data, headers=headers), timeout=20) as response:
                        return response.status, response.read()
                except HTTPError as error:
                    return error.code, error.read()

            try:
                status, page = request("/experiment-panel")
                self.assertEqual(status, 200)
                self.assertIn(b"Run an experiment", page)
                invalid = b"time_s,tendon_1\n0,0\n0.1,-1\n"
                status, error = request("/api/experiment/validate", invalid)
                self.assertEqual(status, 400)
                self.assertIn("Row 3", json.loads(error)["error"])
                valid = b"time_s,tendon_1\n0,0\n0.1,0.1\n0.2,0\n"
                status, info = request("/api/experiment/validate", valid)
                self.assertEqual(status, 200)
                self.assertEqual(json.loads(info)["rows"], 3)
                status, result = request("/api/experiment/run?all-points-clouds=1", valid)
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
            finally:
                for server in servers:
                    server.shutdown()
                    server.server_close()
                runner.close()


if __name__ == "__main__":
    unittest.main()
