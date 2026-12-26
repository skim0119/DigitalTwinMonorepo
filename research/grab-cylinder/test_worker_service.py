"""Exercise worker reuse and job isolation without Docker, SSH or the rig."""

from hashlib import sha256
import json
import os
import socket
import unittest
from unittest.mock import Mock, patch

import twin_compute
import worker_service


class WorkerServiceTest(unittest.TestCase):
    def test_reuse_across_probe_error_and_goals(self):
        listener = Mock()
        clients = []
        connections = []
        for idx, request in enumerate([None, "one", "invalid", "two"]):
            client, server = socket.socketpair()
            self.addCleanup(client.close)
            self.addCleanup(server.close)
            clients.append(client)
            connections.append((server, None))
            client.sendall(json.dumps(dict(request=request)).encode() + b"\n")
            if idx == 0:
                client.sendall(b"bundle\n")
            client.shutdown(socket.SHUT_WR)
        listener.accept.side_effect = connections

        def run(job, progress):
            request = job["request"]
            if request == "invalid":
                raise ValueError("invalid goal")
            progress("search")
            return request

        planner = Mock()
        planner.worker.side_effect = run
        with (
            patch.object(worker_service.socket, "socket") as factory,
            patch.object(worker_service, "install", return_value=planner) as install,
            patch.object(worker_service.traceback, "print_exc"),
            self.assertRaises(StopIteration),
        ):
            factory.return_value.__enter__.return_value = listener
            worker_service.serve()
        install.assert_called_once_with(b"bundle")
        planner.warmup.assert_called_once_with()
        responses = []
        for client in clients:
            with client.makefile("rb") as stream:
                responses.append([json.loads(line) for line in stream])
        progress = {"progress": "search"}
        self.assertEqual(
            responses,
            [
                [{"upload": True}, progress, {"result": None}],
                [progress, {"result": "one"}],
                [{"error": "invalid goal"}],
                [progress, {"result": "two"}],
            ],
        )

    def test_bundle_version_includes_contents(self):
        version = sha256(b"original").hexdigest()
        self.assertIn("version=" + version, twin_compute.command("original", ""))
        self.assertNotIn(version, twin_compute.command("changed", ""))
        with patch.dict(os.environ, PLANNER_VERSION=version):
            with self.assertRaisesRegex(ValueError, "checksum"):
                worker_service.install(b"changed")

    @patch("twin_compute.fingerprints", return_value={"solver": "sha"})
    @patch("preview.fits", return_value=[])
    def test_recheck_dependencies_and_reset_batch_override(self, *_):
        def batch_size(workers, progress):
            self.assertEqual(workers, 1)
            return os.getenv("SPIROB_BATCH_SIZE")

        job = dict(shared={"solver": "sha"}, fits=[], request={"workers": 4})
        with (
            patch.dict(os.environ),
            patch("twin_compute.simulate", side_effect=batch_size),
        ):
            self.assertEqual(twin_compute.worker(dict(job, batch_size="3"), None), "3")
            self.assertIsNone(twin_compute.worker(job, None))
            with self.assertRaisesRegex(ValueError, "version mismatch"):
                twin_compute.worker(dict(job, shared={"solver": "other"}), None)
            with self.assertRaisesRegex(ValueError, "Material options"):
                twin_compute.worker(dict(job, fits=["other"]), None)


if __name__ == "__main__":
    unittest.main()
