"""Exercise worker reuse and job isolation without Docker, SSH or the rig."""

from hashlib import sha256
from concurrent.futures import ThreadPoolExecutor
from threading import Event
import json
import os
import socket
import subprocess
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np

import goals
import twin_compute
import worker_service


class WorkerServiceTest(unittest.TestCase):
    def test_release_generation_order_and_recovery(self):
        import release_cem
        cfg = dict(speed=1)
        geom = dict(axis=[1., 0., 0.])
        opts = dict(prefix=[[.1]*6+[1.]]*2, count=9, rounds=3)

        def scores(paths):
            return [dict(cost=float(np.sum(p)), valid=True, gap=1., rms=2.) for p in paths]

        expected = release_cem.optimize(cfg, geom, progress=Mock(), dispatch=scores, **opts)
        frozen = dict(state="shared", ticks=480, start=[[0]*3])
        for fail in (False, True):
            def remote(host, request, progress):
                json.dumps(request, allow_nan=False)
                if request["operation"] == "release_origin":
                    return frozen.copy()
                self.assertEqual(request["operation"], "release_rows")
                self.assertEqual(request["origin"], frozen)
                if fail and host == "a":
                    raise OSError("disconnected")
                return dict(reports=scores(request["rows"]))

            with patch("twin_compute.remote", side_effect=remote):
                result = twin_compute.compute(["a", "b"], "release_cem", cfg, geom, 1,
                                              Mock(), **opts)
            self.assertEqual(result["paths"], expected["paths"])
            self.assertEqual(result["scores"], expected["scores"])
            self.assertEqual(sum(result["machine_rows"].values()), 27)
            self.assertEqual(set(result["machine_rows"]), {"b"} if fail else {"a", "b"})

    def test_faster_device_claims_more_work_in_order(self):
        released = Event()

        def score(group):
            if group[0] == 0:
                self.assertTrue(released.wait(3))
            if group[-1] == 23:
                released.set()
            return list(group)

        with ThreadPoolExecutor(1) as pool:
            helper = goals.BatchHelper(pool)
            token = goals.batch_helper.set(helper)
            try:
                groups = goals.schedule_rows(score, list(range(24)))
            finally:
                goals.batch_helper.reset(token)
        self.assertEqual(helper.completed, 3)
        self.assertEqual([i for _, _, batch in groups for i in batch], list(range(24)))

    def test_lost_gpu_retries_without_dropping_candidates(self):
        helper = goals.BatchHelper(Mock())
        helper.pool.submit.return_value.result.side_effect = RuntimeError("GPU lost")
        token = goals.batch_helper.set(helper)
        try:
            groups = goals.schedule_rows(list, list(range(17)))
        finally:
            goals.batch_helper.reset(token)
        self.assertTrue(helper.failed)
        self.assertEqual([i for _, _, batch in groups for i in batch], list(range(17)))

    def test_shared_goal_reorders_hosts_and_retries_disconnect(self):
        finished = Event()

        def remote(host, request, progress):
            paths = request["paths"]
            if host == "slow":
                self.assertTrue(finished.wait(3))
                raise OSError("offline")
            finished.set()
            return dict(state="same", traces=paths, total_ticks=len(paths), saved_ticks=0,
                        device_rows={"0":len(paths)})

        with patch("twin_compute.remote", side_effect=remote):
            out = twin_compute.compute(["slow","fast"], "path_rollout", {}, {}, 1,
                                       Mock(), paths=list(range(25)))
        self.assertEqual(out["traces"], list(range(25)))
        self.assertEqual(out["device_rows"], {"fast/0":25})
        self.assertEqual(out["total_ticks"], 25)

    def test_distributed_posture_workers_use_same_population(self):
        from posture import CASES
        c, a, r = CASES["horizontal"]
        cfg = dict(cylinder=f"arm_cyl_{r}mm", length_mm=180)
        geom = dict(center_mm=c, axis=a)
        def coordinator(arm, dispatch, **kwargs):
            return dispatch([(np.array([i]),np.zeros(6)) for i in range(19)],True)
        def remote(host, request, progress):
            self.assertEqual(request["operation"], "posture_rows")
            self.assertTrue(request["final"])
            return dict(reports=[q[0] for q, _ in request["rows"]])
        with patch("twin_compute.remote", side_effect=remote), patch("posture.conditioned", coordinator):
            result = twin_compute.compute(["a","b"], "posture", cfg, geom, 1, Mock(),
                                          sign=-1, requests=[[-1,0,90]], rounds=3)
        self.assertEqual(result, list(range(19)))

    @patch("gpu_monitor.subprocess.run")
    def test_telemetry_excludes_viewer_activity(self, run):
        import gpu_monitor
        run.return_value.stdout = ("0, 96\n1, 55\nPROCESSES\nPID\n24\n"
                                   "ACTIVITY\n0 24 C 19 0\n0 81 C 77 0\n1 - - - -\n")
        self.assertEqual(gpu_monitor.sample("kole"), [
            dict(host="kole",gpu=0,total=96,planner=19),
            dict(host="kole",gpu=1,total=55,planner=None)])

    @patch("twin_compute.remote", return_value={})
    def test_rest_bends_reach_worker(self, remote):
        bends = np.full((19, 3), .001).tolist()
        twin_compute.compute("kole", "path_rollout", dict(rest_bends=bends), {}, 1, Mock(), paths=[])
        self.assertEqual(remote.call_args.args[1]["cfg"]["rest_bends"], bends)

    @patch.dict(os.environ)
    def test_short_generation_shares_less_work_with_viewer(self):
        os.environ.pop("SPIROB_BATCH_SIZE", None)
        arm = Mock(device="cuda:0")
        arm.validate.side_effect = lambda item, stride: item
        pool = Mock()
        arm.predict_many.side_effect = lambda items, stride: [(i, 0) for i in items]
        pending = pool.submit.return_value
        pending.done.return_value = True
        pending.result.return_value = [(i, 0) for i in range(22, 32)]
        token = goals.batch_helper.set(goals.BatchHelper(pool))
        try:
            with patch("goals.observe_trace", side_effect=lambda a, f, s, p, n: p):
                scores = list(goals.predict_map(None, arm, range(32), int, lambda i, sim: sim))
        finally:
            goals.batch_helper.reset(token)
        arm.predict_many.assert_called_once_with(list(range(22)), 1)
        pool.submit.assert_called_once_with(arm.predict_many, list(range(22, 32)), 1)
        self.assertEqual(scores, list(range(32)))

    @patch.dict(os.environ, SPIROB_BATCH_SIZE="2")
    def test_two_devices_keep_scoring_order_and_tail(self):
        from plant import Arm

        for slow, diverged in [(False, False), (True, False), (True, True)]:
            with self.subTest(slow=slow, diverged=diverged):
                order, local, other = [], [], []
                arm = Mock(device="cuda:0", validate=Arm.validate)
                helper = Mock()

                def predict(inputs, stride, log=local):
                    self.assertEqual(stride, 4)
                    ids = [int(f[0, 0]) for f in inputs]
                    log.append(ids)
                    return [(idx, 0) for idx in ids]

                def submit(method, inputs, stride):
                    self.assertEqual(method, arm.predict_many)
                    pending = Mock()
                    pending.done.return_value = not slow
                    pending.result.return_value = predict(inputs, stride, other)
                    if diverged:
                        pending.result.side_effect = FloatingPointError()
                    return pending

                arm.predict_many.side_effect = predict
                helper.submit.side_effect = submit

                def score(i, sim=None):
                    order.append(i)
                    return -i if sim is None else sim

                def commands(i):
                    return np.full((4, 6), -1 if i == 2 else i)

                stats = goals.BatchHelper(helper)
                token = goals.batch_helper.set(stats)
                try:
                    with patch("goals.observe_trace", side_effect=lambda a, f, s, p, n: p):
                        actual = list(goals.predict_map(None, arm, range(9), commands, score, 4))
                finally:
                    goals.batch_helper.reset(token)
                self.assertEqual(order, list(range(9)))
                self.assertEqual(stats.completed, 0 if diverged else 2)
                self.assertFalse(stats.failed)
                self.assertEqual(other, [[3], [8]] if slow else [[3], [6, 7]])
                self.assertEqual(local, [[0, 1], [4, 5], [6, 7]] if slow else [[0, 1], [4, 5], [8]])
                failed = [2, 3, 8] if diverged else [2]
                self.assertEqual(actual, [-i if i in failed else i for i in range(9)])

    def test_helper_failure_retries_locally_in_order(self):
        for failure in ("submit", "result"):
            with self.subTest(failure=failure):
                pool, arm = Mock(), Mock()
                if failure == "submit":
                    pool.submit.side_effect = RuntimeError("closed pool")
                else:
                    pool.submit.return_value.done.return_value = False
                    pool.submit.return_value.result.side_effect = RuntimeError("lost GPU")
                arm.predict_many.side_effect = lambda values, stride: values
                stats = goals.BatchHelper(pool)
                token = goals.batch_helper.set(stats)
                try:
                    batches = ((i, {0: i}) for i in range(6))
                    results = list(goals._predict_groups(batches, arm, 1))
                finally:
                    goals.batch_helper.reset(token)
                self.assertTrue(stats.failed)
                pool.submit.assert_called_once()
                self.assertEqual([(i, row) for (i, _), row in results],
                                 [(i, [i]) for i in range(6)])

    @patch("twin_compute.fingerprints", return_value={})
    @patch("preview.fits", return_value=[])
    @patch("twin_compute._helper_pool")
    def test_only_failed_helpers_are_retired(self, pool, *_):
        job = dict(shared={}, fits=[], request={})
        progress = Mock()

        def simulate(**kw):
            helper = goals.batch_helper.get()
            helper.completed = 3
            helper.failed = failed
            return "ok"

        with (
            patch.dict(os.environ, SPIROB_HELPER_GPU="GPU-0"),
            patch("twin_compute.simulate", side_effect=simulate),
        ):
            failed = False
            self.assertEqual(twin_compute.worker(job, progress), "ok")
            progress.assert_called_with("Second GPU completed 3 batches")
            pool.return_value.shutdown.assert_not_called()
            pool.cache_clear.assert_not_called()
            failed = True
            self.assertEqual(twin_compute.worker(job, progress), "ok")
            pool.return_value.shutdown.assert_called_once_with(wait=False, cancel_futures=True)
            pool.cache_clear.assert_called_once()
            self.assertIsNone(goals.batch_helper.get())

    @patch("twin_compute.fingerprints", return_value={})
    @patch("preview.fits", return_value=[])
    @patch("twin_compute._helper_pool")
    def test_gpu_selection_is_per_request(self, pool, *_):
        job = dict(shared={}, fits=[], request={}, gpu_count="2")
        with (
            patch.dict(os.environ, SPIROB_HELPER_GPU="GPU-0"),
            patch("twin_compute.simulate", side_effect=lambda **kw: goals.batch_helper.get()),
        ):
            self.assertIs(twin_compute.worker(job, None).pool, pool.return_value)
            self.assertEqual(twin_compute.worker(dict(job, request=None), None)["gpus"], 2)
            self.assertEqual(
                twin_compute.worker(dict(job, request=None, gpu_count="1"), None)["gpus"], 1
            )
            self.assertIsNone(goals.batch_helper.get())
            self.assertIsNone(twin_compute.worker(dict(job, gpu_count="1"), None))
            with self.assertRaisesRegex(ValueError, "SPIROB_PLANNER_GPUS"):
                twin_compute.worker(dict(job, gpu_count="0"), None)
            del os.environ["SPIROB_HELPER_GPU"]
            self.assertIsNone(twin_compute.worker(job, None))
            self.assertEqual(twin_compute.worker(dict(job, request=None), None)["gpus"], 1)
            pool.assert_called_once()

    def test_twin_discovery_and_gpu_selection(self):
        shell = """
        flock() { :; }
        docker() {
            case "$1" in
                ps) printf '%s\\n' $TWINS ;;
                inspect)
                    [ "$2" != --type ] || return 1
                    [ "$4" = unrelated ] || echo /repo/numeric-rigidlink ;;
                run) printf '%s\\n' "$@" >&2 ;;
            esac
        }
        """ + twin_compute.command("", "").replace(
            "nvidia-smi --query-gpu=uuid --format=csv,noheader", 'printf "%s" "$GPUS"'
        )
        with tempfile.TemporaryDirectory() as tmp:
            def launch(twins, ids):
                return subprocess.run(
                    ["sh", "-c", shell], text=True, capture_output=True,
                    env=dict(os.environ, XDG_RUNTIME_DIR=tmp, GPUS=ids, TWINS=twins),
                )

            for twins, error in [("", "No running"), ("unrelated", "No running"),
                                 ("first second", "Multiple SpiRob")]:
                result = launch(twins, "GPU-A")
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(error, result.stderr)
                self.assertNotIn("--volumes-from", result.stderr)

            for ids, devices, primary, helper in [
                ("GPU-A", "device=GPU-A", "GPU-A", ""),
                ("GPU-A\nGPU-B", '"device=GPU-A,GPU-B"', "GPU-B", "GPU-A"),
                ("", None, None, None),
            ]:
                result = launch("unrelated custom-id", ids)
                if not ids:
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn("No NVIDIA GPU", result.stderr)
                    continue
                self.assertEqual(result.returncode, 0, result.stderr)
                args = result.stderr.splitlines()
                self.assertEqual(args[args.index("--volumes-from") + 1], "custom-id:ro")
                self.assertEqual(args[args.index("--gpus") + 1], devices)
                self.assertIn("CUDA_VISIBLE_DEVICES=" + primary, args)
                self.assertIn("SPIROB_HELPER_GPU=" + helper, args)

    def test_worker_replacement_waits_for_auto_removal(self):
        shell = """
        flock() { :; }
        sleep() { remaining=$((remaining-1)); }
        docker() {
            case "$1" in
                ps) echo viewer ;;
                inspect)
                    if [ "$2" != --type ]; then
                        echo /repo/numeric-rigidlink
                    elif [ "$4" = -f ]; then
                        case "$scenario" in
                            current) echo "existing $uid true:viewer:$version" ;;
                            unmanaged) echo "existing other true:viewer:old" ;;
                            exiting) echo "existing $uid false:viewer:old" ;;
                            *) echo "existing $uid true:viewer:old" ;;
                        esac
                    else
                        [ "$remaining" -gt 0 ]
                    fi ;;
                stop) echo "stop $4" >&2 ;;
                run)
                    [ "$remaining" -eq 0 ] || return 1
                    echo replacement ;;
                exec) echo "relay $3" ;;
            esac
        }
        """ + twin_compute.command("new", "").replace(
            "nvidia-smi --query-gpu=uuid --format=csv,noheader", "echo GPU-A"
        )
        with tempfile.TemporaryDirectory() as tmp:
            for scenario, remaining, expected in [
                ("current", 2, "relay existing"),
                ("upgrade", 2, "relay replacement"),
                ("exiting", 2, "relay replacement"),
                ("stuck", 100, "Timed out waiting"),
                ("unmanaged", 2, "Unmanaged container"),
            ]:
                with self.subTest(scenario=scenario):
                    result = subprocess.run(
                        ["sh", "-c", shell], text=True, capture_output=True, timeout=5,
                        env=dict(os.environ, XDG_RUNTIME_DIR=tmp, scenario=scenario,
                                 remaining=str(remaining)),
                    )
                    stops = [line for line in result.stderr.splitlines() if line.startswith("stop ")]
                    self.assertEqual(stops, ["stop existing"] if scenario in ("upgrade", "stuck") else [])
                    if expected.startswith("relay"):
                        self.assertEqual(result.returncode, 0, result.stderr)
                        self.assertEqual(result.stdout.strip(), expected)
                    else:
                        self.assertNotEqual(result.returncode, 0)
                        self.assertIn(expected, result.stderr)
                        self.assertEqual(result.stdout, "")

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
