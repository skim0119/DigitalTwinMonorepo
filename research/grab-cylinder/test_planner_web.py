"""Exercise the browser contract offline. No network connections or drives."""

from types import SimpleNamespace
import json
import threading
import time
import unittest
from unittest.mock import Mock, patch

import numpy as np

import planner_web
import rig
from rig_plan import fixture


class PlannerTest(unittest.TestCase):
    def setUp(self):
        self.cfg, snap = fixture()
        snap["updating"] = list(snap["bodies"])
        self.ui = Mock()
        self.ui.load.return_value = self.cfg
        self.ui.snapshot.return_value = snap
        args = SimpleNamespace(
            live=False, profile="test", workers=4, mac_cameras=False, video_dir=None
        )
        self.planner = planner_web.Planner(args, self.ui)

    @patch(
        "cylinder_r20.read_spirob",
        return_value=[[10, -105, -2], [-26, 50, 18], [16, 55, -16]],
    )
    def test_nominal_r20(self, read_spirob):
        self.ui.load.side_effect = lambda *_: rig.profile()
        self.ui.snapshot.return_value = dict(
            updating=["arm_base", "arm_cyl_r20"],
            bodies=dict(
                arm_base=[
                    -0.05896,
                    -0.11581,
                    1.29126,
                    0.01342,
                    0.00129,
                    0.01121,
                    0.999846,
                ],
                arm_cyl_r20=[
                    -0.04115,
                    -0.04157,
                    1.1082,
                    0.108315,
                    -0.32765,
                    0.26691,
                    0.899818,
                ],
            ),
        )
        snapshot = self.planner.refresh()
        self.assertTrue(snapshot["assumed"])
        self.assertIn("arm_tip", snapshot["missing"])
        data = dict(revision=snapshot["revision"], speed=1, rounds=1, goals=[])
        result = self.planner.dispatch("/plan", data)
        json.dumps(result, allow_nan=False)
        self.assertGreater(len(result["trials"]), 1)
        contacts = {
            (t["prediction"]["winding"], t["prediction"]["side"])
            for t in result["trials"]
        }
        self.assertTrue({(-1, "Far"), (1, "Near")} <= contacts)
        self.assertTrue(
            any(t["prediction"]["angle_deg"] > 90 for t in result["trials"])
        )
        for trial in result["trials"]:
            self.assertGreater(trial["prediction"]["turn"], 0)
            self.assertEqual(set(trial["prediction"]["friction_check"]), {"-1%", "+1%"})
            self.assertTrue(trial["prediction"]["rest"]["ready"])
            self.assertEqual(trial["stop"], trial["knots_60hz"][-1])
            self.assertEqual(np.shape(trial["frames"])[1:], (20, 3))
        self.assertIsNone(self.planner.job)
        with patch("preview.discover", return_value=[]) as discover:
            self.planner.dispatch("/plan", dict(data, goals=[[-1, 0, 180]]))
            self.assertEqual(discover.call_args.args[2], [-1, 0, 180])
            with self.assertRaisesRegex(ValueError, "180"):
                self.planner.dispatch("/plan", dict(data, goals=[[-1, 0, 181]]))
        with self.assertRaises(ValueError):
            self.planner.dispatch("/run", data)
        self.ui.collect.assert_not_called()
        self.planner.refresh()
        self.assertEqual(read_spirob.call_count, 2)
        with self.assertRaisesRegex(ValueError, "changed"):
            self.planner.dispatch("/plan", data)

    def test_vertical_r20_from_both_sides(self):
        values = dict(center=[37, -55, -137], yaw=-151.5, elevation=90,
                      roll=0, radius=20, length=180, pair=29.5, tip=8)
        scene = self.planner.dispatch("/custom", dict(values=values))
        result = self.planner.dispatch("/plan", dict(
            revision=scene["revision"], goals=[[-1, 0, 90]], speed=1, rounds=1))
        predictions = [t["prediction"] for t in result["trials"]]
        self.assertEqual(predictions[0]["winding"], -1)
        self.assertEqual({p["side"] for p in predictions}, {"Left", "Right"})
        self.assertEqual({p["winding"] for p in predictions}, {-1, 1})
        self.assertTrue(all(p["rest"]["ready"] and p["admissible"] for p in predictions))
        self.assertIsNone(self.planner.job)

    def test_custom_is_offline_and_cannot_authorize_motion(self):
        p = self.planner
        p.args.live = True
        p.job = dict(session="old", geometry={})
        p.checked = True
        values = dict(
            center=[37, -55, -137],
            yaw=-151.5,
            elevation=31.3,
            roll=0,
            radius=20,
            length=180,
            pair=29.5,
            tip=8,
        )
        scene = p.dispatch("/custom", dict(values=values))
        self.assertFalse(scene["live"])
        self.assertIsNone(p.job)
        self.assertFalse(p.checked)
        args = dict(revision=scene["revision"], goals=[], speed=1, rounds=1)
        result = p.dispatch("/plan", args)
        json.dumps([scene, result], allow_nan=False)
        self.assertTrue(result["trials"])
        self.assertNotIn("session", result)
        for path in ("/run", "/check", "/clips"):
            with self.assertRaisesRegex(ValueError, "simulation only"):
                p.dispatch(path, dict(args, session="old", confirm=True))
        self.assertEqual(self.ui.mock_calls, [])
        changed = p.dispatch(
            "/custom",
            dict(
                values=dict(
                    values,
                    center=[0, 0, -150],
                    radius=30,
                    length=200,
                    yaw=0,
                    elevation=90,
                    pair=20,
                )
            ),
        )
        np.testing.assert_allclose(changed["geom"]["axis"], [0, 0, 1], atol=1e-12)
        np.testing.assert_allclose(
            changed["markers"], [[0, 0, -42], [0, 37, -230], [0, -37, -230]], atol=1e-10
        )
        self.assertEqual(rig.radius(p.cfg["cylinder"]), 30)
        self.assertEqual(
            planner_web.r20.exclusions(p.cfg), ((55, -np.inf, -60), (30, 90, 118))
        )
        rig.check_goal(p.cfg, [1, 89, 90])
        with self.assertRaisesRegex(ValueError, "exclusion"):
            rig.check_goal(p.cfg, [1, -60, 90])
        with self.assertRaisesRegex(ValueError, "changed"):
            p.dispatch("/plan", args)
        for field, bad in (
            ("radius", -5),
            ("length", 40),
            ("pair", 160),
            ("elevation", -90),
            ("roll", float("nan")),
        ):
            with self.assertRaises(ValueError):
                p.dispatch("/custom", dict(values=dict(values, **{field: bad})))
        live = p.dispatch("/refresh", {})
        self.assertTrue(live["live"])
        self.assertFalse(p.custom)
        self.ui.snapshot.assert_called_once()
        self.ui.collect.assert_not_called()

    def test_check_required_and_single_use(self):
        p = self.planner
        p.args.live = True
        p.refresh()
        p.job = dict(session="example", geometry={})
        data = dict(revision=p.revision, session="example", confirm=True)
        with self.assertRaisesRegex(ValueError, "Check the equipment"):
            p.dispatch("/run", data)
        self.ui.collect.return_value = dict(status="checked")
        p.dispatch("/check", data)
        self.assertNotEqual(self.ui.collect.call_args.args[1]["session"], "example")
        self.ui.collect.return_value = dict(status="complete")
        p.dispatch("/run", data)
        with self.assertRaises(ValueError):
            p.dispatch("/run", data)
        self.assertEqual(self.ui.collect.call_count, 2)

    @patch("twin_compute.remote")
    def test_remote_simulation_and_local_replay(self, remote):
        p = self.planner
        scene = p.refresh()
        data = dict(revision=scene["revision"], speed=1, rounds=1, goals=[])
        remote.return_value = {"fits": scene["fits"]}
        self.assertEqual(p.dispatch("/twin", {"server": "kole"}), remote.return_value)
        remote.assert_called_once_with("kole")
        for optimize in (False, True):
            remote.return_value = {"trials": [{"fit": "vfp"}], "speed": 1}
            result = p.dispatch("/plan", dict(data, server="kole", optimize=optimize))
            self.assertEqual(result["compute"], "kole")
            host, request, _ = remote.call_args.args
            self.assertEqual(host, "kole")
            self.assertEqual(
                request["operation"], "optimize" if optimize else "discover"
            )
            self.assertNotIn("cameras", request["cfg"])
            self.assertEqual(set(request["geom"]), {"center_mm", "axis"})
            self.assertIsNone(p.job)
        replay = dict(data, plan_id=result["plan_id"], index=0, markers="tip")
        remote.return_value = {"seed": 19}
        p.dispatch("/mpc", dict(replay, server="192.0.2.1"))
        self.assertEqual(remote.call_args.args[1]["operation"], "mpc")
        with patch("mpc.compare", return_value={"seed": 19}) as compare:
            self.assertEqual(p.dispatch("/mpc", replay)["compute"], "Local")
            compare.assert_called_once()
        self.ui.collect.assert_not_called()

    def test_progress_counts_rejected_routes_and_clears_on_failure(self):
        p = self.planner
        scene = p.refresh()
        data = dict(revision=scene["revision"], speed=1, rounds=1, goals=[])
        seen = []

        def results(*args):
            for _ in range(2):
                seen.append(p.dispatch("/progress", {})["message"])
                yield "missed"

        with patch("preview.preload"), patch("preview.routes", return_value=[1, 2]), \
                patch("preview.predict_map", results):
            with self.assertRaisesRegex(ValueError, "No plan retained"):
                p.dispatch("/plan", data)
        self.assertEqual(seen, ["Simulating routes · 0 of 2", "Simulating routes · 1 of 2"])
        self.assertEqual(p.dispatch("/progress", {})["message"], "")

    def test_distinct_holds_have_no_fixed_row_count(self):
        def row(x, via=False):
            return (100, np.full((20, 3), x), dict(
                prediction=dict(winding=1, side="Near", via_tip=via)
            ))

        rows = [row(i / 100) for i in range(12)]
        rows.extend([row(0.001), row(0, True)])
        self.assertEqual(len(planner_web.preview.select(rows, [1, 0, 90])), 13)
        self.assertEqual(len(planner_web.preview.select([row(0), row(0.001)], None)), 1)

    @patch("twin_compute.compute")
    def test_refine_only_selected_row_and_invalidate_old_selection(self, compute):
        p = self.planner
        s = p.refresh()
        first, second = dict(fit="vfp"), dict(fit="vfp", goal=[1, 5, 89])
        p.simulation = dict(plan_id="old", trials=[first, second], speed=0.75)
        request = dict(revision=s["revision"], plan_id="old", index=1)
        compute.side_effect = ValueError("Search failed")
        with self.assertRaisesRegex(ValueError, "Search failed"):
            p.dispatch("/refine", request)
        self.assertIs(p.simulation["trials"][1], second)
        compute.side_effect = None
        refined = dict(fit="vfp", tendon_knots_n=[])
        compute.return_value = dict(trial=refined)
        result = p.dispatch("/refine", request)
        self.assertNotIn("comparison", result)
        self.assertNotIn("markers", compute.call_args.kwargs)
        self.assertIs(compute.call_args.kwargs["trial"], second)
        self.assertEqual(compute.call_args.args[1], "refine")
        self.assertEqual(compute.call_args.args[2]["speed"], 0.75)
        self.assertEqual(p.simulation["trials"], [first, refined])
        self.assertNotEqual(result["plan_id"], "old")
        legacy = dict(request, plan_id=result["plan_id"], refine=True, markers="tip", seed=19)
        compute.return_value = dict(trial=refined)
        response = p.dispatch("/mpc", legacy)
        self.assertEqual(compute.call_args.args[1], "refine")
        self.assertNotIn("markers", compute.call_args.kwargs)
        self.assertNotIn("comparison", response)
        with self.assertRaisesRegex(ValueError, "changed"):
            p.dispatch("/refine", request)
        self.ui.collect.assert_not_called()

    @patch("twin_compute.subprocess.Popen")
    def test_invalid_ssh_destination(self, popen):
        for server in ["-oProxyCommand=foo", "kole; echo", "", None, "alias\n"]:
            with self.assertRaisesRegex(ValueError, "SSH alias"):
                self.planner.dispatch("/twin", dict(server=server))
        popen.assert_not_called()

    @patch("twin_compute.remote")
    def test_parallel_search_and_retry(self, remote):
        p = self.planner
        snap = p.refresh()
        barrier = threading.Barrier(2, timeout=5)
        data = dict(
            revision=snap["revision"],
            goals=[],
            speed=1,
            rounds=1,
            server=["alpha", "beta"],
        )

        def simulate(host, request, progress):
            i, count = request["shard"]
            self.assertEqual(count, 2)
            if host == "beta":
                barrier.wait()
                raise RuntimeError("Lost connection")
            if i == 0:
                barrier.wait()
            return dict(
                trials=[
                    dict(
                        prediction=dict(winding=1 if i else -1, side="Far"),
                        _rank=[100 + i, np.full((20, 3), i * 0.01).tolist()],
                    )
                ]
            )

        remote.side_effect = simulate
        result = p.dispatch("/plan", data)
        self.assertEqual(remote.call_count, 3)
        self.assertEqual(result["compute"], "alpha")
        self.assertEqual(result["shards"][1]["error"], "Lost connection")
        self.assertEqual(
            [t["prediction"]["winding"] for t in result["trials"]], [1, -1]
        )
        self.assertTrue(all("_rank" not in t for t in result["trials"]))
        self.assertIsNone(p.job)
        json.dumps(result, allow_nan=False)

    @patch("twin_compute.remote")
    def test_check_entire_pool_before_dispatch(self, remote):
        p = self.planner
        snap = p.refresh()
        for hosts in ([], ["kole", "Kole"], [None, None], ["kole", "-bad"]):
            with self.assertRaises(ValueError):
                p.dispatch(
                    "/plan",
                    dict(
                        revision=snap["revision"],
                        goals=[],
                        speed=1,
                        rounds=1,
                        server=hosts,
                    ),
                )
        remote.assert_not_called()

    def test_loss_of_browser_and_stop_latch(self):
        p = self.planner
        p.phase = "hold"
        p.running = "trial"
        p.last = time.monotonic()
        data = dict(session=p.running)
        p.dispatch("/release", data)
        self.assertEqual(p.heartbeat("hold", 0.3), b"r")
        p.dispatch("/stop", data)
        p.dispatch("/release", data)
        self.assertEqual(p.heartbeat("hold", 0.3), b"x")
        p.command = b"."
        p.last -= 3
        self.assertEqual(p.heartbeat("hold", 0.3), b"x")
