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
import twin_compute
from rig_plan import fixture


class PlannerTest(unittest.TestCase):
    def test_recent_pathways(self):
        p = self.planner
        values = dict(center=[10,66,-105], yaw=0, elevation=0, roll=0,
                      radius=16, length=180, pair=30, tip=8)
        scene = p.dispatch("/custom", dict(values=values))
        request = dict(revision=scene["revision"], planner="pathway", rounds=1, speed=1)
        with patch("pathway_web.plan") as search:
            for i in range(11):
                search.return_value = dict(trials=[dict(index=i)], speed=1)
                result = p.dispatch("/plan", dict(request, goals=[[-1,i,90]]))
                if not i:
                    first = result["plan_id"]
            self.assertEqual(len(result["recent"]), 10)
            with self.assertRaises(ValueError):
                p.dispatch("/plan", dict(request, recall=first))
            key = result["recent"][-1]["id"]
            restored = p.dispatch("/plan", dict(request, recall=key))
            self.assertEqual(restored["trials"][0]["index"], 1)
            restored["trials"][0]["index"] = 42
            again = p.dispatch("/plan", dict(request, recall=key))
            self.assertNotEqual(again["plan_id"], restored["plan_id"])
            self.assertEqual(again["trials"][0]["index"], 1)
            self.assertEqual(search.call_count, 11)
        changed = p.dispatch("/custom", dict(values=dict(values, yaw=1)))
        self.assertEqual(changed["recent"], [])
        with self.assertRaises(ValueError):
            p.dispatch("/plan", dict(revision=changed["revision"], recall=key))
        self.assertEqual(len(p.dispatch("/custom", dict(values=values))["recent"]), 10)

    def test_single_winding_receives_every_selected_machine(self):
        import pathway_web as web
        cfg = dict(goals=[[-1,0,90]], speed=1)
        with patch.object(web,"Search") as search:
            search.return_value.search.return_value = dict(speed=1)
            web.plan(cfg, {}, ["kole","other",None], Mock())
        search.assert_called_once()
        self.assertEqual(search.call_args.args[2], ["kole","other",None])
        self.assertEqual(search.call_args.args[3], -1)

    def test_planner_selection_and_recall(self):
        p = self.planner
        algorithms = p.dispatch("/info", {})["algorithms"]
        self.assertEqual(algorithms, {
            "pathway": "Best-first + CEM",
            "rrt_regularized": "Kinodynamic RRT + action cost",
            "rrt_cem": "Kinodynamic RRT + CEM",
            "guided_cem": "Guided trajectory CEM",
        })
        scene = p.dispatch("/custom", dict(values=dict(center=[10,66,-105],
            yaw=0,elevation=0,roll=0,radius=16,length=180,pair=30,tip=8)))
        request = dict(revision=scene["revision"], planner="pathway", rounds=1,
                       speed=1, goals=[[1,0,90]])
        with patch("pathway_web.Search.search", return_value=dict(speed=1)) as search:
            default = p.dispatch("/plan", request)
            search.assert_called_once_with("pathway")
            result = p.dispatch("/plan", dict(request, algorithm="rrt_regularized"))
            search.assert_called_with("rrt_regularized")
            self.assertEqual([r["algorithm"] for r in result["recent"]], ["rrt_regularized", "pathway"])
            for saved in (default, result):
                recalled = p.dispatch("/plan", dict(request, recall=saved["plan_id"]))
                self.assertEqual(recalled["algorithm"], saved["algorithm"])
            self.assertEqual(search.call_count, 2)
        with patch("twin_compute.compute", side_effect=AssertionError):
            for algorithm in ("unknown", "rrt", "rrt_coverage", "rrt_free"):
                with self.assertRaisesRegex(ValueError, "planning algorithm"):
                    p.dispatch("/plan", dict(request, algorithm=algorithm))

    def test_pathway_pipeline(self):
        from pathway_web import Search
        from path_rollout import controls

        def rollout(label, paths, backward=False, full=False):
            runs = []
            for path in paths:
                kgf, ends = controls(path)
                ticks = np.arange(1, len(kgf)+1)
                runs.append(dict(ticks=ticks, ends=np.array(ends),
                                 turn=np.full(len(ticks), -200.), links=np.full(len(ticks), 4),
                                 gap=np.full(len(ticks), 2.), sep=np.ones(len(ticks)),
                                 xyz=np.zeros((len(ticks),20,3)), grasp=np.array([0,90])))
            return runs

        geom = dict(center_mm=[10,66,-105], axis=[1.,0.,0.])
        search = Search(dict(speed=1, length_mm=180),geom,None,-1,[-1,0,90],Mock())
        ref = dict(pose=np.zeros((20,7)), q=[], force_n=[0]*6, report=dict(turn=200))
        reply = dict(choices=[[ref, dict(ref, pose=np.ones((20,7)))]])
        with patch("twin_compute.compute",return_value=reply) as compute, patch.object(
            search,"run",side_effect=rollout
        ), patch.object(search, "release", return_value=dict(
                path_ok=True, prediction=dict(success=True))) as release:
            search.search()
            result = release.call_args.args[0]
        self.assertEqual(compute.call_args.kwargs["requests"], [[-1,0,90]])
        self.assertEqual(len(search.targets), 2)
        self.assertEqual(result[-1,6], 8)
        np.testing.assert_array_equal(result[-1,:6],result[-2,:6])

    def test_pathway_compare_and_absolute_tensions(self):
        from pathway_web import motor_table
        from policy import MAPPING
        p = self.planner
        scene = p.dispatch("/custom", dict(values=dict(center=[10,66,-105],
            yaw=0,elevation=0,roll=0,radius=16,length=180,pair=30,tip=8)))
        request = dict(planner="pathway",revision=scene["revision"],goals=[],speed=1,rounds=1)
        row = dict(speed=1,hold=60,release=120,path_kgf=[
            [0,.2,.3,.4,.5,.6,1], [0,.2,.3,.4,.5,.6,1], [.1]*6+[2]])
        with patch("pathway_web.Search.search",return_value=row) as solve:
            result = p.dispatch("/plan", request)
            self.assertEqual(solve.call_count, 2)
            self.assertIsNone(p.job)
            with self.assertRaisesRegex(ValueError,"Pathway"):
                p.compare(dict(plan_id=result["plan_id"],index=0),refine=True)
            p.dispatch("/plan",dict(request,goals=[[-1,0,90]]))
            self.assertEqual(solve.call_count, 3)
        cfg = dict(speed=1,target_limit_kgf=2.99,slew_kgf_s=1)
        table, tr = motor_table(cfg,row)
        np.testing.assert_allclose(table[60,MAPPING], row["path_kgf"][0][:6])
        self.assertEqual(tr["stop"], len(table))
        with self.assertRaises(ValueError):
            motor_table(dict(cfg,speed=.5),row)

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
            if request["operation"] == "friction":
                self.assertEqual(host, "alpha")
                key = f"{request['percent']:+}%"
                return dict(reports=[{key: []} for t in request["trials"]])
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
                        _route=i,
                        _rank=[100 + i, np.full((20, 3), i * 0.01).tolist()],
                    )
                ]
            )

        remote.side_effect = simulate
        with patch("preview.route_batch", return_value=range(64)):
            result = p.dispatch("/plan", data)
        self.assertEqual(remote.call_count, 5)
        self.assertEqual(result["compute"], "alpha")
        self.assertEqual(result["shards"][1]["error"], "Lost connection")
        self.assertEqual(
            [t["prediction"]["winding"] for t in result["trials"]], [1, -1]
        )
        self.assertTrue(all("_rank" not in t for t in result["trials"]))
        for trial in result["trials"]:
            self.assertEqual(trial["prediction"]["friction_check"], {"-1%": [], "+1%": []})
        self.assertIsNone(p.job)
        json.dumps(result, allow_nan=False)

    @patch("twin_compute.remote")
    def test_idle_machine_claims_next_routes_and_global_order_breaks_ties(self, remote):
        # Hold the first job until the other host has taken all spare work.
        release = threading.Event()
        jobs = []

        def run(host, request, progress):
            if request["operation"] == "friction":
                self.assertTrue(all("frames" not in t for t in request["trials"]))
                key = f"{request['percent']:+}%"
                return dict(reports=[{key: []} for _ in request["trials"]])
            i, count = request["shard"]
            self.assertEqual(count, 4)
            self.assertTrue(request["screen_only"])
            jobs.append((host, i))
            if i == 0:
                self.assertTrue(release.wait(4))
            if i == 3:
                release.set()
            # The best tied rows come from different shards in reverse order.
            index = [4, 1, 6, 7][i]
            row = dict(_route=index, _rank=[1, np.zeros((20, 3)).tolist()],
                       frames=[index], prediction=dict(winding=1, side="Far"))
            return dict(trials=[row], rejected={"missed": 31})

        remote.side_effect = run
        with patch("preview.route_batch", return_value=range(128)):
            result = twin_compute.compute(
                ["slow", "fast"], "discover", dict(speed=1), {}, 1, Mock(), goal=None
            )
        self.assertCountEqual(jobs, [("slow", 0), ("fast", 1), ("fast", 2), ("fast", 3)])
        self.assertEqual(result["rejected"], {"missed": 124})
        self.assertEqual([t["frames"] for t in result["trials"]], [[1]])
        self.assertNotIn("_route", result["trials"][0])

    @patch("twin_compute.remote")
    def test_refine_uses_every_host_and_preserves_requested_winding(self, remote):
        p = self.planner
        s = p.refresh()
        barrier = threading.Barrier(2, timeout=4)
        selected = dict(fit="vfp", goal=[-1, 5, 89], frames=[1], comparison={})
        p.simulation = dict(plan_id="old", trials=[{}, selected], speed=1)

        def run(host, request, progress):
            self.assertEqual(request["operation"], "refine")
            self.assertEqual(request["trial"], dict(fit="vfp", goal=[-1, 5, 89]))
            barrier.wait()
            seed = request["seed"]
            return dict(trial=dict(fit="vfp", seed=seed), search=dict(seed=seed),
                        rank=[seed == 19, True, True, 190, 200 if seed == 18 else 90])

        remote.side_effect = run
        result = p.dispatch("/refine", dict(revision=s["revision"], plan_id="old", index=1,
                                            server=["alpha", "beta"]))
        self.assertEqual(result["compute"], "beta")
        self.assertEqual([s["seed"] for s in result["shards"]], [18, 19])
        self.assertEqual(p.simulation["trials"], [{}, dict(fit="vfp", seed=19)])
        self.ui.collect.assert_not_called()

    @patch("trajectory.search")
    def test_seed_with_no_solution_does_not_hide_another_hosts_grasp(self, search):
        import trajectory

        def optimize(*args, seed, **kwargs):
            if seed == 19:
                raise trajectory.NoSolution("No hold")
            return dict(trials=[{"seed": seed}], search=dict(seed=seed), rank=(True, 190))

        def simulate(host, request, progress):
            return twin_compute.simulate(**request, progress=progress)

        search.side_effect = optimize
        with patch("twin_compute.remote", side_effect=simulate):
            result = twin_compute.compute(["alpha", "beta"], "refine", {}, {}, 1,
                                          Mock(), trial={"goal": None})
            self.assertEqual(result["trial"], {"seed": 18})
            self.assertEqual(result["shards"][1]["reason"], "No hold")
            self.assertEqual(search.call_count, 2)
            search.side_effect = trajectory.NoSolution("No hold")
            with self.assertRaisesRegex(trajectory.NoSolution, "No hold"):
                twin_compute.compute(["alpha", "beta"], "refine", {}, {}, 1,
                                     Mock(), trial={"goal": None})

    def test_failed_pool_reports_error_without_unselected_fallback(self):
        with patch("twin_compute.remote", side_effect=OSError("disconnected")), \
             patch("twin_compute.simulate") as local:
            with self.assertRaisesRegex(RuntimeError, "disconnected"):
                twin_compute.compute(["alpha", "beta"], "refine", {}, {}, 1, Mock(), trial={})
            local.assert_not_called()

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
