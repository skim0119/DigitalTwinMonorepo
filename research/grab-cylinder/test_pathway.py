"""Offline tests for command construction and forward reachability."""

import unittest
from unittest.mock import patch

import numpy as np

from path_rollout import HZ, REST, STEP, SUB, controls, run, unpack
from pathway import cylinder_cost, closings, measure, primitives, relief, route_cost
from plant import COEFFICIENTS
from posture import held
from rig import POINT_SLEW, POINT_TARGET, RATE


class PathTest(unittest.TestCase):
    @unittest.skipUnless(COEFFICIENTS.exists(), "Requires VFP")
    def test_resume_different_length_knots_with_motor_delay(self):
        from path_rollout import command_table
        cfg = dict(cylinder="arm_cyl_16mm", length_mm=180)
        geom = dict(center_mm=[10, 66, -105], axis=[1, 0, 0])
        origin = run(cfg, geom, [])
        a = [.2, .1, .3, .2, .1, .1, .27]
        b = [.1, .3, .1, .2, .2, .1, .41]
        run(cfg, geom, [[a, b]], checkpoints="knots", origin=origin)
        paths = [[a, a], [a, b, b], [a], [b, a]]
        reused = run(cfg, geom, paths, checkpoints="knots", full=True, origin=origin)
        cold = run(cfg, geom, paths, checkpoints=False, full=True, origin=origin)
        one, two = command_table([a, b])[1]
        self.assertEqual(reused["saved_ticks"], 2*one+two)
        for x, y in zip(reused["traces"], cold["traces"], strict=True):
            actual, expected = unpack(x), unpack(y)
            for field in expected:
                np.testing.assert_array_equal(actual[field], expected[field])

    def test_cem_release_preserves_hold_and_editor_timing(self):
        from pathway_web import Search, command_table, profile, edited_path
        from release_cem import suffix
        from rig_plan import motor_forces

        prefix = np.array([[1., .2, .1, 0., .5, .2, t] for t in (1, 8)])
        for speed in (1., .75):
            cfg = dict(length_mm=180, speed=speed)
            geom = dict(center_mm=[10, 66, -105], axis=[1., 0., 0.])
            study = Search(cfg, geom, None, -1, None, lambda _: None)
            frozen = study.timed(prefix)
            before, _ = command_table(frozen)
            tail = suffix(np.eye(4, 6), frozen[-1, :6], speed)
            path = np.vstack((frozen, tail))
            table, ends = command_table(path)
            np.testing.assert_array_equal(table[:len(before)], before)
            # The worker advances the delayed motor model up to this seam once.
            np.testing.assert_array_equal(motor_forces(table)[:len(before)*SUB],
                                          motor_forces(before))
            np.testing.assert_allclose(table[-RATE:], np.tile(REST, (RATE, 1)))
            trial = dict(path_kgf=path.tolist(), speed=speed, release=len(before)-1)
            p = profile(trial)
            self.assertEqual(p["release"], len(frozen))
            edited = edited_path(trial, p["values"])
            actual, ticks = command_table(edited, fixed_timing=True)
            np.testing.assert_array_equal(ticks, ends)
            np.testing.assert_array_equal(actual, table)

    def test_cem_rechecks_finalists_and_keeps_better_baseline(self):
        from pathway_web import Search

        study = Search(dict(length_mm=180), dict(center_mm=[10, 66, -105], axis=[1., 0., 0.]),
                       None, -1, None, lambda _: None)
        prefix = [[.1]*6+[1.]]
        baseline = dict(profile=dict(release=1), path_kgf=prefix+[[.1]*7]*4, stop=600,
                        path_ok=False, route_clear=True, prediction=dict(admissible=True,
                        rest=dict(ready=False, return_rms_mm=60, return_tip_mm=80)))
        candidate = dict(baseline, route_clear=False, prediction=dict(admissible=True,
                         rest=dict(ready=True, return_rms_mm=10, return_tip_mm=20)))
        result = dict(paths=[prefix+[[.1]*7]*6], seconds=1., candidates=32)
        with patch("twin_compute.compute", return_value=result), \
                patch.object(study, "evaluate", return_value=candidate) as verify:
            self.assertIs(study.optimize_release(baseline), baseline)
            self.assertEqual(verify.call_args.kwargs["release_knot"], 1)
            candidate["route_clear"] = True
            self.assertIs(study.optimize_release(baseline), candidate)
            result["paths"][0][0] = [.4]*7
            with self.assertRaisesRegex(ValueError, "changed the selected grasp"):
                study.optimize_release(baseline)

    def test_return_prefers_clear_then_close_then_fast(self):
        from pathway_web import return_rank

        def grade(ready, shape, tip, duration, clear=True):
            rest = dict(ready=ready, return_rms_mm=shape, return_tip_mm=tip)
            return return_rank(dict(path_ok=clear and ready, route_clear=clear, stop=duration,
                                    prediction=dict(rest=rest, admissible=True)))

        self.assertLess(grade(False, 60, 90, 900), grade(True, 5, 10, 700, clear=False))
        self.assertLess(grade(True, 15, 30, 900), grade(False, 5, 10, 700))
        self.assertLess(grade(True, 10, 25, 900), grade(True, 30, 55, 700))
        self.assertLess(grade(True, 10, 25, 700), grade(True, 10, 25, 900))

    def test_return_variants_preserve_all_commands_through_hold(self):
        from pathway_web import Search, command_table

        cfg = dict(length_mm=180, speed=.75)
        geom = dict(center_mm=[10, 66, -105], axis=[1., 0., 0.])
        study = Search(cfg, geom, None, -1, None, lambda _: None)
        path = np.array([[1., .2, .1, 0., .5, .2, t] for t in (1, 8)])
        expected, _ = command_table(study.timed(path))
        with patch.object(study, "evaluate", side_effect=lambda paths: paths):
            paths = study.release(path)
        self.assertEqual(len(paths), 5)
        for p in paths:
            table, ends = command_table(p)
            self.assertEqual(ends[-5], len(expected)*SUB)
            np.testing.assert_array_equal(table[:len(expected)], expected)
            np.testing.assert_allclose(table[-RATE:], np.tile(REST, (RATE, 1)))

    @unittest.skipUnless(COEFFICIENTS.exists(), "Requires VFP")
    def test_shared_origin_preserves_material_state_and_pose(self):
        cfg = dict(cylinder="arm_cyl_16mm", length_mm=180,
                   rest_bends=np.full((19,3),.001).tolist())
        geom = dict(center_mm=[10,66,-105], axis=[1,0,0])
        paths = [[[.2,.1,.3,.2,.1,.1,.27]]]
        origin = run(cfg, geom, [])
        direct = run(cfg, geom, paths, full=True, checkpoints=False)
        with patch("path_rollout.warm_start",side_effect=AssertionError):
            shared = run(cfg, geom, paths, origin=origin, full=True)
        self.assertEqual(shared["state"],direct["state"])
        self.assertEqual(shared["start_pose"],direct["start_pose"])
        self.assertEqual(shared["traces"],direct["traces"])

    def test_cylinder_stages_follow_axis_and_winding(self):
        axis = np.array([.6, 0, .8])
        center = np.array([10., -22., -120.])
        geom = dict(axis=axis, center_mm=center)
        target = center + np.outer(np.arange(20), axis) + [0., 25., 0.]
        xyz = np.tile(target, (4,1,1))
        t = dict(ticks=np.arange(1,5), xyz=xyz, turn=np.array([0.,0.,91.,183.]),
                 links=np.array([0,1,3,5]))
        self.assertAlmostEqual(cylinder_cost(t,target,geom,1),0.)
        self.assertGreater(cylinder_cost(t,target,geom,-1),0.)
        xyz[0] += 50*axis  # unladen approach is free
        self.assertAlmostEqual(cylinder_cost(t,target,geom,1),0.)
        xyz[2] += 20*axis  # same final pose but slipping along a tilted cylinder
        self.assertAlmostEqual(cylinder_cost(t,target,geom,1),7.)
        xyz[2] = target + [0,10,0]
        self.assertAlmostEqual(cylinder_cost(t,target,geom,1),1.225)
        xyz[2] = target - [0,50,0]
        self.assertGreater(cylinder_cost(t,target,geom,1),5.)

    @unittest.skipUnless(COEFFICIENTS.exists(), "Requires VFP")
    @patch("path_rollout.BLOCK", 64)
    def test_branch_state_reuse_and_invalidation(self):
        cfg = dict(cylinder="arm_cyl_16mm",length_mm=180)
        geom = dict(center_mm=[10,66,-105],axis=[1.,0.,0.])
        paths = [[[.2,.1,.3,.2,.1,.1,.27], [v,.3,.1,.2,.2,.1,duration]]
                 for v,duration in ((.05,.3),(.55,.6),(.25,.4))]

        def compare():
            direct = run(cfg,geom,paths,full=True,checkpoints=False)
            cached = run(cfg,geom,paths,full=True)
            for x, y in zip(direct["traces"],cached["traces"],strict=True):
                a,b = unpack(x),unpack(y)
                for field in a:
                    np.testing.assert_array_equal(a[field],b[field])
            return cached["saved_ticks"]

        first = compare()
        self.assertGreaterEqual(first,128)
        self.assertGreater(compare(),first)
        cfg["rest_bends"] = np.full((19,3),.001).tolist()
        self.assertEqual(compare(),first)
        geom["center_mm"][1] += 1
        self.assertEqual(compare(),first)

    def test_all_primitives_within_limits(self):
        for sign in (-1, 1):
            for prefix in primitives(sign):
                for suffix in closings(sign):
                    path = np.vstack([prefix, suffix, [*suffix[-1,:6], 2]])
                    kgf, ends = controls(path)
                    self.assertEqual(ends[-1], len(kgf))
                    self.assertEqual(ends[-1]-ends[-2], 2*HZ)
                    self.assertLessEqual(kgf.max(), POINT_TARGET)
                    self.assertGreaterEqual(kgf.min(), 0)
                    self.assertLessEqual(np.abs(np.diff(np.vstack([REST, kgf]), axis=0)).max()*HZ,
                                         POINT_SLEW+1e-10)
                    steps = kgf[SUB-1::SUB]/STEP
                    np.testing.assert_allclose(steps, np.rint(steps), atol=1e-10)
                    self.assertEqual(len(steps)*HZ, len(kgf)*RATE)

    def test_invalid_command(self):
        for x in (3.0, 3.5):
            kgf, _ = controls([[x]*6+[.5]])
            np.testing.assert_allclose(kgf[-1], x)
            self.assertLessEqual(abs(np.diff(kgf, axis=0)).max()*HZ, 1.0+1e-10)
        for x in (-.01, 3.51, np.nan, np.inf):
            with self.assertRaises(ValueError):
                controls([[x]*6+[.5]])

    def test_refinement_retains_eight_second_hold(self):
        for sign in (-1, 1):
            close = next(closings(sign))
            path = np.vstack([next(primitives(sign)), close, [*close[-1,:6], 8]])
            for p in relief(path, 5, sign):
                kgf, ends = controls(p)
                self.assertEqual(ends[-1]-ends[-2], 8*HZ)
                self.assertEqual(np.ptp(kgf[-8*HZ:], axis=0).max(), 0)

    def test_late_contact_refines_load_without_changing_entry(self):
        close = next(closings(-1))
        path = np.vstack([next(primitives(-1)), close, [*close[-1,:6], 8]])
        trials = relief(path, len(path)-1, -1, first_loaded=4)
        self.assertEqual(len(trials), 32)
        np.testing.assert_array_equal(trials[-1], path)
        for trial in trials:
            np.testing.assert_array_equal(trial[:4], path[:4])
            np.testing.assert_array_equal(trial[-2,:6], trial[-1,:6])
            self.assertEqual(trial[-1,6], 8)

    def test_whole_path_and_final_window(self):
        t = dict(xyz=np.zeros((HZ*2, 20, 3)), ticks=np.arange(1,HZ*2+1),
                 turn=np.full(HZ*2, -190.), links=np.full(HZ*2, 4),
                 gap=np.full(HZ*2,-.2), sep=np.full(HZ*2,1.))
        goal = t["xyz"][-1]
        self.assertTrue(held(measure(t, -1, goal)))
        self.assertFalse(held(measure(t, 1, goal)))
        guide = np.tile(goal, (4,1,1))
        before = route_cost(t, guide, goal, -1)
        t["gap"][0] = -.7
        self.assertFalse(held(measure(t, -1, goal)))
        self.assertGreater(route_cost(t, guide, goal, -1), before)
        t["gap"][0] = 0
        t["turn"][-HZ] = -179
        self.assertFalse(held(measure(t, -1, goal)))

    @unittest.skipUnless(COEFFICIENTS.exists(), "Requires VFP")
    def test_motor_table_replay_from_curved_rest(self):
        from pathway_web import motor_table
        from rig_plan import scene, warm_start
        from plant import Arm
        from goals import WARM, forces

        bends = np.zeros((19,3))
        bends[:,0] = .004
        cfg = dict(cylinder="arm_cyl_16mm", length_mm=180, rest_bends=bends.tolist(),
                   speed=1, target_limit_kgf=POINT_TARGET, slew_kgf_s=POINT_SLEW)
        geom = dict(center_mm=[10,66,-105],axis=[1.,0.,0.])
        path = [[.2,.13,0,.33,.28,.1,.35],[*REST,.4]]
        table, tr = motor_table(cfg,dict(speed=1,path_kgf=path,hold=0,release=21))
        predicted = unpack(run(cfg,geom,[path],full=True)["traces"][0])
        arm = Arm(scene(cfg,geom))
        warm_start(arm,bends)
        actual, normal = arm.advance(forces(table/STEP, WARM))
        self.assertEqual(tr["stop"]*SUB, len(actual))
        np.testing.assert_array_equal(predicted["poses"],actual)
        np.testing.assert_array_equal(predicted["normal"],normal)

    @unittest.skipUnless(COEFFICIENTS.exists(), "Requires VFP")
    def test_web_ghost_and_frames_share_motor_timeline(self):
        import preview
        from pathway_web import Search, motor_table
        from rig_plan import scene, warm_start, motor_forces
        from plant import Arm

        cfg = dict(cylinder="arm_cyl_16mm",length_mm=180,simulation_fit="vfp",
                   target_limit_kgf=POINT_TARGET,slew_kgf_s=POINT_SLEW,speed=1)
        geom = dict(center_mm=[10,66,-105],axis=[1.,0.,0.])
        search = Search(cfg,geom,None,-1,[-1,0,90],lambda _: None)
        arm = Arm(scene(cfg,geom))
        ghost = warm_start(arm)["poses"][-1,:,:3]*1000
        search.targets = [ghost]
        path = np.array([[v]*6+[duration] for v,duration in
                         [(.3,.4),(.3,1.1),(.2,.3),(.15,.2),(.1,.1),(.1,1.2)]])
        row = search.evaluate([path])
        table, tr = motor_table(cfg,row)
        poses, _ = arm.advance(motor_forces(table))
        np.testing.assert_array_equal(row["terminal_mm"],ghost)
        np.testing.assert_array_equal(row["frames"],preview.frames(poses,tr))
        delta = poses[-1,:,:3]*1000-ghost
        rest = row["prediction"]["rest"]
        self.assertAlmostEqual(rest["return_rms_mm"], np.sqrt(np.mean(np.sum(delta**2, axis=1))))
        self.assertAlmostEqual(rest["return_tip_mm"], np.linalg.norm(delta[-1]))
        self.assertEqual(tr["stop"],len(table))

    @unittest.skipUnless(COEFFICIENTS.exists(), "Requires VFP")
    def test_same_preloaded_state_and_replay(self):
        cfg = dict(cylinder="arm_cyl_16mm",length_mm=180)
        geom = dict(center_mm=[10,66,-105],axis=[1.,0.,0.])
        paths = [[[.25,.1,.1,.1,.1,.1,.2]], [[.1,.1,.24,.1,.1,.1,.25]]]
        joint = run(cfg, geom, paths)
        for path, blob in zip(paths, joint["traces"], strict=True):
            one = run(cfg, geom, [path], full=True)
            a, b = unpack(blob), unpack(one["traces"][0])
            for k,v in unpack(one["state"]).items():
                np.testing.assert_array_equal(v, unpack(joint["state"])[k])
            np.testing.assert_array_equal(a["xyz"], b["xyz"][a["ticks"]-1])
            np.testing.assert_array_equal(a["gap"], b["gap"])


if __name__ == "__main__":
    unittest.main()
