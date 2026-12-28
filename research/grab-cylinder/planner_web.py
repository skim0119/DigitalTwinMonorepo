"""Loopback browser interface. Preview and physical jobs never share a plan."""

from copy import deepcopy
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
from collections import deque
from pathlib import Path
import threading
import time
from uuid import uuid4

import numpy as np

import planning_record
import cylinder_r20 as r20
import mpc
import preview
import rig
import twin_compute

HERE = Path(__file__).parent
PHYSICAL_OPTIMIZE = False
DIST = HERE / "frontend" / "dist"


class Planner:
    def __init__(self, args, ui):
        self.args, self.ui = args, ui
        self.lock = threading.Lock()
        # Remember early cancellation even if the solve request arrives later.
        self.cancelled_grasps = deque(maxlen=128)
        self.snap = self.job = self.cfg = None
        self.command = b"."
        self.phase = ""
        self.last = 0
        self.revision = None
        self.checked = False
        self.custom = False
        self.simulation = None
        self.verified = {}
        self.recent = deque(maxlen=10)
        self.progress = ""
        self.point = args.live and args.profile is None
        self.video_ids = []
        self.checked_record = None
        self.checked_tip = None
        self.elapsed = None
        self.demo_job = None
        # The experiment and simulator have separate revisions, plans and
        # playback state. A simulation request cannot arm an experiment.
        self.physical_preview = False
        if self.point:
            args_sim = deepcopy(args)
            args_sim.live = False
            args_sim.profile = ui.DEFAULT
            self.preview = Planner(args_sim, ui)
            self.preview.physical_preview = True

    def update_progress(self, message):
        self.progress = message

    def refresh(self, source="auto"):
        self.verified.clear()
        self.simulation = None
        self.custom = self.checked = False
        self.job = self.snap = self.revision = None
        if self.point:
            import point_trial

            cfg, snap = point_trial.snapshot(self.ui, source)
            self.geom = rig.geometry(snap["bodies"], cfg)
            self.cfg, self.snap, self.revision = cfg, snap, str(uuid4())
            scene = self.describe(cfg, snap, True)
            try:
                scene["rest"] = point_trial.Search(cfg, snap).rest
            except ValueError as exc:
                scene["fit_error"] = str(exc)
            return scene
        if (
            not self.args.live
            and self.args.profile == self.ui.DEFAULT
            and not self.args.profile.exists()
        ):
            cfg = rig.profile()
        else:
            cfg = self.ui.load(self.args.profile, self.args.live)
        estimated = False
        if not self.args.live and not cfg.get("cylinder"):
            cfg.update(r20.registration(r20.read_spirob(), 8))
            estimated = True
        snap = self.ui.snapshot(devices=False)
        missing = {"arm_base", cfg["cylinder"]} - set(snap["updating"])
        if missing:
            raise ValueError("Missing or frozen: " + ", ".join(sorted(missing)))
        self.geom = rig.geometry(snap["bodies"], dict(cfg, marker_links={}))
        self.cfg, self.snap, self.revision = cfg, snap, str(uuid4())
        scene = self.describe(cfg, snap, estimated)
        if "markers" in scene:
            self.geom["r20_balls_mm"] = scene["markers"]
        return scene

    def describe(self, cfg, snap, estimated):
        result = dict(
            revision=self.revision,
            live=self.args.live,
            point=self.point,
            fits=preview.fits(),
            geom=self.geom,
            cylinder=cfg["cylinder"],
            radius=rig.radius(cfg["cylinder"]),
            length=cfg["length_mm"],
            side=cfg.get("r20_side_z_mm"),
            assumed=estimated,
            tip=cfg.get("r20_tip_offset_mm"),
            goals=cfg["goals"],
            rounds=cfg["rounds"],
            speed=cfg["speed"],
            cameras=cfg["cameras"] if self.args.live else [],
            tracked=snap["updating"],
            tip_source=snap.get("tip_source"),
            clips=bool(cfg.get("marker_clip")),
            radii=(preview.RADII * 1000).tolist(),
            lengths=(preview.LENGTHS * 1000).tolist(),
            missing=sorted(rig.required(cfg) - set(snap["updating"])),
        )
        if "r20_markers_mm" in cfg:
            _, base = rig.pose(snap["bodies"]["arm_base"])
            _, obj = rig.pose(snap["bodies"][cfg["cylinder"]])
            yaw = np.radians(cfg["model_to_base_yaw_deg"])
            c, s = np.cos(yaw), np.sin(yaw)
            transform = obj.T @ base @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
            result["markers"] = (
                np.array(self.geom["center_mm"])
                + (np.array(cfg["r20_markers_mm"]) - cfg["center_in_body_mm"])
                @ transform
            ).tolist()
        return result

    def optimize_physical(self, data, index, selected):
        """Called under the preview lock. No executable session is armed here."""
        import point_trial

        self.verified.pop(index, None)
        speed = float(data.get("speed", self.simulation["speed"]))
        if not 0.25 <= speed <= 1:
            raise ValueError("Physical optimization requires 25–100% speed.")
        self.update_progress("Measuring the arm, cylinder and tip…")
        cfg, snap = point_trial.snapshot(self.ui)
        if cfg["cylinder"] != self.cfg["cylinder"] or cfg["length_mm"] != self.cfg["length_mm"]:
            raise ValueError("Cylinder changed. Refresh Compare plans.")
        search = point_trial.Search(dict(cfg, speed=speed), snap)
        rig.consistent(search.geom, self.geom)
        plan_id = self.simulation["plan_id"]
        job, poses = search.optimize(selected, plan_id, index, self.update_progress)
        trial = job["trials"][0]
        row = dict(trial, frames=preview.frames(poses, trial), verified=job["session"],
                   speed=speed, fit="vfp", nominal=selected["prediction"])
        self.verified[index] = (job, poses)
        return dict(plan_id=plan_id, trial=row)

    def direct_motion(self, selected, plan_id, index, speed):
        """Check one retimed route at measured rest without searching alternatives."""
        import point_trial
        from trajectory import Motion

        start = time.perf_counter()
        cfg = dict(self.cfg, speed=speed)
        search = point_trial.Search(cfg, self.snap)
        p = selected["prediction"]
        search.goal = selected.get("goal") or [p["winding"], p["axial_mm"], p["angle_deg"]]
        rig.check_goal(cfg, search.goal)
        if "path_kgf" in selected:
            from pathway_web import motor_table
            table, tr = motor_table(cfg, selected)
        else:
            table, tr = point_trial.retime(cfg, Motion.from_trial(selected))
        tr.update(prepare_ticks=0, source=dict(plan_id=plan_id, index=index, direct=True))
        self.update_progress("Checking selected motion and release at 240 Hz…")
        table, tr, poses = search.verify(table, tr, None, 1, 1)
        for friction in (0.99, 1.01):
            search.verify(table, tr, None, 1, friction, safety_only=True)
        for rate in (0.9, 1.1):
            search.check_rate(table, tr, rate)
        return search.pid_job(table, tr, poses, start)

    def deploy(self, data):
        import point_replay

        self.job = None
        self.checked = False
        workspace = self.preview
        if not workspace.lock.acquire(False):
            raise ValueError("Wait for the current simulation to finish.")
        try:
            result = workspace.simulation
            index = data.get("index")
            if (
                workspace.custom or not workspace.snap or not result
                or workspace.revision != data.get("preview_revision")
                or result["plan_id"] != data.get("plan_id")
                or type(index) is not int or not 0 <= index < len(result["trials"])
                or workspace.cfg["cylinder"] != self.cfg["cylinder"]
                or workspace.cfg["length_mm"] != self.cfg["length_mm"]
            ):
                raise ValueError("Select a current mocap plan in Compare plans.")
            rig.consistent(self.geom, workspace.geom)
            cached = workspace.verified.get(index)
            speed = float(data["speed"])
            if data.get("direct") is True:
                if cached or data.get("verified") is not None:
                    raise ValueError("Plan changed. Select the current plan again.")
                if not 0.25 <= speed <= 1 or result["speed"] < 0.25:
                    raise ValueError("Deploy requires a plan at 25–100% speed.")
                original, poses = self.direct_motion(
                    result["trials"][index], result["plan_id"], index, speed
                )
            elif cached and cached[0]["session"] == data.get("verified"):
                original, poses = cached
            else:
                raise ValueError("Verified plan expired. Optimize again.")
            if original["config"]["speed"] != speed:
                raise ValueError("Speed changed. Optimize at the new speed.")
            try:
                rig.consistent(self.geom, original["geometry"], opening=True)
                rig.check_point_path(preview.tip_ball(poses, original["config"]), self.geom)
            except ValueError as exc:
                workspace.verified.pop(index, None)
                raise ValueError("Setup changed since Optimize. Check markers and optimize again.") from exc
            job = deepcopy(original)
            settings, server = getattr(workspace, "path_settings", (workspace.cfg, None))
            planning_record.attach(job, planning_record.snapshot(
                result, settings, workspace.geom, server), index)
            job["session"] = str(uuid4())
            job["trials"][0]["uuid"] = str(uuid4())
            rig.validate(job)
        finally:
            workspace.lock.release()
        view = point_replay.view(job, poses)
        self.ui.save_plan(job, poses, "plans")
        self.job = job
        return view

    def adapt(self, data):
        import point_replay
        import point_trial

        self.job = None
        self.checked = False
        for entry, folder in point_replay.recordings(self.ui.DATA):
            if entry["id"] == data["parent"]:
                break
        else:
            raise ValueError("Select an archived point trial.")
        previous = json.loads((folder / "job.json").read_text())
        rig.validate(previous)
        self.update_progress("Checking the adapted approach from the measured rest…")
        cfg = dict(self.cfg, speed=previous["config"]["speed"])
        with (folder / "controls.jsonl").open() as stream:
            controls = [json.loads(line) for line in stream]
        job, poses = point_trial.Search(cfg, self.snap).adapt(previous, controls)
        view = point_replay.view(job, poses)
        old = previous["trials"][0]
        start = old.get("prepare_ticks", 0)
        extra = job["trials"][0]["hold"] - old["hold"]
        view["profile"]["measured"] = [
            [tick + extra * min(1, max(0, (tick-start)/(old["hold"]-start))), *row["measured_kgf"]]
            for row in controls if row["trial"] == old["uuid"]
            and (tick := row["sample"]) is not None and 0 <= tick < old["stop"]
            and len(row["measured_kgf"]) == 6 and all(map(math.isfinite, row["measured_kgf"]))
        ]
        self.ui.save_plan(job, poses, "plans")
        self.job = job
        return view

    def profile_demo(self, session):
        """Open a local archive as an isolated simulation on a --gui server."""
        import point_replay

        session = rig.identity(session)
        for entry, folder in point_replay.recordings(self.ui.DATA):
            if entry["id"] == session:
                break
        else:
            raise ValueError("Recording unavailable.")
        job = json.loads((folder / "job.json").read_text())
        rig.validate(job)
        review = Planner(self.args, self.ui)
        review.geom = job["geometry"]
        with np.load(self.ui.DATA / "plans" / session / "prediction.npz") as archive:
            view = point_replay.view(job, archive["poses"])
        self.demo_job = job
        return dict(view, scene=review.describe(job["config"], job["snapshot"], True))

    def edit_profile(self, data, demo=False):
        import point_profile
        import point_replay

        source = self.demo_job if demo else self.job
        if not source or source["session"] != data.get("session"):
            raise ValueError("This profile has changed. Reopen the plan.")
        if not demo:
            self.checked = False
        job, poses = point_profile.simulate(source, data["values"])
        view = point_replay.view(job, poses)
        if demo:
            self.demo_job = job
        else:
            self.ui.save_plan(job, poses, "plans")
            self.job = job
        return view

    def history(self):
        import point_replay

        return [entry for entry, _ in point_replay.recordings(self.ui.DATA)]

    def custom_scene(self, values):
        """Build a synthetic preview. Never reuse a measured job or snapshot."""
        self.verified.clear()
        self.simulation = None
        self.job = self.snap = self.revision = None
        self.custom, self.checked = True, False
        center = rig.vector(values["center"], 3)
        yaw, elevation, roll, radius, length, pair, tip = rig.vector(
            [
                values[k]
                for k in ("yaw", "elevation", "roll", "radius", "length", "pair", "tip")
            ],
            7,
        ).tolist()
        if not (
            np.max(np.abs(center)) <= 500
            and -180 <= yaw <= 180
            and -79 <= elevation <= 90
            and -180 <= roll <= 180
            and 5 <= radius <= 80
            and 60 <= length <= 500
            and 0 <= pair <= length - 32
            and 0 <= tip <= 25
        ):
            raise ValueError("Check the cylinder dimensions, pose and marker offsets.")
        a, b, c = np.radians([yaw, elevation, roll])
        axis = np.array([np.cos(a) * np.cos(b), np.sin(a) * np.cos(b), np.sin(b)])
        tangent = np.array([-np.sin(a), np.cos(a), 0])
        radial = np.cos(c) * tangent + np.sin(c) * np.cross(axis, tangent)
        side = pair - length / 2
        mount = center + side * axis
        offset = (radius + 7) * radial
        self.geom = dict(center_mm=center.tolist(), axis=axis.tolist(), markers_mm={})
        self.geom["r20_balls_mm"] = [
            p.tolist() for p in (center + (length / 2 + tip) * axis, mount + offset, mount - offset)
        ]
        self.cfg = dict(
            cylinder=f"arm_cyl_{radius}mm",
            length_mm=length,
            r20_side_z_mm=side,
            r20_tip_offset_mm=tip,
        )
        self.revision = str(uuid4())
        return dict(
            revision=self.revision,
            live=False,
            fits=preview.fits(),
            custom=values,
            geom=self.geom,
            cylinder="Custom cylinder",
            radius=radius,
            length=length,
            side=side,
            tip=tip,
            assumed=False,
            goals=[],
            rounds=1,
            speed=1,
            cameras=[],
            tracked=[],
            missing=[],
            clips=False,
            radii=(preview.RADII * 1000).tolist(),
            lengths=(preview.LENGTHS * 1000).tolist(),
            markers=self.geom["r20_balls_mm"],
        )

    def cache_scope(self):
        # Synthetic setups can be recreated exactly. A measured rest cannot.
        return (self.cfg, self.geom) if self.custom else self.revision

    def recent_runs(self):
        return [meta for scope, meta, _ in self.recent if scope == self.cache_scope()]

    def recall(self, key):
        for scope, meta, saved in self.recent:
            if meta["id"] == key and scope == self.cache_scope():
                result, settings, prepared = deepcopy(saved)
                self.path_settings, self.prepared = settings, prepared
                self.verified.clear()
                self.job = None
                self.checked = False
                result["plan_id"] = str(uuid4())
                self.simulation = result
                return dict(result, recent=self.recent_runs())
        raise ValueError("Run expired or setup changed. Choose a current run.")

    def plan(self, data):
        if not self.args.live and "recall" in data:
            return self.recall(data["recall"])
        guided = (data.get("planner") == "pathway"
                  and data.get("algorithm") in ("waypoints", "guided_cem"))
        if guided:
            import waypoints
            if self.args.live:
                raise ValueError("Define waypoints in simulation.")
            goals = data.get("goals")
            if not isinstance(goals, list) or len(goals) != 1:
                raise ValueError("Choose one grasp goal.")
            rig.check_goal(self.cfg, goals[0])
            if data.get("geometric_preview"):
                return waypoints.ideal_posture(self.cfg, self.geom, goals[0])
            if data.get("preview_waypoint"):
                speed = float(data["speed"])
                if not .1 <= speed <= 1:
                    raise ValueError("Choose 10–100% speed.")
                return waypoints.preview(dict(self.cfg, speed=speed, simulation_fit="vfp"),
                                         self.geom, data.get("server"), self.update_progress,
                                         data.get("waypoints"), data.get("final") is True)
        self.verified.clear()
        self.simulation = None
        self.job = None
        self.checked = False
        cfg = deepcopy(self.cfg)
        cfg.update(
            speed=float(data["speed"]), rounds=data["rounds"], goals=data["goals"]
        )
        if (
            not 0.1 <= cfg["speed"] <= 1
            or type(cfg["rounds"]) is not int
            or cfg["rounds"] < 1
        ):
            raise ValueError("Choose 10–100% speed and a positive round count.")
        if guided:
            waypoints.limits(cfg)
            cfg.update(waypoints=data.get("waypoints"))
        elif data.get("planner") == "pathway" and data.get("algorithm") == "rrt_free":
            cfg.update(goals=[], free_winding=data.get("free_winding", 0))
        for row in cfg["goals"]:
            rig.check_goal(cfg, row)
        if (
            self.custom
            or not self.args.live
            or data.get("auto")
            or data.get("optimize")
        ):
            cfg["simulation_fit"] = data.get("fit", "vfp")
            if cfg["simulation_fit"] not in preview.fits():
                raise ValueError(
                    "This material fit is unavailable on this workstation."
                )
            if data.get("planner") == "pathway":
                from pathway_web import plan
                result = plan(cfg, self.geom, data.get("server"), self.update_progress,
                              algorithm=data.get("algorithm", "pathway"))
            else:
                result = twin_compute.compute(
                    data.get("server"), "optimize" if data.get("optimize") else "discover",
                    cfg, self.geom, self.args.workers, self.update_progress,
                    goal=next(iter(cfg["goals"]), None),
                )
            result["plan_id"] = str(uuid4())
            self.simulation = result
            if data.get("planner") == "pathway" and not self.args.live and result["trials"]:
                search = planning_record.snapshot(result, cfg, self.geom, data.get("server"))
                self.path_settings = planning_record.Settings(cfg, data.get("server"), search)
                if getattr(self, "prepared", None):
                    for index, (job, _, _) in self.prepared.items():
                        planning_record.attach(job, search, index)
                meta = dict(id=result["plan_id"], time=time.time(), speed=cfg["speed"],
                            algorithm=result.get("algorithm", "pathway"),
                            goal=next(iter(cfg["goals"]), None))
                if "free_winding" in result:
                    meta["free_winding"] = result["free_winding"]
                saved = result, self.path_settings, getattr(self, "prepared", {})
                self.recent.appendleft((self.cache_scope(), meta, deepcopy(saved)))
                return dict(result, recent=self.recent_runs())
            return result
        for cam, roi in zip(cfg["cameras"], data.get("roi", []), strict=True):
            if roi == "saved":
                cam.pop("roi_px", None)
            else:
                cam["roi_px"] = None if roi == "full" else [int(x) for x in roi.split()]
        self.ui.check(cfg["cameras"], False)
        rig.check_config(cfg)
        winding = data.get("group")
        if winding in (-1, 1):
            cfg["goals"] = [g for g in cfg["goals"] if g[0] == winding]
            if not cfg["goals"]:
                raise ValueError("Add a goal for this winding first.")
            fresh = self.ui.snapshot(devices=False)
            rig.consistent(rig.geometry(fresh["bodies"], cfg), self.geom)
            self.snap = fresh
        job = self.ui.plan_snapshot(cfg, self.snap, self.args.workers)
        with np.load(
            self.ui.DATA / "plans" / job["session"] / "prediction.npz"
        ) as archive:
            poses = archive["poses"]
        trials = [dict(t, frames=preview.frames(poses, t)) for t in job["trials"]]
        self.job = job
        return dict(
            trials=trials,
            session=job["session"],
            distances=job["posture_distance_mm"],
            duration=len(job["targets"]) / rig.RATE,
            peak=float(np.max(job["targets"])),
            speed=1 / job["ramp_scale"],
        )

    def compare(self, data, *, refine=False):
        """Accept only the index of a current server-side simulated plan."""
        if not self.simulation or data.get("plan_id") != self.simulation["plan_id"]:
            raise ValueError("Plan changed. Search again before testing MPC.")
        i = data.get("index")
        rows = self.simulation["trials"]
        if type(i) is not int or not 0 <= i < len(rows):
            raise ValueError("Select a simulated plan.")
        if "path_kgf" in rows[i]:
            raise ValueError("Pathway includes trajectory optimization. Plan again to change the goal.")
        if refine and self.physical_preview and not self.custom and self.simulation["speed"] >= 0.25:
            if not PHYSICAL_OPTIMIZE:
                raise ValueError("Physical optimization paused. Use Deploy for forward playback.")
            return self.optimize_physical(data, i, rows[i])
        options = {}
        if not refine:
            seed = data.get("seed", 19)
            markers = data.get("markers", "all")
            if type(seed) is not int or not 0 <= seed <= 999999 or markers not in mpc.LAYOUTS:
                raise ValueError("Check the marker selection and disturbance seed.")
            options = dict(seed=seed, markers=markers)
        cfg = dict(self.cfg, speed=self.simulation["speed"], simulation_fit=rows[i]["fit"])
        result = twin_compute.compute(
            data.get("server"), "refine" if refine else "mpc", cfg, self.geom,
            self.args.workers, self.update_progress, trial=rows[i], **options,
        )
        if refine:
            self.verified.clear()
            # Keep the refined feedforward knots separate from simulation feedback.
            rows[i] = result["trial"]
            self.simulation.pop("distances", None)
            self.simulation["plan_id"] = result["plan_id"] = str(uuid4())
        return result

    def guide_path(self):
        return self.ui.DATA / "plans" / self.job["session"] / "markers.svg"

    def heartbeat(self, phase, seconds):
        self.phase = f"{phase} · {seconds:.0f} s remaining"
        if self.point and phase.split()[-1] in (
            "approach",
            "hold",
            "release",
            "settle",
        ):
            self.elapsed = max(0, self.duration - seconds)
        if time.monotonic() - self.last > 2:
            self.command = b"x"
        return self.command

    def dispatch(self, path, data):
        if self.point and path.startswith("/simulation/"):
            route = path.removeprefix("/simulation")
            if route not in ("/refresh", "/custom", "/plan", "/refine", "/mpc", "/progress"):
                raise ValueError("Simulation only.")
            if route == "/refine" or (route == "/mpc" and data.get("refine") is True):
                if not self.lock.acquire(False):
                    raise ValueError("Wait for the current rig operation to finish.")
                try:
                    return self.preview.dispatch(route, data)
                finally:
                    self.lock.release()
            return self.preview.dispatch(route, data)
        if path == "/info":
            from pathway_web import ALGORITHMS
            from waypoints import MAX_POINTS

            return dict(
                algorithms={key: label for key, (label, _) in ALGORITHMS.items()},
                waypoint_limits=dict(count=MAX_POINTS, peak=rig.POINT_TARGET, preload=rig.PRELOAD),
                point=self.point,
                point_protocol=rig.POINT_PID if self.point else None,
                physical_optimize=self.point and PHYSICAL_OPTIMIZE,
                profiles=True,
                recordings=self.history() if self.point else [],
                cameras=self.video_ids,
                recording_options=self.point,
            )
        if path == "/twin":
            return twin_compute.remote(data["server"])
        if path == "/progress":
            return dict(message=self.progress)
        if self.point and path == "/recording":
            import point_replay

            # Archived files and an independent scene need no live operations lock.
            job, view = point_replay.replay(self.ui.DATA, data["id"])
            review = Planner(self.args, self.ui)
            review.geom = job["geometry"]
            return dict(
                view, scene=review.describe(job["config"], job["snapshot"], True)
            )
        if path in ("/poll", "/stop", "/release"):
            if not self.phase or data.get("session") != self.running:
                raise ValueError("No active session")
            if path == "/stop":
                self.command = b"x"
            elif path == "/release" and self.command == b".":
                self.command = b"r"
            self.last = time.monotonic()
            return dict(phase=self.phase, elapsed=self.elapsed)
        if path == "/plan" and not self.args.live and "cancel_grasp" in data:
            token = data["cancel_grasp"]
            if not isinstance(token, str) or not 1 <= len(token) <= 64:
                raise ValueError("Invalid grasp request.")
            self.cancelled_grasps.append(token)
            return dict(cancelled=True)
        if (path == "/plan" and not self.args.live and data.get("waypoint_goal")
                and data.get("planner") == "pathway"
                and data.get("algorithm") in ("waypoints", "guided_cem")):
            # Only the snapshot needs the session lock. Foreground previews
            # own the progress display and can run throughout the solve.
            import waypoints
            with self.lock:
                if not self.revision or data.get("revision") != self.revision:
                    raise ValueError("Setup changed. Refresh the snapshot.")
                if not self.custom and not self.snap:
                    raise ValueError("Refresh the snapshot.")
                cfg, geom = deepcopy((self.cfg, self.geom))
            goals = data.get("goals")
            if not isinstance(goals, list) or len(goals) != 1:
                raise ValueError("Choose one grasp goal.")
            rig.check_goal(cfg, goals[0])
            cfg.update(speed=1., simulation_fit="vfp")
            from concurrent.futures import CancelledError
            token = data.get("grasp_id")

            def checkpoint():
                if self.revision != data["revision"] or token in self.cancelled_grasps:
                    raise CancelledError()

            try:
                checkpoint()
                result = waypoints.endpoints(cfg, geom, data.get("server"), lambda _: None,
                                             goals[0], checkpoint=checkpoint)
                checkpoint()
                return result
            except CancelledError:
                return dict(cancelled=True)
        if not self.lock.acquire(False):
            raise ValueError("Another operation is in progress.")
        try:
            if not self.args.live and path == "/profile-demo":
                return self.profile_demo(data["id"])
            if not self.args.live and path == "/edit-demo":
                return self.edit_profile(data, demo=True)
            if self.point and path == "/disarm":
                if data.get("revision") == self.revision:
                    self.job = self.snap = self.revision = None
                    self.checked = False
                return {}
            if self.point and path == "/video":
                import xrkinescope

                self.checked = False
                self.video_ids = []
                if data.get("enabled") is True:
                    self.video_ids = xrkinescope.available()
                return dict(cameras=self.video_ids)
            if self.point and path == "/tip-source":
                import point_trial

                self.checked = False
                cfg, snap = point_trial.snapshot(self.ui, data.get("tip_source", "auto"))
                rig.geometry(snap["bodies"], cfg)
                return dict(tip_source=snap["tip_source"], tracked=snap["updating"])
            if path == "/refresh":
                return self.refresh(data.get("tip_source", "auto"))
            if path == "/custom":
                scene = self.custom_scene(data["values"])
                return dict(scene, recent=self.recent_runs())
            if not self.revision or data.get("revision") != self.revision:
                raise ValueError("Setup changed. Refresh the snapshot.")
            if self.custom and path not in ("/plan", "/refine", "/mpc"):
                raise ValueError("Custom geometry is simulation only.")
            if not self.custom and not self.snap:
                raise ValueError("Refresh the snapshot.")
            if self.point and path == "/edit-profile":
                return self.edit_profile(data)
            if self.point and path == "/adapt":
                return self.adapt(data)
            if self.point and path == "/deploy":
                return self.deploy(data)
            if self.point and path in ("/plan", "/approach"):
                raise ValueError("Select a motion in Compare plans and click Deploy.")
            if path == "/plan":
                return self.plan(data)
            if path in ("/refine", "/mpc"):
                # Older tabs sent Optimize to /mpc with an explicit refine flag.
                return self.compare(data, refine=path == "/refine" or data.get("refine") is True)
            if (
                not self.args.live
                or not self.job
                or self.job["session"] != data["session"]
            ):
                raise ValueError("No current physical plan.")
            if path in ("/check", "/run") and getattr(self, "deployed_path", None):
                live, index = self.deployed_path
                tr = self.job["trials"][0]
                if tr.get("source", {}).get("plan_id") == live.simulation["plan_id"]:
                    planning_record.attach(self.job, getattr(live.path_settings, "search", None), index)
            job = deepcopy(self.job)
            if path in ("/check", "/run"):
                planning_record.require_metadata(job)
            if self.point:
                import xrkinescope

                if data.get("cameras") != self.video_ids:
                    raise ValueError("Video setting changed. Check equipment again.")
                if self.video_ids and self.video_ids != xrkinescope.available():
                    self.checked = False
                    raise ValueError("XRKineScope cameras changed. Reconnect video.")
                job["xrkinescope"] = list(self.video_ids)
                streams = {"mocap", "controls", "auxiliary"}
                record = data.get("record", dict.fromkeys(streams, True))
                if (not isinstance(record, dict) or set(record) != streams
                        or any(type(value) is not bool for value in record.values())):
                    raise ValueError("Invalid recording settings.")
                if path == "/run" and self.checked and record != self.checked_record:
                    raise ValueError("Recording settings changed. Check equipment again.")
                job["record"] = record.copy()
                source = data.get("tip_source", "auto")
                if source not in ("auto", "single", "rigid"):
                    raise ValueError("Unknown tip source.")
                if path == "/check":
                    job["tip_source"] = source
                    self.checked_record = record.copy()
                if path == "/run" and self.checked:
                    if not self.checked_tip or source != self.checked_tip[0]:
                        raise ValueError("Tip source changed. Check equipment again.")
                    job["tip_source"] = self.checked_tip[1]
            if "clip_targets" in job["geometry"]:
                self.ui.check_clips(job)
            if path == "/clips":
                return dict(status="Clips aligned")
            if path == "/check":
                self.checked = False
                job["session"] = str(uuid4())
                mode = "check"
            elif path == "/run" and self.checked and data.get("confirm") is True:
                mode = "execute"
                if self.point:
                    self.preview.verified.clear()
                self.job = self.snap = None
                self.checked = False
            else:
                raise ValueError("Check the equipment before starting.")
            self.running = data["session"]
            self.elapsed = None
            self.duration = len(job.get("targets", [])) / rig.RATE
            self.command = b"."
            self.last = time.monotonic()
            self.phase = "Connecting"
            summary = self.ui.collect(
                mode, job, self.args.video_dir, self.args.mac_cameras, self.heartbeat
            )
            self.checked = mode == "check" and summary["status"] == "checked"
            if self.point and self.checked:
                resolved = "rigid" if summary.get("tip_source") == "rigid" else source
                self.checked_tip = (source, resolved)
            return dict(
                status=summary["status"],
                needs_trim=summary.get("needs_trim", False),
                recordings=self.history() if self.point else [],
                error=summary.get("error"),
                loads=summary.get("final_status"),
                video=summary.get("video_interruption"),
                session=job["session"],
            )
        finally:
            self.progress = ""
            self.phase = ""
            self.lock.release()


def serve(args, ui):
    planner = Planner(args, ui)
    if not (DIST / "index.html").is_file():
        raise SystemExit("Run npm ci && npm run build in research/grab-cylinder/frontend")
    host = f"127.0.0.1:{args.port}"

    class Handler(BaseHTTPRequestHandler):
        def reply(self, body, kind, status=200):
            self.send_response(status)
            self.send_header("Content-Type", kind + "; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Frame-Options", "DENY")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.headers.get("Host") != host:
                return self.send_error(403)
            if (
                self.path == "/markers.svg"
                and planner.job
                and "clip_targets" in planner.job["geometry"]
            ):
                file = planner.guide_path()
                return self.reply(file.read_bytes(), "image/svg+xml")
            path = self.path.partition("?")[0]
            if path == "/":
                return self.reply((DIST / "index.html").read_bytes(), "text/html")
            file = DIST / "assets" / Path(path).name
            kind = {".js": "text/javascript", ".css": "text/css"}.get(file.suffix)
            if not kind or path != "/assets/" + file.name or not file.is_file():
                return self.send_error(404)
            self.reply(file.read_bytes(), kind)

        def do_POST(self):
            if (
                self.headers.get("Host") != host
                or self.headers.get("Origin") != "http://" + host
                or self.headers.get("Content-Type") != "application/json"
            ):
                return self.send_error(403)
            try:
                size = int(self.headers["Content-Length"])
                if not 0 < size <= 32768:
                    return self.send_error(413)
                result = planner.dispatch(self.path, json.loads(self.rfile.read(size)))
                body = json.dumps(result, allow_nan=False).encode()
            except Exception as exc:
                return self.reply(
                    json.dumps(dict(error=str(exc))).encode(), "application/json", 400
                )
            self.reply(body, "application/json")

    with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
        print(f"Grasp planner  http://{host}/", flush=True)
        server.serve_forever()
