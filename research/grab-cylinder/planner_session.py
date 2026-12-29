"""Scene revisions, candidate selection and cooperative grasp cancellation."""

import json
import threading
import time
from collections import deque
from concurrent.futures import CancelledError
from contextlib import contextmanager
from copy import copy, deepcopy
from uuid import uuid4

import cylinder_r20 as r20
import motion
import mpc
import numpy as np
import planning
import planning_record
import point_profile
import point_replay
import point_trial
import preview
import rig
import twin_compute
import waypoints
from gpu_monitor import monitor

ALGORITHMS = {
    "rrt_cem": "Kinodynamic RRT + CEM",
    "guided_cem": "Guided trajectory CEM",
}
PHYSICAL_OPTIMIZE = False
SIMULATION_ROUTES = ("/refresh", "/custom", "/plan", "/edit-path", "/refine", "/mpc", "/progress")


class PlannerSession:
    def __init__(self, args, ui):
        self.args, self.ui = args, ui
        self.lock = threading.Lock()
        # Remember early cancellation even if the solve request arrives later.
        self.cancelled_grasps = deque(maxlen=128)
        self.cancelled_searches = deque(maxlen=128)
        self.search_id = None
        self.snap = self.job = self.cfg = None
        self.phase = ""
        self.revision = None
        self.checked = False
        self.custom = False
        self.simulation = None
        self.verified = {}
        self.recent = deque(maxlen=10)
        self.rest_search = None
        self.prepared = {}
        self.pending_plan = None
        self.progress = ""
        self.gpu_readings = {}
        self.search_preview = None
        self.point = args.live and args.profile is None
        # The experiment and simulator have separate revisions, plans and
        # playback state. A simulation request cannot arm an experiment.
        self.physical_preview = False
        self.deployed_path = None
        self.deployed_bends = None

    def update_progress(self, message):
        self.check_cancelled()
        self.progress = message

    def update_preview(self, preview):
        self.search_preview = preview

    def check_cancelled(self):
        if self.search_id in self.cancelled_searches:
            raise CancelledError()

    def refresh(self, source="auto"):
        self.verified.clear()
        self.prepared.clear()
        self.deployed_path = self.deployed_bends = None
        self.rest_search = self.pending_plan = None
        self.simulation = None
        self.custom = self.checked = False
        self.job = self.snap = self.revision = None
        if self.point:
            cfg, snap = point_trial.snapshot(self.ui, source)
            self.geom = rig.geometry(snap["bodies"], cfg)
            self.cfg, self.snap, self.revision = cfg, snap, str(uuid4())
            return self.describe(cfg, snap, True)
        if self.physical_preview:
            try:
                cfg, snap = point_trial.snapshot(self.ui)
            except ValueError as exc:
                self.update_progress(f"Nominal rest · {exc}")
            else:
                self.geom = rig.geometry(snap["bodies"], cfg)
                self.cfg, self.snap, self.revision = cfg, snap, str(uuid4())
                scene = self.describe(cfg, snap, True)
                try:
                    search = point_trial.Search(cfg, snap)
                    bends = np.asarray(search.program.bends)
                    if not np.isfinite(bends).all() or not np.isfinite(search.rest).all():
                        raise ValueError("Nonfinite rest estimate")
                except (
                    ValueError,
                    RuntimeError,
                    ArithmeticError,
                    OSError,
                    np.linalg.LinAlgError,
                ) as exc:
                    # A failed model fit must not discard a real tip measurement.
                    self.update_progress(f"Using nominal twin rest · {exc}")
                else:
                    cfg["rest_bends"] = bends.tolist()
                    self.rest_search = search
                    scene["rest"] = search.rest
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
            fits={"vfp": "Deployed VFP"} if self.physical_preview else preview.fits(),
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
                + (np.array(cfg["r20_markers_mm"]) - cfg["center_in_body_mm"]) @ transform
            ).tolist()
        return result

    def optimize_physical(self, data, index, selected):
        """Called under the preview lock. No executable session is armed here."""

        self.verified.pop(index, None)
        speed = float(data.get("speed", self.simulation["speed"]))
        if not 0.25 <= speed <= 1:
            raise ValueError("Physical optimization requires 25–100% speed.")
        self.update_progress("Measuring the arm, cylinder and tip…")
        cfg, snap = point_trial.snapshot(self.ui)
        if cfg["cylinder"] != self.cfg["cylinder"] or cfg["length_mm"] != self.cfg["length_mm"]:
            raise ValueError("Cylinder changed. Refresh Compare plans.")
        search = point_trial.Search(dict(cfg, speed=speed), snap)
        plan_id = self.simulation["plan_id"]
        job, poses = search.optimize(selected, plan_id, index, self.update_progress)
        trial = job["trials"][0]
        row = dict(
            trial,
            frames=preview.frames(poses, trial),
            verified=job["session"],
            speed=speed,
            fit="vfp",
            nominal=selected["prediction"],
        )
        self.verified[index] = (job, poses)
        return dict(plan_id=plan_id, trial=row)

    def prepare_path(self, index, row):
        """Bind the motor table first. Attach a preview only when available."""

        sim = row.pop("_trace", None)
        self.prepared.pop(index, None)
        if not self.physical_preview or self.custom or row["speed"] < 0.25:
            return
        if not self.cfg.get("point_tip") or "arm_tip" not in self.geom["markers_mm"]:
            row["needs_edit"] = "Refresh with the tip marker visible and plan again."
            return
        cfg = dict(self.cfg, speed=row["speed"])
        cfg.pop("rest_bends", None)
        try:
            table, tr = motion.motor_table(cfg, row)
            job = point_trial.forward_job(cfg, self.snap, self.geom, table, tr, row["goal"])
        except ValueError as exc:
            row["needs_edit"] = str(exc)
            return
        row.pop("needs_edit", None)
        self._attach_preview(index, row, job, sim)

    def _attach_preview(self, index, row, job, sim):
        """Update poses and metrics without replacing the job's motor samples."""
        table = np.asarray(job["targets"])
        tr = job["trials"][0]
        poses = sim.get("poses") if isinstance(sim, dict) else None
        if not point_replay.valid_poses(poses, len(table)):
            poses = None
        if poses is not None and self.rest_search is not None:
            search = copy(self.rest_search)
            search.cfg, search.goal = job["config"], row["goal"]
            try:
                _, report, _ = search.assess(
                    table, dict(tr, prepare_ticks=0, operator_review=True), sim, search.target
                )
                json.dumps(report, allow_nan=False)
            except (
                ValueError,
                TypeError,
                KeyError,
                IndexError,
                ArithmeticError,
                RuntimeError,
            ) as exc:
                row["path_note"] = f"Preview metrics unavailable · {exc}"
            else:
                for key in ("prediction", "approach", "simulation_notes"):
                    if key in report:
                        job["trials"][0][key] = report[key]
                job.update(rest_fit_mm=search.program.error, rest_bias_mm=search.bias)
        self.prepared[index] = job, poses, point_replay.view(job, poses)

    def custom_scene(self, values):
        """Build a synthetic preview. Never reuse a measured job or snapshot."""
        self.verified.clear()
        self.prepared.clear()
        self.rest_search = None
        self.simulation = None
        self.job = self.snap = self.revision = None
        self.custom, self.checked = True, False
        center = rig.vector(values["center"], 3)
        yaw, elevation, roll, radius, length, pair, tip = rig.vector(
            [values[k] for k in ("yaw", "elevation", "roll", "radius", "length", "pair", "tip")],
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
        guided = False
        if data.get("planner") == "pathway":
            algorithm = data.get("algorithm", planning.DEFAULT_ALGORITHM)
            if not isinstance(algorithm, str) or algorithm not in ALGORITHMS:
                raise ValueError("Choose an available planning algorithm.")
            guided = algorithm == "guided_cem"
        if guided:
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
                if not 0.1 <= speed <= 1:
                    raise ValueError("Choose 10–100% speed.")
                preview_result = planning.preview_waypoint(
                    dict(self.cfg, speed=speed, simulation_fit="vfp"),
                    self.geom,
                    data.get("server"),
                    self.update_progress,
                    data.get("waypoints"),
                    data.get("final") is True,
                )
                self.check_cancelled()
                return preview_result
        self.verified.clear()
        self.prepared.clear()
        self.simulation = None
        self.job = None
        self.checked = False
        cfg = deepcopy(self.cfg)
        cfg.update(speed=float(data["speed"]), rounds=data["rounds"], goals=data["goals"])
        if not 0.1 <= cfg["speed"] <= 1 or type(cfg["rounds"]) is not int or cfg["rounds"] < 1:
            raise ValueError("Choose 10–100% speed and a positive round count.")
        if guided:
            waypoints.limits(cfg)
            cfg.update(waypoints=data.get("waypoints"))
        for row in cfg["goals"]:
            rig.check_goal(cfg, row)
        if self.custom or not self.args.live or data.get("auto") or data.get("optimize"):
            # The experiment planner uses the deployed model even for custom scenes.
            cfg["simulation_fit"] = "vfp"
            if data.get("planner") == "pathway":
                visualize = guided or (algorithm == "rrt_cem" and not self.args.live)
                with monitor(None if visualize else data.get("server")) as readings:
                    self.gpu_readings = readings
                    try:
                        result = planning.plan(
                            cfg,
                            self.geom,
                            data.get("server"),
                            self.update_progress,
                            algorithm=algorithm,
                            checkpoint=self.check_cancelled,
                            preview=self.update_preview if visualize else None,
                        )
                    finally:
                        self.gpu_readings = {}
                self.check_cancelled()
                self.path_settings = cfg, data.get("server")
                for index, row in enumerate(result["trials"]):
                    self.prepare_path(index, row)
            else:
                result = twin_compute.compute(
                    data.get("server"),
                    "optimize" if data.get("optimize") else "discover",
                    cfg,
                    self.geom,
                    self.args.workers,
                    self.update_progress,
                    goal=next(iter(cfg["goals"]), None),
                )
            self.check_cancelled()
            result["plan_id"] = str(uuid4())
            self.simulation = result
            if data.get("planner") == "pathway" and not self.args.live and result["trials"]:
                search = planning_record.snapshot(result, cfg, self.geom, data.get("server"))
                self.path_settings = planning_record.Settings(cfg, data.get("server"), search)
                if getattr(self, "prepared", None):
                    for index, (job, _, _) in self.prepared.items():
                        planning_record.attach(job, search, index)
                meta = dict(
                    id=result["plan_id"],
                    time=time.time(),
                    speed=cfg["speed"],
                    algorithm=result.get("algorithm", planning.DEFAULT_ALGORITHM),
                    goal=next(iter(cfg["goals"]), None),
                )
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
        with np.load(self.ui.DATA / "plans" / job["session"] / "prediction.npz") as archive:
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

    def edit_path(self, data):
        result = self.simulation
        i = data.get("index")
        if (
            not result
            or data.get("plan_id") != result["plan_id"]
            or type(i) is not int
            or not 0 <= i < len(result["trials"])
        ):
            raise ValueError("Plan changed. Plan again.")
        trial = result["trials"][i]
        if "path_kgf" not in trial:
            raise ValueError("Select a pathway plan.")
        if data.get("simulate") is True:
            cfg, server = self.path_settings
            goal = trial["goal"]
            search = planning.Search(
                cfg,
                self.geom,
                server[0] if isinstance(server, list) else server,
                goal[0],
                goal,
                self.update_progress,
            )
            if "terminal_mm" in trial:
                search.targets = [np.asarray(trial["terminal_mm"])]
            prior = self.prepared.get(i)
            table = np.asarray(prior[0]["targets"]) if prior else motion.profile_table(trial)[0]
            revised = search.replay_profile(trial, table)
            if prior:
                job = deepcopy(prior[0])
                job["session"] = str(uuid4())
                tr = job["trials"][0]
                tr.update(profile_edited=False, prediction=revised["prediction"], approach=None)
                tr.pop("simulation_notes", None)
                self._attach_preview(i, revised, job, revised.pop("_trace"))
            else:
                self.prepare_path(i, revised)
            result["trials"][i] = revised
            result["plan_id"] = str(uuid4())
            self.verified.clear()
            return result
        timing = data.get("timing")
        path = motion.edited_path(trial, data.get("values"), timing)
        revised = dict(
            trial,
            path_kgf=path.tolist(),
            profile_edited=True,
            path_note="Preview outdated · Forces edited.",
        )
        layout = None
        if timing is not None:
            layout = point_profile.edit_timing(motion.profile(trial), timing)
            revised.update(point_profile.phases(layout), frames=[])
            revised.pop("comparison", None)
            revised.pop("trackingFrames", None)
        revised["profile"] = motion.profile(revised)
        if i in self.prepared:
            source, poses, _ = self.prepared[i]
            table, _ = motion.profile_table(revised)
            job = point_profile.apply_targets(source, table, layout)
            if layout is not None:
                poses = None
            self.prepared[i] = job, poses, point_replay.view(job, poses)
        result["trials"][i] = revised
        result["plan_id"] = str(uuid4())
        self.verified.clear()
        return result

    def compare(self, data, *, refine=False):
        """Accept only the index of a current server-side simulated plan."""
        if not self.simulation or data.get("plan_id") != self.simulation["plan_id"]:
            raise ValueError("Plan changed. Search again before testing MPC.")
        i = data.get("index")
        rows = self.simulation["trials"]
        if type(i) is not int or not 0 <= i < len(rows):
            raise ValueError("Select a simulated plan.")
        if "path_kgf" in rows[i]:
            raise ValueError(
                "Pathway includes trajectory optimization. Plan again to change the goal."
            )
        if (
            refine
            and self.physical_preview
            and not self.custom
            and self.simulation["speed"] >= 0.25
        ):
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
        cfg = dict(self.cfg, speed=self.simulation["speed"], simulation_fit="vfp")
        result = twin_compute.compute(
            data.get("server"),
            "refine" if refine else "mpc",
            cfg,
            self.geom,
            self.args.workers,
            self.update_progress,
            trial=rows[i],
            **options,
        )
        self.check_cancelled()
        if refine:
            self.verified.clear()
            # Keep the refined feedforward knots separate from simulation feedback.
            rows[i] = result["trial"]
            self.simulation.pop("distances", None)
            self.simulation["plan_id"] = result["plan_id"] = str(uuid4())
        return result

    @contextmanager
    def operation(self):
        if not self.lock.acquire(False):
            raise ValueError("Another operation is in progress.")
        try:
            yield
        finally:
            self.progress = ""
            self.search_preview = None
            self.search_id = None
            self.phase = ""
            self.lock.release()

    def compute_grasp(self, data):
        # Only the snapshot needs the session lock. Foreground previews
        # own the progress display and can run throughout the solve.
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
        cfg.update(speed=1.0, simulation_fit="vfp")
        token = data.get("grasp_id")

        def checkpoint():
            if self.revision != data["revision"] or token in self.cancelled_grasps:
                raise CancelledError()

        try:
            checkpoint()
            result = planning.compute_grasp(
                cfg, geom, data.get("server"), None, goals[0], checkpoint=checkpoint
            )
            checkpoint()
            return result
        except CancelledError:
            return dict(cancelled=True)

    def check_revision(self, path, data):
        if not self.revision or data.get("revision") != self.revision:
            raise ValueError("Setup changed. Refresh the snapshot.")
        if self.custom and path not in ("/plan", "/edit-path", "/refine", "/mpc"):
            raise ValueError("Custom geometry is simulation only.")

    def dispatch(self, path, data):
        if path == "/progress":
            return dict(message=self.progress, gpus=self.gpu_readings.copy(),
                        preview=self.search_preview)
        # Cancellation must bypass the operation lock held by the solver.
        if path == "/plan" and not self.args.live and "cancel_search" in data:
            token = data["cancel_search"]
            if not isinstance(token, str) or not 1 <= len(token) <= 64:
                raise ValueError("Invalid search request.")
            self.cancelled_searches.append(token)
            return dict(cancelled=True)
        if path == "/plan" and not self.args.live and "cancel_grasp" in data:
            token = data["cancel_grasp"]
            if not isinstance(token, str) or not 1 <= len(token) <= 64:
                raise ValueError("Invalid grasp request.")
            self.cancelled_grasps.append(token)
            return dict(cancelled=True)
        if (
            path == "/plan"
            and not self.args.live
            and data.get("waypoint_goal")
            and data.get("planner") == "pathway"
            and data.get("algorithm") == "guided_cem"
        ):
            return self.compute_grasp(data)
        with self.operation():
            if path == "/refresh":
                return self.refresh(data.get("tip_source", "auto"))
            if path == "/custom":
                scene = self.custom_scene(data["values"])
                return dict(scene, recent=self.recent_runs())
            self.check_revision(path, data)
            if not self.custom and not self.snap:
                raise ValueError("Refresh the snapshot.")
            if path == "/edit-path" and not self.args.live:
                return self.edit_path(data)
            if self.point and path == "/plan":
                raise ValueError("Select a motion in Compare plans and click Deploy.")
            if path in ("/plan", "/refine", "/mpc"):
                if not self.args.live:
                    self.search_id = data.get("search_id")
                try:
                    self.check_cancelled()
                    if path == "/plan":
                        return self.plan(data)
                    return self.compare(data, refine=path == "/refine" or data.get("refine") is True)
                except CancelledError:
                    return dict(cancelled=True)
            raise ValueError("Simulation only.")
