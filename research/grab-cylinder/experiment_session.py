"""Physical deployment, recording and operator controls."""

import json
import math
import time
from copy import deepcopy
from uuid import uuid4

import motion
import numpy as np
import planning_record
import point_profile
import point_replay
import point_trial
import preview
import rig
import xrkinescope
from planner_session import SIMULATION_ROUTES, PlannerSession
from trajectory import Motion


class ExperimentSession(PlannerSession):
    def __init__(self, args, ui):
        super().__init__(args, ui)
        self.command = b"."
        self.last = 0
        self.video_ids = []
        self.checked_record = None
        self.checked_tip = None
        self.elapsed = None
        self.demo_job = None
        if self.point:
            args_sim = deepcopy(args)
            args_sim.live = False
            args_sim.profile = ui.DEFAULT
            self.preview = PlannerSession(args_sim, ui)
            self.preview.physical_preview = True

    def direct_motion(self, selected, plan_id, index, speed):
        """Check one retimed route at measured rest without searching alternatives."""

        start = time.perf_counter()
        cfg = dict(self.cfg, speed=speed)
        search = point_trial.Search(cfg, self.snap)
        p = selected["prediction"]
        search.goal = selected.get("goal") or [p["winding"], p["axial_mm"], p["angle_deg"]]
        rig.check_goal(cfg, search.goal)
        if "path_kgf" in selected:
            table, tr = motion.motor_table(cfg, selected)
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
        self.job = None
        self.checked = False
        workspace = self.preview
        if not workspace.lock.acquire(False):
            raise ValueError("Wait for the current simulation to finish.")
        try:
            result = workspace.simulation
            index = data.get("index")
            if (
                workspace.custom
                or not workspace.snap
                or not result
                or workspace.revision != data.get("preview_revision")
                or result["plan_id"] != data.get("plan_id")
                or type(index) is not int
                or not 0 <= index < len(result["trials"])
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
                raise ValueError(
                    "Setup changed since Optimize. Check markers and optimize again."
                ) from exc
            job = deepcopy(original)
            settings, server = getattr(workspace, "path_settings", (workspace.cfg, None))
            planning_record.attach(
                job, planning_record.snapshot(result, settings, workspace.geom, server), index
            )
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
            [
                tick + extra * min(1, max(0, (tick - start) / (old["hold"] - start))),
                *row["measured_kgf"],
            ]
            for row in controls
            if row["trial"] == old["uuid"]
            and (tick := row["sample"]) is not None
            and 0 <= tick < old["stop"]
            and len(row["measured_kgf"]) == 6
            and all(map(math.isfinite, row["measured_kgf"]))
        ]
        self.ui.save_plan(job, poses, "plans")
        self.job = job
        return view

    def profile_demo(self, session):
        """Open a local archive as an isolated simulation on a --gui server."""

        session = rig.identity(session)
        for entry, folder in point_replay.recordings(self.ui.DATA):
            if entry["id"] == session:
                break
        else:
            raise ValueError("Recording unavailable.")
        job = json.loads((folder / "job.json").read_text())
        rig.validate(job)
        review = PlannerSession(self.args, self.ui)
        review.geom = job["geometry"]
        with np.load(self.ui.DATA / "plans" / session / "prediction.npz") as archive:
            view = point_replay.view(job, archive["poses"])
        self.demo_job = job
        return dict(view, scene=review.describe(job["config"], job["snapshot"], True))

    def edit_profile(self, data, demo=False):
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
        return [entry for entry, _ in point_replay.recordings(self.ui.DATA)]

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
        if path in SIMULATION_ROUTES:
            return super().dispatch(path, data)
        if self.point and path == "/recording":
            # Archived files and an independent scene need no live operations lock.
            job, view = point_replay.replay(self.ui.DATA, data["id"])
            review = PlannerSession(self.args, self.ui)
            review.geom = job["geometry"]
            return dict(view, scene=review.describe(job["config"], job["snapshot"], True))
        if path in ("/poll", "/stop", "/release"):
            if not self.phase or data.get("session") != self.running:
                raise ValueError("No active session")
            if path == "/stop":
                self.command = b"x"
            elif path == "/release" and self.command == b".":
                self.command = b"r"
            self.last = time.monotonic()
            return dict(phase=self.phase, elapsed=self.elapsed)
        with self.operation():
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
                self.checked = False
                self.video_ids = []
                if data.get("enabled") is True:
                    self.video_ids = xrkinescope.available()
                return dict(cameras=self.video_ids)
            if self.point and path == "/tip-source":
                self.checked = False
                cfg, snap = point_trial.snapshot(self.ui, data.get("tip_source", "auto"))
                rig.geometry(snap["bodies"], cfg)
                return dict(tip_source=snap["tip_source"], tracked=snap["updating"])
            self.check_revision(path, data)
            if not self.custom and not self.snap:
                raise ValueError("Refresh the snapshot.")
            if self.point and path == "/edit-profile":
                return self.edit_profile(data)
            if self.point and path == "/adapt":
                return self.adapt(data)
            if self.point and path == "/deploy":
                return self.deploy(data)
            if self.point and path == "/approach":
                raise ValueError("Select a motion in Compare plans and click Deploy.")
            return self.run_operation(path, data)

    def run_operation(self, path, data):
        if not self.args.live or not self.job or self.job["session"] != data["session"]:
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
            if data.get("cameras") != self.video_ids:
                raise ValueError("Video setting changed. Check equipment again.")
            if self.video_ids and self.video_ids != xrkinescope.available():
                self.checked = False
                raise ValueError("XRKineScope cameras changed. Reconnect video.")
            job["xrkinescope"] = list(self.video_ids)
            streams = {"mocap", "controls", "auxiliary"}
            record = data.get("record", dict.fromkeys(streams, True))
            if (
                not isinstance(record, dict)
                or set(record) != streams
                or any(type(value) is not bool for value in record.values())
            ):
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
