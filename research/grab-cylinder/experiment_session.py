"""Physical deployment, recording and operator controls."""

import json
import math
import subprocess
import time
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryFile
from uuid import uuid4

import numpy as np
import planning_record
import point_profile
import point_replay
import point_trial
import rig
import tip_feedback
import twin_compute
import xrkinescope
from index_session import move_recording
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
        self.tracking = None
        self.checked_tracking = None
        self.elapsed = None
        self.demo_job = None
        if self.point:
            args_sim = deepcopy(args)
            args_sim.live = False
            args_sim.profile = ui.DEFAULT
            self.preview = PlannerSession(args_sim, ui)
            self.preview.physical_preview = True

    def deploy_path(self, data):
        """Select an already evaluated live pathway. No hardware or simulation I/O."""
        self.job = self.pending_plan = None
        self.checked = False
        workspace = self.preview
        if not workspace.lock.acquire(False):
            raise ValueError("Wait for planning to finish.")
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
            ):
                raise ValueError("Select a current mocap plan in Compare plans.")
            row = result["trials"][index]
            if (
                "path_kgf" not in row
                or row["speed"] != data.get("speed")
                or not 0.25 <= row["speed"] <= 1
            ):
                raise ValueError("Select a measured plan at its original speed.")
            # The rig owns the selected row, including draft edits. A new search
            # can replace every preview cache while this motion is being edited.
            live = PlannerSession(workspace.args, self.ui)
            live.physical_preview = True
            live.cfg, live.snap, live.geom = workspace.cfg, workspace.snap, workspace.geom
            live.rest_search = workspace.rest_search
            live.path_settings = workspace.path_settings
            live.simulation = dict(plan_id=result["plan_id"], trials=[deepcopy(row)])
            if index in workspace.prepared:
                live.prepared[0] = deepcopy(workspace.prepared[index])
            self.deployed_path = live, index
            self.deployed_bends = live.cfg.get("rest_bends")
        finally:
            workspace.lock.release()
        return self.bind_path()

    def bind_path(self):
        live, index = self.deployed_path
        result = live.simulation
        row = result["trials"][0]
        self.checked = False
        self.job = self.pending_plan = None
        self.revision = str(uuid4())
        if 0 not in live.prepared:
            return dict(
                revision=self.revision,
                row=row,
                draft=row.get("needs_edit", "Refresh and plan again."),
            )
        original, poses, view = live.prepared[0]
        job = deepcopy(original)
        job["session"] = str(uuid4())
        job["setup"] = str(uuid4())
        tr = job["trials"][0]
        tr.update(
            uuid=str(uuid4()),
            goal_id=str(uuid4()),
            source=dict(plan_id=result["plan_id"], index=index, direct=True),
        )
        if not tr.get("profile_edited"):
            rig.validate(job)
        self.cfg, self.geom, self.snap = job["config"], job["geometry"], job["snapshot"]
        self.job = job
        self.pending_plan = (job, poses)
        return dict(
            view,
            revision=self.revision,
            session=job["session"],
            row=row,
            trials=[dict(view["trials"][0], **tr)],
        )

    def direct_motion(self, selected, plan_id, index, speed):
        """Retime the selected guide commands without rerunning a prediction."""

        cfg = dict(self.cfg, speed=speed)
        goal = selected.get("goal") or cfg["goals"][0]
        rig.check_goal(cfg, goal)
        table, tr = point_trial.retime(cfg, Motion.from_trial(selected))
        tr.update(prepare_ticks=0, source=dict(plan_id=plan_id, index=index, direct=True))
        return point_trial.forward_job(cfg, self.snap, self.geom, table, tr, goal), None

    def deploy(self, data):
        self.job = self.pending_plan = None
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
            job = deepcopy(original)
            settings, server = getattr(workspace, "path_settings", (workspace.cfg, None))
            planning_record.attach(
                job, planning_record.snapshot(result, settings, workspace.geom, server), index
            )
            self.deployed_bends = (
                workspace.cfg.get("rest_bends") if workspace.snap == self.snap else None
            )
            # This route just read the live setup. Keep the selected table and
            # seed tracking from that measurement, even for a cached trial.
            job.update(
                session=str(uuid4()), setup=str(uuid4()), snapshot=self.snap, geometry=self.geom
            )
            job["trials"][0].update(uuid=str(uuid4()), operator_review=True)
            rig.validate(job)
        finally:
            workspace.lock.release()
        view = point_replay.view(job, poses)
        self.ui.save_plan(job, poses, "plans")
        self.job = job
        return view

    def repeat_profile(self, data, *, adapt):
        self.job = self.pending_plan = None
        self.checked = False
        for entry, folder in point_replay.recordings(
            self.workspace, archives=self.workspace == self.ui.DATA
        ):
            if entry["id"] == data["parent"]:
                break
        else:
            if adapt or data["parent"] != self.last_edit():
                raise ValueError("Select an archived point trial.")
            folder = self.ui.DATA / "plans" / rig.identity(data["parent"])
        previous = json.loads((folder / "job.json").read_text())
        rig.validate(previous)
        if previous["session"] != data["parent"] or previous["snapshot"].get("synthetic"):
            raise ValueError("Select a measured point profile.")
        cfg = dict(self.cfg, speed=previous["config"]["speed"])
        controls = None
        if adapt:
            with (folder / "controls.jsonl").open() as stream:
                controls = [json.loads(line) for line in stream]
        job = point_trial.repeat_forward(cfg, self.snap, self.geom, previous, controls)
        view = (
            point_replay.view(job, None)
            if adapt
            else point_replay.historical_view(self.ui.DATA, job, previous)
        )
        old = previous["trials"][0]
        start = old.get("prepare_ticks", 0)
        extra = job["trials"][0]["hold"] - old["hold"]
        view["profile"]["measured"] = [
            [
                tick + extra * min(1, max(0, (tick - start) / (old["hold"] - start))),
                *row["measured_kgf"],
            ]
            for row in controls or []
            if row["trial"] == old["uuid"]
            and (tick := row["sample"]) is not None
            and 0 <= tick < old["stop"]
            and len(row["measured_kgf"]) == 6
            and all(map(math.isfinite, row["measured_kgf"]))
        ]
        self.ui.save_plan(job, None, "plans")
        self.job = job
        return view

    def profile_demo(self, session):
        """Open a local archive as an isolated simulation on a --gui server."""

        session = rig.identity(session)
        for entry, folder in point_replay.recordings(
            self.workspace, archives=self.workspace == self.ui.DATA
        ):
            if entry["id"] == session:
                break
        else:
            raise ValueError("Recording unavailable.")
        job = json.loads((folder / "job.json").read_text())
        rig.validate(job)
        review = PlannerSession(self.args, self.ui)
        review.geom = job["geometry"]
        self.demo_poses = point_replay.saved_poses(self.ui.DATA, job, folder)
        view = point_replay.view(job, self.demo_poses)
        self.demo_job = job
        return dict(view, scene=review.describe(job["config"], job["snapshot"], True))

    def edit_profile(self, data, demo=False):
        source = self.demo_job if demo else self.job
        if not source or source["session"] != data.get("session"):
            raise ValueError("This profile has changed. Reopen the plan.")
        if not demo:
            self.checked = False
        if data.get("simulate") is True:
            job = deepcopy(source)
            job["session"] = str(uuid4())
            tr = job["trials"][0]
            search = point_trial.Search(job["config"], job["snapshot"])
            search.goal = tr["goal"]
            _, _, poses = search.verify(np.asarray(job["targets"]), tr, tr["approach"], 1, 1)
            tr["profile_edited"] = False
            rig.validate(job)
        else:
            timing = data.get("timing")
            table = point_profile.rebuild(source, data["values"], data.get("gains"), timing)
            layout = point_profile.edit_timing(point_profile.describe(source), timing) if timing else None
            job = point_profile.apply_targets(source, table, layout)
            poses = self.demo_poses if demo else None
            if not demo and self.pending_plan is not None:
                poses = self.pending_plan[1]
        if data.get("timing") and not data.get("simulate"):
            poses = None
        elif poses is None:
            poses = point_replay.saved_poses(self.ui.DATA, source)
        view = (
            point_replay.historical_view(self.ui.DATA, job)
            if poses is None and not demo and not data.get("timing")
            else point_replay.view(job, poses)
        )
        if demo:
            self.demo_job = job
            self.demo_poses = poses
        else:
            self.ui.save_plan(job, poses, "plans")
            self.job = job
            self.pending_plan = None
        return view

    def prepare_tracking(self, data):
        job = self.job
        if not rig.reviewed_point(job):
            raise ValueError("Select a reviewed single-tip profile.")
        self.checked = False
        self.tracking = None
        rig.validate(job)
        tr = job["trials"][0]
        cfg = dict(job["config"])
        if tr.get("source", {}).get("direct") and self.deployed_bends is not None:
            cfg["rest_bends"] = self.deployed_bends
        result = twin_compute.compute(
            data.get("server"),
            "tip_tracking",
            cfg,
            job["geometry"],
            self.args.workers,
            self.update_progress,
            targets=job["targets"],
            trial=dict(hold=tr["hold"], release=tr["release"]),
            settings=tip_feedback.settings(**data["settings"]),
        )
        plan = result["tracking"]
        tip_feedback.Tracker(plan, len(job["targets"]), tr, cfg["target_limit_kgf"])
        token = str(uuid4())
        self.tracking = (job["session"], token, plan)
        return dict(
            token=token,
            seconds=result["seconds"],
            compute=result["compute"],
            reference=plan["reference_mm"][::3],
            frames=plan.get("frames_mm"),
        )

    @property
    def workspace(self):
        selected = getattr(self.ui, "WORKSPACE", None)
        return selected if isinstance(selected, Path) else self.ui.DATA

    def choose_workspace(self, reset):
        if reset:
            selected = None
        else:
            result = subprocess.run(
                [
                    "osascript",
                    "-e",
                    'POSIX path of (choose folder with prompt "Choose a SpiRob recording workspace")',
                ],
                text=True,
                capture_output=True,
            )
            if result.returncode:
                if "(-128)" in result.stderr:
                    return
                raise ValueError("Unable to open folder picker.")
            selected = Path(result.stdout.rstrip("\n")).resolve(strict=True)
            if not selected.is_dir() or any(
                (selected / d).is_symlink() for d in ("recordings", "trash", "recordings.csv")
            ):
                raise ValueError("Choose a folder without linked recording directories.")
            if (selected / "recordings.csv").exists() and not (selected / "recordings").is_dir():
                raise ValueError("Choose a workspace without an unrelated recordings.csv file.")
            with TemporaryFile(dir=selected):
                pass
            if selected == self.ui.DATA.resolve():
                selected = None
        self.ui.WORKSPACE = selected

    def history(self, *, trash=False):
        return [
            entry
            for entry, _ in point_replay.recordings(
                self.workspace, trash=trash, archives=self.workspace == self.ui.DATA
            )
        ]

    def last_edit(self):
        if not isinstance(self.ui.DATA, Path):
            return None
        plans = self.ui.DATA / "plans"
        for path in sorted(plans.glob("*/job.json"), key=lambda p: p.stat().st_mtime, reverse=True):
            try:
                job = json.loads(path.read_text())
                if (
                    rig.reviewed_point(job)
                    and job["trials"][0].get("edited_from")
                    and not job["snapshot"].get("synthetic")
                ):
                    return job["session"]
            except (OSError, ValueError, KeyError, TypeError):
                continue

    def guide_path(self):
        return self.ui.DATA / "plans" / self.job["session"] / "markers.svg"

    def home(self, data):
        if not self.point or data.get("confirm") is not True:
            raise ValueError("Confirm homing in the live rig.")
        self.running = rig.identity(data["session"])
        self.checked = False
        self.command = b"."
        self.elapsed = None
        started = self.last = time.monotonic()
        self.phase = "Starting"

        def operator(phase, _remaining):
            if time.monotonic() - self.last > 2:
                self.command = b"x"
            if self.command != b".":
                self.phase = "Stopping"
                return b"x"
            if phase == "Homing":
                self.phase = phase
            # A delayed start request alone cannot enable motion.
            return b"." if self.last > started else b""

        result = self.ui.home(operator)
        if result.get("error"):
            raise ValueError(result["error"])
        if self.command != b"x":
            raise ValueError("PID_multi lost contact. Check the arm locally.")
        return result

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
        if path == "/spirob-status":
            return dict(available=self.point and self.ui.spirob_available())
        if path in SIMULATION_ROUTES:
            return super().dispatch(path, data)
        if self.point and path == "/recording":
            # Archived files and an independent scene need no live operations lock.
            job, view = point_replay.replay(
                self.workspace, data["id"], archives=self.workspace == self.ui.DATA
            )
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
            if path == "/home":
                return self.home(data)
            if self.point and path == "/workspace":
                previous = getattr(self.ui, "WORKSPACE", None)
                try:
                    self.choose_workspace(data.get("reset"))
                    return dict(
                        workspace=str(self.workspace),
                        recordings=self.history(),
                        trash=self.history(trash=True),
                    )
                except Exception:
                    self.ui.WORKSPACE = previous
                    raise
            if self.point and path in ("/delete-recording", "/restore-recording"):
                move_recording(self.workspace, data["id"], restore=path == "/restore-recording")
                return dict(recordings=self.history(), trash=self.history(trash=True))
            if not self.args.live and path == "/profile-demo":
                return self.profile_demo(data["id"])
            if not self.args.live and path == "/edit-demo":
                return self.edit_profile(data, demo=True)
            if self.point and path == "/disarm":
                if data.get("revision") == self.revision:
                    self.job = self.snap = self.revision = None
                    self.pending_plan = None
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
            if self.point and path == "/deploy":
                preview = self.preview.simulation
                if data.get("pathway") is True or (
                    preview and any("path_kgf" in row for row in preview["trials"])
                ):
                    return self.deploy_path(data)
            self.check_revision(path, data)
            if self.point and path == "/edit-deployed-path":
                if not self.deployed_path or data.get("session") != (self.job or {}).get("session"):
                    raise ValueError("Deploy the selected path again.")
                live, _ = self.deployed_path
                live.edit_path(dict(data, index=0, plan_id=live.simulation["plan_id"]))
                return self.bind_path()
            if not self.custom and not self.snap:
                raise ValueError("Refresh the snapshot.")
            if self.point and path == "/edit-profile":
                return self.edit_profile(data)
            if self.point and path in ("/adapt", "/reuse"):
                return self.repeat_profile(data, adapt=path == "/adapt")
            if self.point and path == "/manual":
                self.checked = False
                self.job = self.pending_plan = None
                cfg = dict(self.cfg, speed=float(data["speed"]))
                if not 0.25 <= cfg["speed"] <= 1:
                    raise ValueError("Choose 25–100% ramp speed.")
                job = point_trial.manual_profile(cfg, self.snap, self.geom, data["goal"])
                view = point_replay.view(job, None)
                self.ui.save_plan(job, None, "plans")
                self.job = job
                return view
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
            if path == "/prepare-tracking":
                return self.prepare_tracking(data)
            token = data.get("tracking")
            if token is not None:
                if not self.tracking or self.tracking[:2] != (job["session"], token):
                    raise ValueError("Prepare tracking for this force profile.")
                job["feedback"] = self.tracking[2]
            if path == "/run" and token != self.checked_tracking:
                raise ValueError("Control mode changed. Check equipment again.")
            if path in ("/check", "/run") and any(
                tr.get("profile_edited") for tr in job.get("trials", [])
            ):
                rig.validate(job)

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
            self.checked_tracking = data.get("tracking")
            if self.point and self.pending_plan is not None:
                self.ui.save_plan(*self.pending_plan, "plans")
                self.pending_plan = None
            job["session"] = str(uuid4())
            mode = "check"
        elif path == "/run" and self.checked and data.get("confirm") is True:
            mode = "execute"
            if self.point:
                self.deployed_path = None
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
