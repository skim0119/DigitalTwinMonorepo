"""Loopback HTTP adapter for the planning and experiment workspaces."""

from pathlib import Path
import sys

import planner_session
import rig
import twin_compute
import waypoints
from experiment_session import ExperimentSession
from planner_session import SIMULATION_ROUTES

HERE = Path(__file__).parent
DIST = HERE / "frontend" / "dist"


class Planner(ExperimentSession):
    def dispatch(self, path, data):
        if self.point and path.startswith("/simulation/"):
            route = path.removeprefix("/simulation")
            if route not in SIMULATION_ROUTES:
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
            return dict(
                algorithms=planner_session.ALGORITHMS.copy(),
                waypoint_limits=dict(
                    count=waypoints.MAX_POINTS, peak=rig.POINT_TARGET, preload=rig.PRELOAD
                ),
                point=self.point,
                point_protocol=rig.POINT_PID if self.point else None,
                workspace=str(self.workspace) if self.point else None,
                defaultWorkspace=str(self.ui.DATA) if self.point else None,
                tip_tracking=self.point,
                physical_optimize=self.point and planner_session.PHYSICAL_OPTIMIZE,
                profiles=True,
                last_edit=self.last_edit() if self.point else None,
                trash=self.history(trash=True) if self.point else [],
                recordings=self.history() if self.point else [],
                cameras=self.video_ids,
                recording_options=self.point,
            )
        if path == "/twin":
            return twin_compute.remote(data["server"])
        return super().dispatch(path, data)


def serve(args, ui):
    planner = Planner(args, ui)
    if not (DIST / "index.html").is_file():
        raise SystemExit("Run npm ci && npm run build in research/grab-cylinder/frontend")
    sys.path.insert(0, str(rig.ROOT / "experiment/frontend"))
    import loopback

    def marker_path():
        if planner.job and "clip_targets" in planner.job["geometry"]:
            return planner.guide_path()

    loopback.serve(args.port, DIST, "Grasp planner", planner.dispatch, marker_path=marker_path)
