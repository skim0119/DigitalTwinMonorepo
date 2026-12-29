"""Free-motion previews on the existing persistent Newton VFP workers."""

import numpy as np
from scipy.spatial.transform import Rotation

from trajectories import rig, table
import marker_mount
from path_rollout import unpack
from plant import LENGTHS, RADII
import preview
from rig_plan import rest_fit
import twin_compute

HOSTS = ("kole", "gulam")
LINKS = marker_mount.profile()["marker_links"]


def geometry():
    return dict(lengths=(1000 * LENGTHS).tolist(), radii=(1000 * RADII).tolist(),
                links=LINKS, fits=preview.fits(), hosts=HOSTS)


def fit_rest(snapshot, registration):
    bodies = snapshot["bodies"]
    fresh = set(snapshot["updating"])
    if "arm_base" not in fresh:
        raise ValueError("No updating arm_base.")
    origin, base = rig.pose(bodies["arm_base"])
    yaw = registration.get("model_to_base_yaw_deg", rig.BASE_YAW)
    inverse = (base @ Rotation.from_euler("z", yaw, degrees=True).as_matrix()).T
    origin += base @ rig.vector(registration.get("model_origin_in_base_mm", [0]*3), 3)
    offsets = registration.get("marker_offsets_mm", {})
    markers = {}
    for name in LINKS:
        if name not in fresh:
            continue
        row = bodies[name]
        if len(row) == 3:
            world = 1000 * rig.vector(row, 3)
        else:
            world, mount = rig.pose(row)
            world += mount @ rig.vector(offsets.get(name, [0]*3), 3)
        point = inverse @ (world - origin)
        if 5 <= np.linalg.norm(point) <= 300:
            markers[name] = point.tolist()
    source = "Tracked"
    if not markers:
        # With centered balls only, accept a unique candidate near each station
        # at rest. Never treat a rigid body's reflectors as independent poses.
        source = "Markers"
        cloud = [inverse @ (1000 * rig.vector(p, 3) - origin)
                 for p in snapshot.get("points_m", [])]
        lengths = 1000 * LENGTHS.cumsum()
        for name, index in LINKS.items():
            near = [p for p in cloud if p[2] < 0 and
                    abs(np.linalg.norm(p) - lengths[index]) < 17]
            if len(near) == 1:
                markers[name] = near[0].tolist()
    if not markers:
        raise ValueError("No fresh arm stations or unambiguous centered markers.")
    bends, error = rest_fit(dict(marker_links={k: LINKS[k] for k in markers}),
                            dict(markers_mm=markers))
    return dict(source=source, bends=bends.tolist(), error=round(error, 2),
                markers=markers, snapshot=snapshot, registration=registration)


def simulate(profiles, fit, hosts, rest):
    if fit not in preview.fits():
        raise ValueError("Select an installed material fit.")
    if not 1 <= len(profiles) <= 8 or not hosts or any(h not in (*HOSTS, None) for h in hosts):
        raise ValueError("Choose Local, Kole or Gulam for up to eight motions.")
    paths = [table(p).tolist() for p in profiles]
    result = twin_compute.compute(
        hosts, "path_rollout", dict(simulation_fit=fit, rest_bends=rest.get("bends")),
        {}, 1, lambda _: None, paths=paths, free_space=True,
    )
    frames = []
    for trace, path in zip(result["traces"], paths, strict=True):
        xyz = unpack(trace)["xyz"]
        if xyz.shape != (len(path), len(LENGTHS), 3) or not np.isfinite(xyz).all():
            raise RuntimeError("Incomplete arm preview.")
        frames.append(xyz.astype(float).round(2).tolist())
    return dict(frames=frames, workers=result["device_rows"], seconds=result["seconds"])
