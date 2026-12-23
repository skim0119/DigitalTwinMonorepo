"""Fixed target in the twin base frame, mm and extrinsic XYZ degrees."""

from pathlib import Path
import json
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "numeric-rigidlink"))
from environment import Asset, load_scene, scene_data  # noqa: E402


def sample(seed):
    # Sample from a sector where the distal links can approach underneath.
    yaw, tilt, reach, z, offset, radius, length = (
        np.random.default_rng(seed)
        .uniform([30, 14, 56, -90, -18, 15, 115], [77, 30, 75, -70, 18, 22, 151])
        .tolist()
    )
    c, s = np.cos(np.radians(yaw)), np.sin(np.radians(yaw))
    return Asset(
        "cylinder",
        "Cylinder",
        position_mm=np.round(
            [reach * c + offset * s, reach * s - offset * c, z], 2
        ).tolist(),
        rotation_deg=[round(90 - tilt, 2), 0, round(yaw, 2)],
        radius_mm=round(radius, 2),
        height_mm=round(length, 2),
    )


def read_target(path):
    objects = load_scene(Path(path).read_bytes())
    if len(objects) != 1 or objects[0].kind != "Cylinder" or not objects[0].contact:
        raise ValueError("Use one fixed cylinder with contact enabled")
    return objects[0]


def axis(target):
    return target.rotation.apply([0.0, 0.0, 1.0])


if __name__ == "__main__":
    print(json.dumps(scene_data([sample(int(sys.argv[1]))]), indent=2))
