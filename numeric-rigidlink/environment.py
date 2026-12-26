"""Portable, fixed environment geometry for the twin. User dimensions are in mm."""
import base64
from dataclasses import asdict, dataclass
from functools import lru_cache
import io
import json
import re

import numpy as np
from scipy.spatial.transform import Rotation
import trimesh

from scene import SceneObject

MAX_FILE = 8 * 1024**2
MAX_SCENE = 24 * 1024**2
MAX_OBJECTS = 32
KINDS = ("Box", "Sphere", "Cylinder", "Capsule")
PROXIES = ("Bounding box", "Convex hull")


def _vector(value, low, high):
    if not isinstance(value, (tuple, list)) or len(value) != 3 or not all(
        type(v) in (int, float) and low <= v <= high for v in value
    ):
        raise ValueError(f"Expected three numbers between {low} and {high}")
    return tuple(map(float, value))


@lru_cache(maxsize=4)
def _read_mesh(kind, payload):
    if not isinstance(payload, str) or len(payload) > 4 * ((MAX_FILE + 2) // 3):
        raise ValueError("Expected a mesh of at most 8 MiB")
    raw = base64.b64decode(payload, validate=True)
    if len(raw) > MAX_FILE:
        raise ValueError("Mesh exceeds 8 MiB")
    # Parse only geometry from memory. Never resolve paths, textures or materials.
    try:
        mesh = trimesh.load_mesh(io.BytesIO(raw), file_type=kind.lower(),
                                 skip_materials=True, process=False)
    except Exception as exc:
        raise ValueError("Could not read mesh geometry") from exc
    if (not isinstance(mesh, trimesh.Trimesh) or not 0 < len(mesh.faces) <= 100_000
            or not 0 < len(mesh.vertices) <= 300_000
            or not np.isfinite(mesh.vertices).all() or mesh.faces.min() < 0
            or mesh.faces.max() >= len(mesh.vertices) or np.count_nonzero(mesh.extents) < 2):
        raise ValueError("Expected finite mesh geometry with 1–100,000 triangles")
    mesh.apply_translation(-mesh.bounds.mean(axis=0))
    return mesh


@dataclass(frozen=True)
class Asset:
    name: str
    kind: str
    position_mm: tuple = (55., 0., -180.)
    rotation_deg: tuple = (0., 0., 0.)
    size_mm: tuple = (30., 60., 60.)
    radius_mm: float = 15.
    height_mm: float = 100.
    visible: bool = True
    contact: bool = True
    friction: float = 0.4
    mesh_base64: str = ""
    mm_per_unit: float = 1.
    proxy: str = PROXIES[0]

    @classmethod
    def upload(cls, name, filename, content):
        kind = filename.rsplit(".", 1)[-1].upper()
        if kind not in ("STL", "OBJ") or len(content) > MAX_FILE:
            raise ValueError("Choose an STL or OBJ up to 8 MiB")
        return cls(name, kind, contact=False, mesh_base64=base64.b64encode(content).decode())

    def __post_init__(self):
        if not isinstance(self.name, str) or not re.fullmatch(r"[a-zA-Z0-9 _-]{1,48}", self.name):
            raise ValueError("Use a short object name with letters, digits, spaces, _ or -")
        if self.kind not in (*KINDS, "STL", "OBJ") or self.proxy not in PROXIES:
            raise ValueError("Unsupported object or collision approximation")
        if type(self.visible) is not bool or type(self.contact) is not bool:
            raise ValueError("Visible and contact must be booleans")
        for key, lo, hi in (("radius_mm", .1, 5000), ("height_mm", .1, 10000),
                            ("friction", 0, 5), ("mm_per_unit", .0001, 10000)):
            v = getattr(self, key)
            if type(v) not in (float, int) or not lo <= v <= hi:
                raise ValueError(f"{key} must be between {lo} and {hi}")
        for key, low, high in (("position_mm", -10000, 10000),
                               ("rotation_deg", -36000, 36000), ("size_mm", .1, 10000)):
            object.__setattr__(self, key, _vector(getattr(self, key), low, high))
        if self.kind in KINDS:
            if self.mesh_base64 != "":
                raise ValueError("Unexpected mesh data on primitive")
        else:
            extent = _read_mesh(self.kind, self.mesh_base64).extents * self.mm_per_unit
            if not .001 <= extent.max() <= 10000:
                raise ValueError("Mesh size outside 0.001–10,000 mm. Check units.")
            if self.contact:
                self.geometry(collider=True)

    @property
    def position(self):
        return np.array(self.position_mm) * .001

    @property
    def rotation(self):
        return Rotation.from_euler("xyz", self.rotation_deg, degrees=True)

    def geometry(self, collider=False):
        return _geometry(self.kind, self.size_mm, self.radius_mm, self.height_mm,
                         self.mesh_base64, self.mm_per_unit, self.proxy if collider else None)

    def install(self, builder):
        import newton
        import warp as wp

        common = dict(body=-1, label=self.name,
                      xform=wp.transform(wp.vec3(*self.position), wp.quat(*self.rotation.as_quat())),
                      cfg=newton.ModelBuilder.ShapeConfig(mu=self.friction, is_visible=False))
        if self.kind == "Sphere":
            return builder.add_shape_sphere(radius=self.radius_mm * .001, **common)
        if self.kind in ("Cylinder", "Capsule"):
            add = builder.add_shape_cylinder if self.kind == "Cylinder" else builder.add_shape_capsule
            return add(radius=self.radius_mm * .001, half_height=self.height_mm * .0005, **common)
        geometry = self.geometry(collider=True)
        if self.kind == "Box" or self.proxy == "Bounding box":
            x, y, z = geometry.extents / 2
            return builder.add_shape_box(hx=x, hy=y, hz=z, **common)
        mesh = newton.Mesh(np.asarray(geometry.vertices, np.float32),
                           np.asarray(geometry.faces, np.int32).ravel(), compute_inertia=False)
        return builder.add_shape_convex_hull(mesh=mesh, **common)


@lru_cache(maxsize=32)
def _geometry(kind, size, radius, height, payload, scale, proxy):
    if kind == "Box":
        return trimesh.creation.box(extents=np.array(size) * .001)
    if kind == "Sphere":
        return trimesh.creation.icosphere(radius=radius * .001)
    if kind == "Cylinder":
        return trimesh.creation.cylinder(radius=radius * .001, height=height * .001)
    if kind == "Capsule":
        return trimesh.creation.capsule(radius=radius * .001, height=height * .001)
    mesh = _read_mesh(kind, payload).copy().apply_scale(scale * .001)
    if proxy == "Bounding box":
        return trimesh.creation.box(extents=np.maximum(mesh.extents, .0001))
    if proxy == "Convex hull":
        try:
            hull = mesh.convex_hull
        except Exception as exc:
            raise ValueError("Cannot build a solid hull. Select Bounding box.") from exc
        if not hull.is_volume:
            raise ValueError("Hull has no volume. Select Bounding box.")
        return hull
    return mesh


def colliders(assets):
    return tuple(SceneObject(a.name, a.install, a) for a in assets if a.contact)


def scene_data(assets):
    return {"version": 1, "objects": [asdict(a) for a in assets]}


def check_scene(assets):
    if len(assets) > MAX_OBJECTS or sum(len(a.mesh_base64) for a in assets) > MAX_SCENE - 65536:
        raise ValueError("Scene limit is 32 objects and 24 MiB including encoded meshes")
    if len({a.name for a in assets}) != len(assets):
        raise ValueError("Object names must be unique")
    return tuple(assets)


def load_scene(content):
    if len(content) > MAX_SCENE:
        raise ValueError("Scene exceeds 24 MiB")
    try:
        data = json.loads(content)
        if (not isinstance(data, dict) or data.get("version") != 1
                or not isinstance(data.get("objects"), list) or len(data["objects"]) > MAX_OBJECTS):
            raise ValueError("Expected a version 1 scene with up to 32 objects")
        return check_scene([Asset(**item) for item in data["objects"]])
    except (TypeError, RecursionError, OverflowError) as exc:
        raise ValueError("Invalid scene fields") from exc
