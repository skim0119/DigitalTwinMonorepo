"""Q1 Pro side-print plate. A single printable arm with empty tendon guides."""

from datetime import date
import json
import re
import subprocess
import sys
import uuid
import zipfile
import numpy as np
import trimesh as tm
from direct_stack import OUT
from spiral_stack import guide, SLOPE
from s13_print import NAME, FOLDER, sample

TEMPLATE = OUT.parent / "original/cycle/Ta/disk/R5KS/SpiRob-L1-L3-KS.3mf"
QIDI = "/Applications/QIDIStudio.app/Contents/MacOS/QIDIStudio"
DIAGONAL = np.pi / 4


def pack(
    folder,
    cells,
    name,
    roll=30,
    changes=None,
    *,
    guide_sets=None,
    slope=SLOPE,
    extra_support=None,
):
    folder.mkdir(exist_ok=True, parents=True)
    m = tm.load(OUT / (name + ".stl"))
    assert m.is_volume and m.euler_number == 2 - 12 * (
        len(cells) if guide_sets is None else guide_sets
    )
    rot = tm.transformations.rotation_matrix
    R = (
        rot(DIAGONAL, [0, 0, 1])
        @ rot(np.pi / 2 - np.arctan(slope), [0, 1, 0])
        @ rot(np.deg2rad(roll), [0, 0, 1])
    )
    # Paint external underside faces only. Limit the strip to the space
    # between the two lowest guide paths, including in the gaps at each joint.
    mid = m.triangles_center
    lateral = mid @ (np.array([-np.sin(DIAGONAL), np.cos(DIAGONAL), 0]) @ R[:3, :3])
    g, r = guide(mid[:, 2])
    below = (mid[:, :2] @ R[2, :2]) < 0
    downward = m.face_normals @ R[2, :3] < -0.78
    paint = below & downward & (abs(lateral) < 0.5 * g - r - 1.0)
    if extra_support is not None:
        paint |= extra_support(mid, m.face_normals, R)
    m.apply_transform(R)
    shift = np.r_[np.array([122.5, 120]) - m.bounds.mean(0)[:2], -m.bounds[0, 2]]
    R[:3, 3] = shift
    np.save(folder / "pose.npy", R)
    print("Bed bounds", m.bounds + shift, flush=True)
    assert (m.bounds[0, :2] + shift[:2] > 5).all() and (
        m.bounds[1, :2] + shift[:2] < 235
    ).all()
    file = "3D/Objects/object_1.model"
    with (
        zipfile.ZipFile(TEMPLATE) as ref,
        zipfile.ZipFile(
            folder / (name + ".3mf"), "w", zipfile.ZIP_DEFLATED, compresslevel=2
        ) as out,
    ):
        for key in [
            "[Content_Types].xml",
            "Metadata/filament_sequence.json",
            "Metadata/slice_info.config",
            "_rels/.rels",
        ]:
            out.writestr(key, ref.read(key))
        rel = "3D/_rels/3dmodel.model.rels"
        out.writestr(
            rel,
            b"\n".join(
                line for line in ref.read(rel).splitlines() if b"object_2" not in line
            ),
        )
        header = ref.read(file).decode().split("<resources>")[0]
        root = (
            ref.read("3D/3dmodel.model").decode().split("<resources>")[0]
            + f'<resources><object id="2" p:UUID="{uuid.uuid4()}" type="model"><components>'
        )
        root = re.sub(r'(?<=Date">)\d{4}-\d{2}-\d{2}', date.today().isoformat(), root)
        config = '<?xml version="1.0" encoding="UTF-8"?><config><object id="2"><metadata key="name" value="SpiRob S13P open"/><metadata key="extruder" value="1"/>'
        if name != NAME:
            config = config.replace("SpiRob S13P open", name.replace("-", " "))
        with out.open(file, "w") as f:
            f.write((header + "<resources>").encode())
            for mesh, idx, typ, label in [
                (m, 1, "normal_part", "Arm only - open guides"),
            ]:
                root += f'<component p:path="/{file}" objectid="{idx}" p:UUID="{uuid.uuid4()}" transform="1 0 0 0 1 0 0 0 1 0 0 0"/>'
                config += f'<part id="{idx}" subtype="{typ}"><metadata key="name" value="{label}"/><metadata key="matrix" value="1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1"/><mesh_stat face_count="{len(mesh.faces)}" edges_fixed="0" degenerate_facets="0" facets_removed="0" facets_reversed="0" backwards_edges="0"/></part>'
                f.write(
                    f'<object id="{idx}" p:UUID="{uuid.uuid4()}" type="model"><mesh><vertices>'.encode()
                )
                for arr, fmt, end in [
                    (
                        mesh.vertices,
                        '<vertex x="%.7f" y="%.7f" z="%.7f"/>',
                        "</vertices><triangles>",
                    ),
                    (
                        mesh.faces,
                        '<triangle v1="%d" v2="%d" v3="%d"/>',
                        "</triangles></mesh></object>",
                    ),
                ]:
                    for i in range(0, len(arr), 20000):
                        block = arr[i : i + 20000]
                        if arr is mesh.faces:
                            lines = [fmt % tuple(row) for row in block]
                            for j in np.flatnonzero(paint[i : i + len(block)]):
                                lines[j] = lines[j][:-2] + ' paint_supports="4"/>'
                        else:
                            lines = [fmt % tuple(row) for row in block]
                        f.write(("\n".join(lines) + "\n").encode())
                    f.write(end.encode())
            f.write(b"</resources></model>")
        transform = " ".join(map(str, shift))
        root += f'</components></object></resources><build p:UUID="{uuid.uuid4()}"><item objectid="2" p:UUID="{uuid.uuid4()}" transform="1 0 0 0 1 0 0 0 1 {transform}" printable="1"/></build></model>'
        config += '</object><plate><metadata key="plater_id" value="1"/><metadata key="plater_name" value="S13P"/><metadata key="locked" value="false"/><metadata key="filament_map_mode" value="Auto For Flush"/></plate><assemble/></config>'
        out.writestr("3D/3dmodel.model", root)
        out.writestr("Metadata/model_settings.config", config)
        key = "Metadata/project_settings.config"
        settings = json.loads(ref.read(key))
        # QIDI Studio 02.07.02.73 includes both Q1 Pro profiles. The generic
        # one shares the HF process defaults but has its own material density.
        assert settings["filament_ids"] == ["QFU01"]
        settings.update(
            filament_ids=["QFU91"],
            filament_vendor=["Generic"],
            filament_settings_id=["Generic TPU 95A @Qidi Q1 Pro 0.4 nozzle"],
            filament_density=["1.21"],
        )
        settings.pop("impact_strength_z", None)
        edits = dict(
            wall_loops="3",
            seam_gap="0%",
            enable_arc_fitting="0",
            sparse_infill_density="100%",
            wall_generator="arachne",
            layer_height="0.12",
            support_top_z_distance="0.24",
            support_bottom_z_distance="0.24",
            support_type="normal(manual)",
            support_threshold_angle="35",
            support_object_xy_distance="0.34",
            bridge_speed="12",
            brim_width="5",
        )
        edits.update(changes or {})
        settings.update(edits)
        modified = settings["different_settings_to_system"]
        modified[0] = ";".join(sorted(set(modified[0].split(";")) | edits.keys()))
        out.writestr(key, json.dumps(settings, indent=2))


def slice_plate(folder, name):
    cmd = [
        QIDI,
        "--orient",
        "0",
        "--arrange",
        "0",
        "--slice",
        "0",
        "--outputdir",
        str(folder),
        name + ".3mf",
    ]
    with (folder / "slice.log").open("w") as f:
        subprocess.run(cmd, cwd=folder, stdout=f, stderr=subprocess.STDOUT, check=True)


if __name__ == "__main__":
    folder = FOLDER / sys.argv[1]
    cells, name = sample()
    if "--slice" in sys.argv:
        slice_plate(folder, name)
    else:
        pack(folder, cells, name)
