"""Static views of the arm CAD mesh in straight and prescribed hinge poses."""

import subprocess
import sys
import numpy as np
import trimesh
from direct_stack import ANGLE, LENGTH, OUT, guide
from direct_check import CORD

SPIRAL = "--spiral" in sys.argv
CONES = SPIRAL or "--cone" in sys.argv
if SPIRAL:
    from spiral_stack import (
        DRUMS,
        EDGES,
        NAME,
        DISTAL,
        PROXIMAL,
        guide_overlap,
        opening,
    )
elif CONES:
    from cone_stack import DRUMS, EDGES, NAME, HALF, opening

    DISTAL = PROXIMAL = HALF
else:
    from flange_stack import DRUMS, EDGES, NAME

FOLDER = OUT.parent / NAME.split("-")[-1].lower()
FOLDER.mkdir(exist_ok=True)
FACES = np.array([[c.station - c.half, c.station + c.half] for c in DRUMS])


def pose(vertices, angle, smooth=False):
    x, y, z = vertices.T
    axis = np.exp(1j * angle * np.arange(len(DRUMS)))
    path = np.r_[0, np.cumsum(axis * np.diff(EDGES))]
    i = np.searchsorted(EDGES[1:-1], z)
    p = path[i] + axis[i] * (z - EDGES[i] + 1j * x)
    if smooth and angle:
        # Round the centerline only within the hollow neck for illustration.
        # The two straight tangents meet at the nominal pivot.
        for j, pivot in enumerate(EDGES[1:-1]):
            width = 0.82 * (pivot - FACES[j, 1] + (DRUMS[j].drop if SPIRAL else 0))
            mask = (abs(z - pivot) < width) & (
                np.hypot(x, y) < min(DRUMS[j].hub, DRUMS[j + 1].hub)
            )
            t = (1 + (z[mask] - pivot) / width) / 2
            a, b = axis[j : j + 2]
            tangent = (1 - t) * a + t * b
            p[mask] = (
                path[j + 1]
                + width * (t * t * b - (1 - t) ** 2 * a)
                + 1j * x[mask] * tangent / abs(tangent)
            )
    return np.c_[p.real, p.imag, y]


def write_mesh(mesh, colors, angle, name):
    with (FOLDER / (name + ".inc")).open("w") as f:
        f.write("mesh2{vertex_vectors{" + str(len(mesh.vertices)) + ",\n")
        np.savetxt(f, pose(mesh.vertices, angle, True), fmt="<%.6f,%.6f,%.6f>,")
        f.write(
            "} texture_list {4, texture{R},texture{M},texture{J},texture{S}} face_indices{"
            + str(len(mesh.faces))
            + ",\n"
        )
        np.savetxt(f, np.c_[mesh.faces, colors], fmt="<%d,%d,%d>,%d,")
        f.write("} inside_vector <.179,1,.087> }")


def vector(v):
    return "<%.6f,%.6f,%.6f>" % tuple(v)


def cable(a, angle):
    z = np.r_[-4, FACES.ravel(), LENGTH]
    if CONES:
        for side, start in ((-1, 2), (1, 3)):
            p = EDGES[1:-1]
            t = np.tan(PROXIMAL if side > 0 else DISTAL)
            z[start:-2:2] = p + side * t * opening(p, side)
    r = guide(z)[0]
    if CONES and a == 0 and angle == ANGLE:
        # Use a common point inside both guide openings where the cones close.
        # Return to the guide center 1.5 mm inside each bore.
        p = EDGES[1:-1]
        z[2:-2:2] -= 1.5
        z[3:-2:2] += 1.5
        r_seam = guide(p)[0]
        if SPIRAL:
            r_seam = np.mean(guide_overlap(p), axis=0) * np.cos(DISTAL)
        z = np.sort(np.r_[z, p - np.tan(DISTAL) * r_seam])
        r = guide(z)[0]
        r[3:-2:3] = r_seam
    return pose(np.c_[r * np.cos(a), r * np.sin(a), z], angle)


def render(name, angle, target, eye, width, w, h, cut=False):
    with (FOLDER / (name + ".pov")).open("w") as f:
        f.write("""#version 3.7;
global_settings {assumed_gamma 1.0}
background{color rgb 1}
#declare R=texture{pigment{rgb <.045,.155,.256>}finish{ambient .25 diffuse .78 specular .31 roughness .04}}
#declare S=texture{pigment{rgb <.10,.34,.47>}finish{ambient .37 diffuse .80 specular .27}}
#declare M=texture{pigment{rgb <.032,.56,.44>}finish{ambient .28 diffuse .82 specular .22}}
#declare J=texture{pigment{rgb <.25,.45,.54>}finish{ambient .29 diffuse .75 specular .18}}
#declare T=texture{pigment{rgb <1,.32,.018>}finish{ambient .35 diffuse .81 specular .22}}
light_source{<-155,255,-185> rgb 1.14 area_light x*60,z*65,3,3 adaptive 1}
light_source{<80,-30,-150> rgb .41 shadowless}
light_source{<120,100,180> rgb .72}
""")
        f.write(
            f"camera{{orthographic location {vector(np.add(target, eye))} right x*{width} up y*{width * h / w} look_at {vector(target)}}}\n"
        )
        if cut:
            f.write("intersection{\n")
        f.write('#include "' + ("curl" if angle else "straight") + '.inc"\n')
        if cut:
            f.write(
                "box{<-1,-23,0>,<270,23,21> texture{pigment{rgb <.21,.38,.46>}finish{ambient .35 diffuse .7}}} }\n"
            )
        for a in np.arange(6) * np.pi / 3:
            if cut and np.sin(a) < -0.01:
                continue
            pts = cable(a, angle)
            for p, q in zip(pts, pts[1:]):
                f.write(f"cylinder{{{vector(p)},{vector(q)},{CORD} texture{{T}}}}\n")
                f.write(f"sphere{{{vector(q)},{CORD} texture{{T}}}}\n")
    subprocess.run(
        [
            "povray",
            f"+I{name}.pov",
            f"+O{name}.png",
            f"+W{w}",
            f"+H{h}",
            "+A0.13",
            "-D",
            "+WT6",
        ],
        cwd=FOLDER,
        check=True,
    )


def main():
    mesh = trimesh.load(OUT / (NAME + ".stl"))
    x, y, z = mesh.triangles_center.T
    r = np.hypot(x, y)
    idx = np.searchsorted(EDGES[1:-1], z)
    colors = np.where(
        r > np.array([c.cavity for c in DRUMS])[idx] - 0.01,
        0,
        np.where(r > np.array([c.hub for c in DRUMS])[idx] + 0.005, 1, 2),
    )
    if CONES:
        base = (idx > 0) & (abs(z - EDGES[idx] - r * np.tan(PROXIMAL)) < 0.016)
        tip = (idx < len(DRUMS) - 1) & (
            abs(EDGES[idx + 1] - z - r * np.tan(DISTAL)) < 0.016
        )
        colors[(colors == 0) & (base | tip)] = 3
    write_mesh(mesh, colors, 0, "straight")
    render("straight", 0, [131, 0, 0], [-54, 20, -220], 281, 2810, 490)
    write_mesh(mesh, colors, ANGLE, "curl")
    if SPIRAL:
        render("curl", ANGLE, [25, 47, 0], [-9, 9, -230], 119, 1428, 1716)
    else:
        render("curl", ANGLE, [44, 46, 0], [-16, 14, -220], 108, 1296, 1656)
    render("section", 0, [34, 0, 0], [-26, 27, -190], 83, 1660, 840, True)


if __name__ == "__main__":
    main()
