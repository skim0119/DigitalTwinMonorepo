"""Render the assembled D20 surface and two detail views using POV-Ray."""

import subprocess
import sys
import numpy as np
from direct_stack import CELLS, OUT, guide
import trimesh as tm

tapered = "--taper" in sys.argv
m = tm.load(OUT / ("SpiRob-D20T.stl" if tapered else "SpiRob-D20.stl"))
if tapered:
    OUT = OUT.parent / "d20t"
    OUT.mkdir(exist_ok=True)
m.apply_transform([[0, 0, 1, 0], [0, 1, 0, 0], [-1, 0, 0, 0], [0, 0, 0, 1]])
x, y, z = m.triangles_center.T
r = np.hypot(y, z)
idx = np.searchsorted(
    [(a.station + b.station) / 2 for a, b in zip(CELLS, CELLS[1:])], x
)
kind = np.where(
    r > np.array([c.cavity for c in CELLS])[idx] - 0.01,
    0,
    np.where(r > np.array([c.hub for c in CELLS])[idx] + 0.005, 1, 2),
)


def mesh(m, kind, fn):
    with open(OUT / fn, "w") as f:
        f.write("mesh2{vertex_vectors{" + str(len(m.vertices)) + ",\n")
        np.savetxt(f, m.vertices, fmt="<%.6f,%.6f,%.6f>,")
        f.write(
            "} texture_list {3, texture{R},texture{M},texture{J}} face_indices{"
            + str(len(m.faces))
            + ",\n"
        )
        np.savetxt(f, np.c_[m.faces, kind], fmt="<%d,%d,%d>,%d,")
        f.write("} inside_vector <.179,1,.087> }")


mesh(m, kind, "assembly.inc")


def cable(a, t):
    v = guide(t)[0]
    return f"<{t},{v * np.sin(a)},{-v * np.cos(a)}>"


def scene(name, center, width, height, cut=False):
    with open(OUT / (name + ".pov"), "w") as f:
        f.write("""#version 3.7;
global_settings {assumed_gamma 1.0}
background{color rgb <.948,.964,.976>}
#declare R=texture{pigment{rgb <.037,.121,.19>}finish{ambient .3 diffuse .75 specular .24 roughness .035}}
#declare M=texture{pigment{rgb <.042,.57,.46>}finish{ambient .32 diffuse .8 specular .18}}
#declare J=texture{pigment{rgb <.27,.46,.52>}finish{ambient .27 diffuse .75 specular .15}}
#declare T=texture{pigment{rgb <1,.39,.035>}finish{ambient .35 diffuse .78 specular .22}}
light_source{<-125,210,-170> rgb 1.18 area_light x*58,z*60,3,3 adaptive 1}
light_source{<80,-30,-150> rgb .38 shadowless}
light_source{<120,100,180> rgb .72}
""")
        f.write(
            f"camera{{orthographic location <{center - 60},{18 if name == 'straight' else 43},-195> right x*{width} up y*{height} look_at <{center},0,0>}}\n"
        )
        if cut:
            f.write("intersection{\n")
        f.write('#include "assembly.inc"\n')
        if cut:
            f.write(
                "box{<-1,-23,0>,<270,23,21> texture{pigment{rgb <.19,.34,.43>}finish{ambient .35 diffuse .7}}} }\n"
            )
        for a in np.arange(6) * np.pi / 3:
            if cut and np.cos(a) > 0:
                continue
            f.write(f"cylinder{{{cable(a, -5)},{cable(a, 268.2)},.39 texture{{T}}}}\n")


scene("straight", 132, 281, 54)
scene("detail", 26, 69, 41, True)
scene("outside", 35, 69, 41)
for name in ["straight", "detail", "outside"]:
    width, height = (2248, 432) if name == "straight" else (1104, 656)
    subprocess.run(
        [
            "povray",
            f"+I{name}.pov",
            f"+O{name}.png",
            f"+W{width}",
            f"+H{height}",
            "+A0.15",
            "-D",
            "+WT6",
        ],
        cwd=OUT,
        check=True,
    )
