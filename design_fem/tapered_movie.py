"""Sectioned 3D heat maps from dynamic FEM displacements and element stresses."""

import ctypes as ct
import subprocess
import sys
from PIL import Image, ImageDraw, ImageFont
from matplotlib.colors import LinearSegmentedColormap
from tapered_results import positions
from tapered_mesh import OUT
from bend_transient import axial, centers, L
import numpy as np

lib = ct.CDLL(str(OUT / "thermal.dylib"))
lib.paint.restype = None
cmap = LinearSegmentedColormap.from_list(
    "vm",
    [
        "#172955",
        "#23579a",
        "#008ba2",
        "#26bd9b",
        "#bee157",
        "#ffe049",
        "#ff8f28",
        "#e13625",
        "#9b082d",
    ],
    N=2801,
)
colors = np.ascontiguousarray(cmap(np.linspace(0, 1, 2801))[:, :3] * 255, np.uint8)
ink = "#17314b"
muted = "#45627c"
bg = "#f4f7fa"


def font(s, b=False):
    return ImageFont.truetype(
        "/System/Library/Fonts/Supplemental/Arial" + (" Bold" if b else "") + ".ttf", s
    )


def text(d, xy, msg, s=22, c=ink, b=False, anchor="la"):
    d.text(xy, msg, fill=c, font=font(s, b), anchor=anchor)


def ptr(v):
    assert v.flags.c_contiguous
    return ct.c_void_p(v.ctypes.data)


bend = sys.argv[1] == "bend"
tag = "bend" if bend else "extend"
data = np.load(OUT / ("bend-0.4.npz" if bend else "pressure-0.4-0.00125.npz"))
X, T, loop, vm = [data[k] for k in ["X", "T", "loop", "vm"]]
n = T.max() + 1
X = X[:n]
loop = loop[::2]
pairs = {
    tuple(sorted((a, b))): i for i, t in enumerate(T) for a, b in zip(t, np.roll(t, 1))
}
element = [pairs[tuple(sorted(e))] for e in zip(loop, np.roll(loop, -1))]
if bend:
    times, load, qs, shape, shear = [
        data[k] for k in ["time", "tension", "q", "shape", "shear"]
    ]
    response = np.rad2deg(qs.sum(1))
    shape = shape[:, :n]
    U = np.einsum("ink,tk->tin", shape, qs)
else:
    times, load, response = data["stats"][:, :3].T
    U = data["U"][:, :n]
    shear = vm
peak = response.argmax()
count = 32
t = np.linspace(0, -np.pi, count + 1)[:, None]
co, si = np.cos(t), np.sin(t)
idx = np.arange((count + 1) * len(loop)).reshape(count + 1, -1) + 2 * n
a = idx[:-1]
b = idx[1:]
side = np.stack(
    [a, b, np.roll(a, -1, 1), b, np.roll(b, -1, 1), np.roll(a, -1, 1)], axis=-1
)
faces = np.ascontiguousarray(np.vstack([T, T + n, side.reshape(-1, 3)]), "i")


def recover(i):
    if bend:
        cross = positions(X, qs[i], U[i])
        # The out-of-plane motion uses the sine component of the first harmonic.
        angles = np.interp(X[loop, 1], np.r_[0, centers], np.r_[0, L @ qs[i]])
        normal = np.stack([-np.sin(angles), np.cos(angles)], 1)
        extra = U[i, 0, loop] + U[i, 2, loop]
    else:
        r, z = (X + U[i]).T
        cross = np.stack([np.c_[z, -r], np.c_[z, r]])
        extra = np.zeros(len(loop))
        normal = np.zeros((len(loop), 2))
    mid = cross[:, loop].mean(0)
    arm = (cross[1, loop] - cross[0, loop]) / 2
    outer = mid + co[:, :, None] * arm - (si**2 * extra)[:, :, None] * normal
    depth = si * (np.linalg.norm(arm, axis=1) + co * extra)
    vertices = np.vstack(
        [
            np.c_[cross.reshape(-1, 2), np.zeros(2 * n)],
            np.c_[outer.reshape(-1, 2), depth.ravel()],
        ]
    )
    angle = (t[1:] + t[:-1]) / 2
    val = np.hypot(vm[i, element] * np.cos(angle), shear[i, element] * np.sin(angle))
    stresses = np.ascontiguousarray(np.r_[vm[i], vm[i], np.repeat(val.ravel(), 2)], "f")
    return vertices, stresses


def view(vertices, stress, w, h, scale, xc, yc, tilt=0.18, rot=0):
    x, y, z = vertices.T
    x, y = (
        (x - xc) * np.cos(rot) + (y - yc) * np.sin(rot),
        (y - yc) * np.cos(rot) - (x - xc) * np.sin(rot),
    )
    a, b = np.cos(tilt), np.sin(tilt)
    points = np.ascontiguousarray(
        np.c_[w / 2 + (a * x + b * z) * scale, h / 2 - y * scale, a * z - b * x], "f"
    )
    pix = np.full((h, w, 3), 255, dtype=np.uint8)
    lib.paint(
        w, h, len(T) * 2, len(faces), *map(ptr, [faces, points, stress, colors, pix])
    )
    return Image.fromarray(pix)


def frame(i):
    im = Image.new("RGB", (1600, 960), bg)
    d = ImageDraw.Draw(im)
    title = "Unpressurized tendon bend" if bend else "Straight pneumatic extension"
    text(d, (48, 30), "D20T    /    " + title, 36, ink, True)
    text(d, (1550, 32), f"{times[i]:.3f} s", 34, ink, True, "ra")
    msg = (
        f"Tendon   {load[i]:.3f} N      •      Total turn   {response[i]:.1f}°"
        if bend
        else f"Pressure   {load[i]:.2f} psi      •      Tip travel   {response[i]:.1f} mm"
    )
    text(d, (50, 89), msg, 25, muted)
    text(d, (1550, 89), "Simulated     /     3D cutaway", 23, muted, False, "ra")
    v, s = recover(i)
    if bend:
        x, y = v[: 2 * n, :2].T
        sc = min(918 / np.ptp(x), 377 / np.ptp(y))
        center = (x.max() + x.min()) / 2, (y.max() + y.min()) / 2
    else:
        sc, center = 4.32, (167, 0)
    if bend:
        im.paste(
            view(v, s, 1910, 816, sc * 2, *center).resize(
                (955, 408), Image.Resampling.LANCZOS
            ),
            (50, 137),
        )
        # Follow the outer flank of drum 7 where the curling tip arrives.
        angle = (L @ qs[i])[6]
        target = axial(qs[i], centers)[6] + 13 * np.array(
            [-np.sin(angle), np.cos(angle)]
        )
        im.paste(
            view(v, s, 1040, 720, 23, *target, tilt=0.08).resize(
                (520, 360), Image.Resampling.LANCZOS
            ),
            (1030, 185),
        )
        text(d, (1031, 146), "Drum 7    /    Tip approach", 21, ink, True)
    else:
        im.paste(
            view(v, s, 3000, 816, sc * 2, *center).resize(
                (1500, 408), Image.Resampling.LANCZOS
            ),
            (50, 137),
        )
    if bend:
        pos = axial(qs[i], centers)[-2]
        angle = (L @ qs[i])[-2]
        zoom = "Tip detail    /    Drums 18–20"
        sz = 18
    else:
        near = (X[:, 1] > 10) & (X[:, 1] < 14) & (X[:, 0] > 15)
        pos = (np.mean((X + U[i])[near, 1]), 0)
        angle = 0.0
        zoom = "Base detail    /    First diaphragm pair"
        sz = 7.65
    im.paste(
        view(v, s, 1160, 600, sz * 2, *pos, tilt=0.13, rot=angle).resize(
            (580, 300), Image.Resampling.LANCZOS
        ),
        (50, 590),
    )
    text(d, (50, 554), zoom, 21, ink, True)
    text(d, (680, 556), "Total turn (°)" if bend else "Tip travel (mm)", 21, ink, True)
    ymax = 360 if bend else 70
    for y in np.linspace(0, ymax, 5 if bend else 3):
        py = 827 - 202 * y / ymax
        d.line((740, py, 1130, py), "#cad6e1", 2)
        text(d, (725, py), f"{y:.0f}", 18, muted, False, "rm")
    points = np.c_[740 + 390 * times / times[-1], 827 - response * 202 / ymax]
    d.line(list(map(tuple, points)), "#adbecb", 4)
    d.line(list(map(tuple, points[: i + 1])), "#136999", 5)
    px, py = points[i]
    d.ellipse((px - 7, py - 7, px + 7, py + 7), fill=ink)
    text(d, (740, 850), "0 s", 18, muted)
    text(d, (1130, 850), f"{times[-1]:.2f} s", 18, muted, False, "ra")
    text(d, (1200, 556), "von Mises stress (MPa)", 21, ink, True)
    bar = Image.fromarray(np.repeat(colors[::-1, None], 32, axis=1)).resize((32, 252))
    im.paste(bar, (1202, 615))
    for value in [0, 0.7, 1.4, 2.1, 2.8]:
        text(d, (1248, 866 - 90 * value), f"{value:.1f}", 18, muted, False, "lm")
    text(d, (1330, 645), "Peak element", 21, muted)
    text(d, (1330, 681), f"{s.max():.2f} MPa", 32, ink, True)
    text(d, (1330, 748), "0 psi" if bend else "Free tip", 22, muted)
    text(
        d,
        (1330, 785),
        "First contact"
        if bend and i == peak
        else (
            "Tendon ramp"
            if bend
            else (
                "Inflating"
                if i < 25
                else "Holding"
                if i <= 47
                else "Venting"
                if i < 72
                else "Relaxing"
            )
        ),
        22,
        ink,
        True,
    )
    text(
        d,
        (50, 914),
        "Reduced harmonic FEM   •   Circumferentially averaged walls   •   No guide holes   •   Playback slowed"
        if bend
        else "Nonlinear axisymmetric FEM   •   Circumferentially averaged walls   •   No guide holes   •   Playback slowed",
        21,
        muted,
    )
    return im


np.savetxt(
    OUT / (tag + ".csv"),
    np.c_[times, load, response, vm.max(1)],
    delimiter=",",
    header="time_s,"
    + ("tension_N,turn_deg" if bend else "psi,extension_mm")
    + ",peak_meridian_element_MPa",
    comments="",
)
frame(int(vm.max(1).argmax())).save(OUT / (tag + "-stress.png"))
frame(peak).save(OUT / (tag + ".png"))
if "movie" in sys.argv:
    proc = subprocess.Popen(
        [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            "1600x960",
            "-r",
            "12",
            "-i",
            "-",
            "-pix_fmt",
            "yuv420p",
            "-vcodec",
            "libx264",
            "-crf",
            "16",
            "-movflags",
            "+faststart",
            str(OUT / (tag + ".mp4")),
        ],
        stdin=subprocess.PIPE,
    )
    for i in range(len(times)):
        raw = frame(i).tobytes()
        for _ in range(16 if i == peak else 1):
            proc.stdin.write(raw)
    proc.stdin.close()
    assert proc.wait() == 0
