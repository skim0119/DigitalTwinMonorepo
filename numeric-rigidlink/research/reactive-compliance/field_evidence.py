"""Rebuild the field table and figure from paired rollouts. No hardware access."""

from pathlib import Path
import csv
import json
import sys

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[3] / "research/reactive-compliance/deployment_loihi"
MODE = ["passive", "shared", "local", "six", "trained"]
NAMES = ["Passive", "Shared E--I", "Local E--I", "Six sensory", "Trained local"]
INK, RED, BLUE, GREEN, GOLD = "#193147", "#af4527", "#185eaa", "#008371", "#8c499d"
COLORS = [RED, BLUE, GREEN, GREEN, GOLD]


def rows(name):
    with (ROOT / name).open() as f:
        return list(csv.DictReader(f))


def aggregate(prefix):
    z = np.load(ROOT / (prefix + "_trials.npz"))
    a, times = z["trials"], z["periods"]
    assert z["paths"].tolist() == ["eight", "loop"]
    assert np.isfinite(a).all()
    m = {name: a[..., i] for i, name in enumerate(z["metrics"])}
    np.testing.assert_allclose(
        m["positive_mJ"] - m["negative_abs_mJ"], m["net_mJ"], atol=1e-9
    )
    good = (
        (m["rate_mm_s"] <= 50)
        & (m["rms_mm"] <= 20)
        & (m["end_mm"] <= 15)
        & (m["gate_mm"] <= 40)
        & (m["end_N"] < 1e-8)
    )
    load = np.where(good, m["peak_N"], np.inf)
    k = times.tolist().index(6)
    required, work, force, rms = [], [], [], []
    for name in MODE:
        mask = z["models"] == name
        required.append(
            np.sort(load[..., mask], axis=-1)[..., int(np.ceil(0.9 * mask.sum())) - 1]
        )
        for dst, source in [(work, "positive_mJ"), (force, "peak_N"), (rms, "rms_mm")]:
            dst.append(np.median(m[source][:, :, k, :][..., mask], axis=-1))
    required = np.array(required)

    def speed(cap):
        return ((required <= cap) * (60 / times)).max(-1)

    v = speed(0.8)
    qualified = required[:, :, :, k] <= 0.8
    w = np.array(work)
    tests = rows(prefix + "_confirm.csv")
    assert len(tests) == v.size
    verified = np.zeros_like(v)
    for row in tests:
        idx = (
            MODE.index(row["controller"]),
            int(row["layout"]) - z["layouts"][0],
            int(row["path"] == "loop"),
        )
        np.testing.assert_allclose(v[idx], float(row["sweeps_min"]))
        np.testing.assert_allclose(w[idx], float(row["work_6s_mJ"]))
        assert qualified[idx] == bool(int(row["pass_6s"]))
        if int(row["passed"]) >= 0.9 * int(row["tested"]):
            verified[idx] = v[idx]
        np.testing.assert_allclose(verified[idx], float(row["confirmed_min"]))
    pair = qualified[0] & qualified[1]
    print(
        prefix,
        "paired",
        pair.sum(),
        "work, peak, RMS",
        *[np.array(x)[:2, pair].mean(1) for x in [w, force, rms]],
    )
    print("confirmed", verified.mean((1, 2)), (verified > 0).sum((1, 2)))
    if prefix == "random":
        idx = np.random.default_rng(713).choice(3, (10000, 12, 3))
        draws = np.argsort(z["counts"])[
            (idx + 3 * np.arange(12)[:, None]).reshape(-1, 36)
        ]
        delta = (v[1] - v[0]).mean(1)
        print(
            "paired speed",
            delta.mean(),
            np.percentile(delta[draws].mean(1), [2.5, 97.5]),
        )
        assert not v[:, z["counts"] >= 5].any()
        assert pair.sum() == 14
    table = []
    for j in range(5):
        table.append(
            [
                f"{w[j].mean():.1f}",
                f"{force[j].mean():.2f}",
                str(qualified[j].sum()),
                str((v[j] > 0).sum()),
                f"{v[j].mean():.2f}",
            ]
        )
    return table, speed, w, pair, verified


def example(ident, path, seconds):
    from work_speed import run, command

    field = np.array(
        [
            [float(r[c]) for c in ("x", "y", "z", "radius")]
            for r in rows("random_layouts.csv")
            if int(r["layout"]) == ident
        ]
    )
    xy = command(path, seconds * 100)
    free = run(xy)
    traces = [run(xy, field, name, free, 50000 + 16 * ident) for name in MODE[:2]]
    z = np.load(ROOT / "random_trials.npz")
    a = z["trials"][
        ident, z["paths"].tolist().index(path), z["periods"].tolist().index(seconds), :2
    ]
    np.testing.assert_allclose([x[:, 9].max() for x in traces], a[:, 0])
    np.testing.assert_allclose([x[:, 11].sum() / 2 for x in traces], a[:, 2])
    return field, free, traces


def figure(broad, shallow):
    plt.rcParams.update(
        {
            "font.family": "Times New Roman",
            "font.size": 8,
            "pdf.fonttype": 42,
            "axes.edgecolor": INK,
            "axes.linewidth": 0.55,
            "text.color": INK,
            "axes.labelcolor": INK,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.top": True,
            "ytick.right": True,
        }
    )
    fig, ax = plt.subplots(2, 3, figsize=(7.03, 3.53))
    fig.subplots_adjust(
        left=0.072, right=0.986, top=0.91, bottom=0.107, hspace=0.68, wspace=0.38
    )
    for a, (ident, key, sec), title in zip(
        ax[0, :2],
        [(20, "eight", 3), (8, "loop", 6)],
        ["A   Figure eight, 3 s", "B   Loop, 6 s"],
    ):
        field, free, traces = example(ident, key, sec)
        for x, y, z, r in field:
            a.add_patch(Circle((x, y), r, fc="#f8daa0", ec="#a56e19", lw=0.7))
        a.axhline(0, lw=0.45, c="#a1abb0")
        a.axvline(0, lw=0.45, c="#a1abb0")
        for d, col, style in zip([*traces, free], [RED, BLUE, INK], ["-", "-", "--"]):
            a.plot(
                *d[: sec * 100, 6:8].T,
                style,
                color=col,
                lw=0.85 if col == INK else 1.35,
            )
        a.set(
            xlim=(-112, 112),
            ylim=(103, -103),
            xticks=[-90, 0, 90],
            yticks=[-75, 0, 75],
            xlabel="X (mm)",
            ylabel="Y (mm)",
        )
        a.set_aspect("equal", adjustable="box")
        a.set_title(title, loc="left", fontsize=9, fontweight="bold", pad=3)
    a = ax[0, 2]
    for d, col in zip(traces, [RED, BLUE]):
        a.plot(np.arange(1, 601) / 100, d[:600, 9], lw=1.2, c=col)
    a.axhline(0.8, ls=":", c=INK, lw=1)
    a.set(
        xlim=(0, 6),
        ylim=(0, 1.1),
        xlabel="Time (s)",
        ylabel="Summed load (N)",
        yticks=[0, 0.4, 0.8],
    )
    a.set_title("C   Loop contact", loc="left", fontsize=9, fontweight="bold", pad=3)
    a.legend(
        handles=[
            Line2D([], [], color=c, label=label, lw=1.2, ls=s)
            for c, label, s in [
                (INK, "Free path", "--"),
                (RED, "Passive", "-"),
                (BLUE, "Shared", "-"),
            ]
        ],
        frameon=False,
        fontsize=7,
        loc="lower left",
        borderpad=0.15,
        handlelength=1.2,
    )
    a = ax[1, 0]
    w, pair = broad[2:4]
    lim = [240, 780]
    a.plot(lim, lim, "--", lw=0.7, c=INK)
    for mask, label, col in [
        (~pair, "Other cases", "#9fa9b4"),
        (pair, "Both pass", BLUE),
    ]:
        a.scatter(w[0, mask], w[1, mask], s=10, color=col, label=label, lw=0)
    a.set(
        xlim=(500, 780),
        ylim=(240, 780),
        xlabel="Passive (mJ)",
        ylabel="Shared (mJ)",
        yticks=[300, 500, 700],
    )
    a.set_title("D   Work at 6 s", loc="left", fontsize=9, fontweight="bold", pad=3)
    for a, data, title, yr in zip(
        ax[1, 1:],
        [broad, shallow],
        ["E   Random fields", "F   Shallow fields"],
        [10, 30],
    ):
        caps = np.arange(2, 21) / 10
        values = np.array([data[1](c).mean((1, 2)) for c in caps])
        print(
            title,
            "maximum local vs six difference",
            abs(values[:, 2] - values[:, 3]).max(),
        )
        a.axvline(0.8, ls=":", lw=0.9, c=INK)
        for j, lab, mark in [
            (0, "Passive", "o"),
            (1, "Shared", "s"),
            (2, "Local / six", "^"),
            (4, "Trained", "D"),
        ]:
            a.plot(
                caps,
                values[:, j],
                color=COLORS[j],
                lw=1,
                marker=mark,
                ms=2.7,
                markevery=(j % 2, 3),
                label=lab,
            )
        a.set(
            xlim=(0.2, 2),
            ylim=(0, yr),
            xticks=[0.2, 0.8, 1.4, 2],
            xlabel="Peak limit (N)",
            ylabel="Sweeps/min",
        )
        a.set_title(title, loc="left", fontsize=9, fontweight="bold", pad=3)
    handles, labels = ax[1, 2].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        ncol=4,
        frameon=False,
        fontsize=7.6,
        loc="center",
        bbox_to_anchor=(0.54, 0.484),
    )
    fig.savefig("figures/fields.pdf", metadata={"CreationDate": None})
    plt.close(fig)


def verify_supplement(cohorts):
    """Check supplement S4--S6 rows, including medians and confirmation counts."""
    text = Path("supplement.tex").read_text()

    def require(values):
        line = "&".join(values) + r"\\"
        assert line.replace(" ", "") in text.replace(" ", ""), line

    records = rows("sg_results.csv")
    fields = ("peak_N", "impulse_Ns", "rms_mm", "travel_mm", "correction_mm")
    for key, title in [("eight", "Figure eight"), ("loop", "Loop")]:

        def extract(mode):
            matches = [r for r in records if r["path"] == key and r["mode"] == mode]
            assert [int(r["seed"]) for r in matches] == list(range(4000, 4032))
            return np.array([[float(r[f]) for f in fields] for r in matches])

        np.testing.assert_array_equal(extract("local"), extract("six"))
        for mode, label in [
            ("shared", "Shared E--I"),
            ("local", "Local / six"),
            ("trained", "Trained local"),
        ]:
            values = np.median(extract(mode), axis=0)
            require(
                [title if mode == "shared" else "", label]
                + [f"{v:.{digits}f}" for v, digits in zip(values, [3, 3, 2, 2, 2])]
            )
    for j, name in enumerate(NAMES):
        data = [name]
        for cohort in cohorts:
            confirmed = cohort[4][j]
            data.extend([str((confirmed > 0).sum()), f"{confirmed.mean():.2f}"])
        require(data)
    challenge = json.loads((ROOT / "quant_challenge.json").read_text())
    for trial, result in challenge["cases"].items():
        chip = result["chip_vs_float"]
        require(
            [
                trial.replace("_", " ").capitalize(),
                f"{result['float_peak_N']:.5f}",
                f"{chip['peak_N']:.5f}",
                f"{chip['max_force_delta_N']:.5f}",
                f"{chip['max_tip_delta_mm']:.3f}",
                str(chip["changed_bits"]),
            ]
        )
    print("Verified 14 additional supplement rows")


if __name__ == "__main__":
    random, shallow = map(aggregate, ["random", "grazing"])
    lines = [
        " & ".join([name, *a, *b]) + r" \\"
        for name, a, b in zip(NAMES, random[0], shallow[0])
    ]
    target = Path("field_rows.tex")
    data = "\n".join(lines) + "\n"
    if "--write" in sys.argv:
        target.write_text(data)
    assert target.read_text() == data
    for session in ["standard", "challenge"]:
        report = json.loads((ROOT / f"quant_{session}.json").read_text())
        assert len(report["cases"]) == 3 and report["counts"]["accepted"] == 1848
        for r in report["cases"].values():
            assert r["chip_vs_integer"]["changed_bits"] == 0
            if session == "standard":
                assert r["chip_vs_float"]["changed_bits"] == 0
    verify_supplement([random, shallow])
    if "--plot" in sys.argv:
        sys.path.insert(0, str(ROOT))
        figure(random, shallow)
