"""Generate the four paper tables from matched trials or check the saved rows."""

from pathlib import Path
import sys
import numpy as np
from analysis import read, select, lower
from primary import REFERENCE, fitted, SHAPES

NAMES = dict(
    ei="Smooth E--I",
    original="Original E--I",
    guard="Single LIF",
    single="Retuned LIF",
    direct="Proportional",
    rc="Leaky RC",
    relay="Schmitt relay",
    ladder="Threshold bank",
    four="Four cells",
    filtered=r"RC+$\theta$",
    noI="No cross-inhibition",
    noE="No E recurrence",
    noA="No adaptation",
    uniform="Uniform thresholds",
    noGate="No direction gate",
    held="Held follower",
    motorOnly="Follower alone",
    oldGain="Old gain",
    oldBand="Old deadband",
    oldHold="Old decay",
)
med = np.median


def table_rows():
    gains = {**REFERENCE, **fitted()}
    test = read("motor_test")
    dev = read("motor_dev")
    abl = read("motor_ablation")
    noise = read("motor_noise")
    shapes = read("shapes")

    def row(*values):
        return " & ".join(str(v) for v in values) + r" \\"

    def paired(data, m, tag="nominal"):
        x, b = select(data, m, tag), select(data, "passive", tag)
        np.testing.assert_array_equal(x.id, b.id)
        assert len(x) > 0 and len(np.unique(x.id)) == len(x)
        return x, b

    def relief(data, m, tag="nominal"):
        x, b = paired(data, m, tag)
        return f"{med(lower(x.peak, b.peak)):.2f}"

    def rate(data, x, tag="nominal"):
        return f"{med(lower(x.variation, select(data, 'original', tag).variation)):.1f}"

    for m in [
        "ei",
        "original",
        "guard",
        "direct",
        "rc",
        "relay",
        "ladder",
        "four",
        "single",
        "filtered",
    ]:
        x, b = paired(test, m)
        assert (
            len(x) == 1024
            and np.all(x.action >= x.contact)
            and x.passed.all()
            and b.passed.all()
        )
        yield (
            "matched",
            row(
                NAMES[m],
                f"{gains[m].get('gain', 1.2):.4f}",
                relief(dev, m),
                relief(test, m),
                f"{med(lower(x.impulse, b.impulse)):.2f}",
                rate(test, x),
                f"{med(x.rms - b.rms):.2f}",
                f"{-med(lower(x.tv, b.tv)):.2f}",
                f"{med(x.action - b.contact):.1f}",
                sum(x.action < x.passive_peak),
                sum(x.peak > 1.01 * b.peak),
            ),
        )
    for m in [
        "ei",
        "original",
        "motorOnly",
        "held",
        "oldGain",
        "oldBand",
        "oldHold",
        "noI",
        "noA",
        "noE",
        "uniform",
        "noGate",
    ]:
        x, b = paired(abl, m)
        assert len(x) == 1024
        yield (
            "ablation",
            row(
                NAMES[m],
                relief(abl, m),
                rate(abl, x),
                f"{-med(lower(x.tv, b.tv)):.1f}",
                f"{med(x.cells):g}",
                sum(x.peak > 1.01 * b.peak),
            ),
        )
    for m in ["ei", "original", "guard", "four", "rc", "filtered"]:
        yield (
            "noise",
            row(
                NAMES[m],
                relief(noise, m),
                relief(noise, m, "noisy"),
                *[
                    sum(select(noise, m, t).action >= 0)
                    for t in ("clear_noisy", "clear_24", "clear_colored")
                ],
            ),
        )
    for k, title in zip(
        ("sphere", *SHAPES), ("Sphere", "Star", "Crescent", "Twisted S")
    ):
        x, b = paired(shapes, "ei", k)
        assert len(x) == 128 and np.all(b.peak > 0)
        yield (
            "shapes",
            row(
                title,
                relief(shapes, "ei", k),
                f"{med(lower(x.impulse, b.impulse)):.1f}",
                rate(shapes, x, k),
                sum(x.peak > b.peak * 1.01),
                b.passed.sum(),
                x.passed.sum(),
            ),
        )


def main():
    rows = {}
    for group, line in table_rows():
        rows.setdefault(group, []).append(line)
    for file, groups in [
        ("main.tex", ["matched"]),
        ("supplement.tex", ["ablation", "noise", "shapes"]),
    ]:
        path = Path(file)
        original = doc = path.read_text()
        for group in groups:
            begin = "% begin " + group + "\n"
            end = "% end " + group + "\n"
            assert doc.count(begin) == doc.count(end) == 1
            i, j = doc.index(begin) + len(begin), doc.index(end)
            doc = doc[:i] + "\n".join(rows[group]) + "\n" + doc[j:]
        if "--write" in sys.argv:
            path.write_text(doc)
        elif doc != original:
            raise AssertionError(f"{file} tables differ from simulations")
    print("Verified", sum(map(len, rows.values())), "rows")


if __name__ == "__main__":
    main()
