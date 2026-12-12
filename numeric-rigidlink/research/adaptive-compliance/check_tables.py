"""Check every numeric table entry against the saved simulations at print precision."""

from pathlib import Path
import re

import numpy as np

from analysis import read, select, lower
from compare import match
from competition import summary

med = np.median


def check_table(key, rows):
    body = (
        Path("main.tex")
        .read_text()
        .split("\\label{tab:" + key + "}")[1]
        .split("\\bottomrule")[0]
    )
    printed = [
        line.split("&")
        for line in body.split("\\midrule", 1)[1].splitlines()
        if "&" in line
    ]
    assert len(printed) == len(rows)
    for line, (name, values) in zip(printed, rows.items()):
        assert line[0].strip() == name and len(line) == len(values) + 1
        for raw, expected in zip(line[1:], values):
            raw = re.sub(r"[$,\\ ]", "", raw)
            digits = len(raw.partition(".")[2])
            if abs(float(raw) - expected) > 0.50000001 * 10 ** (-digits):
                raise ValueError(
                    f"{key}/{name}: {raw} fails rounding check for {expected}"
                )
    return sum(len(values) for values in rows.values())


def audit():
    p = read("neural")
    b = select(p, "passive")
    rows = {}
    for name, m in [
        ("Single gated", "guard"),
        ("Full E--I", "ei"),
        ("No cross-inhibition", "noI"),
        ("No adaptation", "noA"),
        ("No E recurrence", "noE"),
        ("Uniform thresholds", "uniform"),
        ("No direction gate", "noGate"),
    ]:
        a = select(p, m)
        np.testing.assert_array_equal(a.id, b.id)
        assert min(a.passed) == 1
        rows[name] = [
            med(lower(a.peak, b.peak)),
            med(lower(a.impulse, b.impulse)),
            med(-lower(a.tv, b.tv)),
            med(a.spikes if m == "guard" else a.E + a.I),
            sum(a.peak > 1.01 * b.peak),
        ]
    count = check_table("ei", rows)
    c = read("competition")
    n = c[c.stress == "nominal"]
    np.testing.assert_array_equal(n.id, b.id)
    np.testing.assert_array_equal(n.peak_full, select(p, "ei").peak)
    np.testing.assert_array_equal(n.peak_cut, select(p, "noI").peak)
    assert (
        sum(n.inhibitory > 0),
        sum((n.eplus > 0) & (n.eminus > 0)),
        sum(n.changed_spike_ticks > 0),
        sum(n.peak_full != n.peak_cut),
    ) == (1019, 116, 2, 0)
    n = c[c.stress == "colored"]
    assert (sum(n.peak_full < n.peak_cut), sum(n.peak_full > n.peak_cut)) == (7, 11)
    summary()
    p = read("matched")
    b = select(p, "passive")
    f = read("fitted")
    fb = select(f, "passive")
    cfg = match()
    rows = {}
    for name, m in [
        ("Single LIF", "guard"),
        ("E--I network", "ei"),
        ("Proportional", "direct"),
        ("Leaky accumulator (RC)", "rc"),
        ("Schmitt relay", "relay"),
        ("Threshold bank", "ladder"),
        ("Four signed cells", "four"),
        ("Retuned single LIF", "single"),
    ]:
        a = select(p, m)
        d = select(f, m)
        np.testing.assert_array_equal(d.id, fb.id)
        np.testing.assert_array_equal(a.id, b.id)
        valid = a.action >= b.contact
        assert (~valid).sum() == (3 if m in ("guard", "single") else 0)
        rows[name] = [
            cfg.get(m, {}).get("gain", 1.2),
            med(lower(d.peak, fb.peak)),
            med(lower(a.peak, b.peak)),
            med(lower(a.impulse, b.impulse)),
            med(a.rms - b.rms),
            med(-lower(a.tv, b.tv)),
            med(-lower(a.work, b.work)),
            med((a.action - b.contact)[valid]),
            sum(valid & (a.action < b.passive_peak)),
            sum(a.peak > 1.01 * b.peak),
        ]
    count += check_table("matched", rows)
    p = read("noise")
    rows = {}
    for name, m in [
        ("Single LIF", "guard"),
        ("E--I", "ei"),
        ("RC", "rc"),
        (r"RC+$\theta$", "filtered"),
        ("Four cells", "four"),
        ("Integer four", "fixed"),
    ]:
        rows[name] = []
        for st in ("nominal", "noisy", "clear_noisy", "clear_24", "clear_colored"):
            a = select(p, m, st)
            b = select(p, "passive", st)
            np.testing.assert_array_equal(a.id, b.id)
            assert len(b) == 256
            rows[name].append(
                sum(a.action >= 0)
                if st.startswith("clear")
                else med(lower(a.peak, b.peak))
            )
    count += check_table("noise", rows)
    for m, d in [("rc", 231.25), ("filtered", 385)]:
        a = select(p, m)
        assert med(a.action - a.contact) == d
    print(f"Verified all {count} printed table values against the paired simulations.")


if __name__ == "__main__":
    audit()
