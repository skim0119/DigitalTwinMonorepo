"""Full recorded-load rollout with a shared, local material law."""

import csv
import ctypes as ct
import json
from pathlib import Path
import numpy as np
from solvers.overdamped import OverdampedSpiRob
from spirob.config import load_config, overdamped_parameters
from spirob.paths import ROOT

CONFIG = ROOT / "configs/case13.json"
PARAMS = overdamped_parameters(load_config(CONFIG))
LAWS = ("frozen", "affine", "neural")
lib = ct.CDLL(str(Path(__file__).with_name("material.so")))
ptr = ct.c_void_p
lib.run.argtypes = [ptr, ptr, ptr, ct.c_int, ptr, ptr, ct.c_int, ct.c_double, ptr, ptr]
lib.run.restype = None
lib.model_size.restype = lib.settings_size.restype = ct.c_size_t


def flatten(*args):
    return np.ascontiguousarray(np.concatenate([np.ravel(v) for v in args]), np.float64)


def constants():
    a = OverdampedSpiRob(**PARAMS)
    m = a.material
    p = a.presliding
    model = flatten(
        a.length,
        a.weight,
        a.distal_weight,
        a.parent_guides,
        a.child_guides,
        a.k,
        a.breakaway_lever,
        a.fold_limit,
        a.fold_stiffness,
        m.normalized_aspect,
        m.bend_memory_scale,
        m.yield_angle,
        -np.log1p(-m.flow_scale) * 240,
        m.bend_flow_exponent,
        -np.log(m.decay) * 240,
        m.ratios,
        m.softening_max,
        m.bend_yield_spread,
        m.plastic_exponent,
        PARAMS["relaxation_time_s"],
        a.fold_transient_ratio,
        m.sliding_threshold_ratio,
    )
    cfg = flatten(
        a.tendon_gains,
        p.gains,
        p.start,
        p.end,
        p.preload,
        p.lever,
        p.stiffness,
        PARAMS["damping_time_s"],
    )
    if model.nbytes != lib.model_size() or cfg.nbytes != lib.settings_size():
        raise ValueError("Unexpected Case 13 model layout")
    return model, cfg


MODEL, SETTINGS = constants()


def groups(folder):
    result = {
        f"run{i}": ("train" if i < 6 else "validation", "large", f"run{i}")
        for i in range(1, 7)
    }
    for i in (1, 3, 4, 5):
        result[f"raw6-{i}"] = ("repeat", "large", "run6")
    fit = json.loads((folder / "final-settings.json").read_text())["train"]
    with (folder / "quality.csv").open() as f:
        for r in csv.DictReader(f):
            n = r["name"]
            k = r["filename"].split("-")[1]
            split = (
                "validation"
                if k in ("rates", "cycles", "opposed")
                else "train"
                if n in fit
                else "repeat"
            )
            result[n] = (split, "small", k)
    if set(fit) != {k for k, v in result.items() if v[0] == "train"}:
        raise ValueError("Unexpected calibration split")
    return result


class Trial:
    def __init__(self, folder, name):
        self.name = name
        with np.load(folder / (name + ".npz")) as z:
            self.init = np.ascontiguousarray(z["init"], float)
            self.rows = np.ascontiguousarray(z["rows"], float)
            self.p0 = z["p0"]
        self.t = self.rows[1:, 0]
        self.obs = self.rows[1:, 7:].reshape(-1, 2, 9)
        if (
            self.rows.shape[1] != 25
            or self.init.shape != (92,)
            or not np.isfinite(self.init).all()
            or not np.isfinite(self.rows).all()
            or not np.all(np.isin(self.init[-2:], np.arange(20)))
            or not np.all(
                (np.diff(self.rows[:, 0]) >= 0) & (np.diff(self.rows[:, 0]) < 2)
            )
        ):
            raise ValueError("Invalid packed recording")
        self.w = self.obs[:, 1, 7]
        self.tip = self.obs[:, 1, :3]
        i = np.where((self.t >= 2) & (self.w > 0))[0]
        j = np.searchsorted(self.t, self.t[i] - 2)
        use = self.w[j] > 0
        self.i, self.j = i[use], j[use]
        self.w2 = np.minimum(self.w[self.i], self.w[self.j])
        self.tail = self.w * (self.t > self.t[-1] - 10)

    def rollout(self, law, theta, hz=240):
        theta = np.ascontiguousarray(theta, float)
        if theta.shape != (33,) or not np.isfinite(theta).all() or not 1 <= hz <= 1000:
            raise ValueError("Invalid parameters or integration rate")
        pred = np.empty((len(self.rows), 2, 7))
        err = np.empty(4)
        lib.run(
            MODEL.ctypes.data,
            self.init.ctypes.data,
            self.rows.ctypes.data,
            len(self.rows),
            SETTINGS.ctypes.data,
            theta.ctypes.data,
            LAWS.index(law),
            hz,
            err.ctypes.data,
            pred.ctypes.data,
        )
        return err, pred[1:]

    def metrics(self, law, theta, hz=240):
        err, pred = self.rollout(law, theta, hz)
        d = pred[:, 1, :3] - self.tip
        sq = (d * d).sum(1)
        tail = np.sqrt(self.tail @ sq / self.tail.sum())
        delta = d[self.i] - d[self.j]
        change = np.sqrt(self.w2 @ ((delta * delta).sum(1)) / self.w2.sum())
        return np.r_[err, change, tail]
