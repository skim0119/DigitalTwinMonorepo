"""One versioned Newton configuration for replay, fitting and control."""

import json
import math
from pathlib import Path

from spirob.paths import CONFIGS

SECTIONS = (
    "solver",
    "robot",
    "elasticity",
    "viscoelasticity",
    "plasticity",
    "mechanics",
    "run",
    "fit",
    "actuation",
)


def load_config(path=CONFIGS):
    path = Path(path).expanduser()
    if path.is_dir():
        path /= "default.json"
    cfg = json.loads(path.read_text())
    if not isinstance(cfg, dict) or cfg.get("schema_version") != 1:
        raise ValueError("Expected a versioned Newton configuration")
    if cfg.keys() - {"schema_version", *SECTIONS}:
        raise ValueError("Unknown configuration section")
    for section in SECTIONS:
        if not isinstance(cfg.setdefault(section, {}), dict):
            raise ValueError(f"{section} must be an object")
    for section, key in (
        ("robot", "geometry_file"),
        ("run", "input"),
        ("run", "output"),
    ):
        if cfg[section].get(key):
            cfg[section][key] = str(
                (path.parent / Path(cfg[section][key]).expanduser()).resolve()
            )
    cfg["solver"].setdefault("name", "newton")
    cfg["solver"].setdefault("device", "cpu")
    if cfg["solver"]["name"] == "newton_vfp":
        steps = cfg["solver"].get("substeps")
        if type(steps) is not int or steps <= 0:
            raise ValueError("Expected positive integer VFP substeps")
        return cfg
    if cfg["solver"]["name"] == "vfp":
        return cfg
    cfg["solver"].setdefault("integration", "implicit")
    validate_runtime(cfg)
    return cfg


def save_config(path, cfg):
    Path(path).write_text(json.dumps(cfg, indent=2, allow_nan=False) + "\n")


def validate_runtime(cfg):
    json.dumps(cfg, allow_nan=False)
    s = cfg["solver"]
    a = cfg.get("actuation", {})
    mode = a.get("mode", "force")
    if s.get("name") != "newton" or mode not in ("force", "routed"):
        raise ValueError("Expected Newton with force or routed actuation")
    routed = mode == "routed"
    expected = "xpbd" if routed else "implicit"
    if s.get("integration") != expected:
        raise ValueError(f"{mode} requires Newton {expected}")
    if routed and cfg["plasticity"].get("model", "none") != "none":
        raise ValueError("Routed pulls require a nonplastic material")
    if a.get("input_units", "mm") != "mm" or a.get("fixture", "none") not in (
        "none",
        "post",
    ):
        raise ValueError("Expected routed millimeters and a known fixture")
    allowed = (
        {"mode", "fixture", "tip_shape", "k_len", "c_len", "max_pull", "input_units"}
        if routed
        else {"mode"}
    )
    if a.keys() - allowed or s.keys() - {
        "name",
        "device",
        "substeps",
        "contact",
        "integration",
        "velocity_annealing_rate_s_inv",
        "joint_damping",
    }:
        raise ValueError("Unknown actuation or solver option")
    if cfg["run"].keys() - {"input", "output", "duration", "usd"}:
        raise ValueError("Unknown run option")
    steps = s.get("substeps", 64)
    if type(steps) is not int or steps < 1:
        raise ValueError("substeps must be a positive integer")
    if "contact" in s:
        contact = s["contact"]
        fields = {"minimum_substeps", "stiffness", "damping", "friction_gain"}
        if routed or not isinstance(contact, dict) or contact.keys() != fields:
            raise ValueError(
                "Expected implicit contact settings with " + ", ".join(sorted(fields))
            )
        minimum = contact["minimum_substeps"]
        if type(minimum) is not int or minimum < 1:
            raise ValueError("contact.minimum_substeps must be a positive integer")
        for key in ("stiffness", "damping", "friction_gain"):
            x = contact[key]
            if (
                type(x) not in (int, float)
                or not math.isfinite(x)
                or x < 0
                or (key == "stiffness" and x == 0)
            ):
                raise ValueError(f"Invalid contact.{key}")
    for key in ("joint_damping", "velocity_annealing_rate_s_inv"):
        x = s.get(key, 0)
        if type(x) not in (int, float) or not math.isfinite(x) or x < 0:
            raise ValueError(f"Invalid {key}")
    v = cfg["viscoelasticity"]
    model = v.setdefault("model", "linear")
    if model == "maxwell":
        v.setdefault("branch_stiffness", [1e5] * 3)
        v.setdefault("relaxation_time", [0.1, 1.0, 10.0])
        if (
            not v["branch_stiffness"]
            or len(v["branch_stiffness"]) != len(v["relaxation_time"])
            or any(k < 0 for k in v["branch_stiffness"])
            or any(t <= 0 for t in v["relaxation_time"])
        ):
            raise ValueError(
                "Expected matching nonnegative Maxwell stiffnesses and positive times"
            )
    elif model == "fractional":
        v.setdefault("history_seconds", 2.0)
        v.setdefault("coefficient", 0.01)
        v.setdefault("alpha", 0.3)
        if (
            v["history_seconds"] < 1 / (60 * steps)
            or not 0 < v["alpha"] < 1
            or v["coefficient"] < 0
        ):
            raise ValueError("Invalid fractional material")
    elif model != "linear":
        raise ValueError("Expected linear, maxwell or fractional")
    p = cfg["plasticity"]
    if p.get("model", "none") not in ("none", "angular"):
        raise ValueError("Newton plasticity must use D6 angular coordinates")
    if p.get("model") == "angular":
        p.setdefault("yield_angle_deg", [2.5, 2.5, 8.0])
        p.setdefault("plastic_rate_s_inv", 6.0)
    if (
        not 0 <= p.get("bend_yield_spread", 0) < 1
        or not 0 <= p.get("softening_max", 0) < 1
        or p.get("softening_strain", 1) <= 0
    ):
        raise ValueError("Invalid plasticity profile")
    m = cfg["mechanics"]
    for name in (
        "bend_xy_ratio",
        "distal_rate_ratio",
        "distal_relaxation_ratio",
        "distal_memory_ratio",
        "distal_bend_ratio",
        "distal_breakaway_ratio",
        "mass_scale",
        "spatial_yield_ratio",
        "tip_flow_exponent",
    ):
        if m.get(name, 1) <= 0:
            raise ValueError(f"{name} must be positive")
    if m.get("damping_time_s", 0) < 0 or m.get("breakaway_gain", 0) < 0:
        raise ValueError("Negative damping or breakaway")
    for section, keys in {
        "elasticity": "youngs_modulus_pa poisson_ratio shear_modulus_pa",
        "robot": "links density geometry_file num_tendon ramp_time",
        "mechanics": "tendon_order moment_arm_fraction mass_scale distal_bend_ratio joint_bend_scales tip_moment_fraction fold_base_deg fold_tip_deg fold_gain distal_rate_ratio distal_memory_ratio spatial_yield_ratio distal_relaxation_ratio bend_xy_ratio fold_transient_ratio tip_flow_exponent breakaway_gain guide_span_fraction guide_curve_fraction tendon_gains presliding distal_breakaway_ratio damping_time_s twist_stiffness joint_limit_deg",
        "plasticity": "model yield_angle_deg plastic_rate_s_inv softening_max softening_strain radial_bend_yield plastic_exponent sliding_threshold_ratio bend_yield_spread",
        "viscoelasticity": "model relaxation_time branch_stiffness coefficient alpha history_seconds",
    }.items():
        unknown = cfg[section].keys() - set(keys.split())
        if unknown:
            raise ValueError(f"Unknown {section} settings {sorted(unknown)}")
