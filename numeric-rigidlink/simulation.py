"""Newton scene assembly shared by replay, MPC and batched identification."""

from pathlib import Path
from types import SimpleNamespace

import warp as wp

from spirob.config import validate_runtime

TENDON_ORDER = (0, 1, 3, 5, 4, 2)


def newton_args(cfg, output):
    validate_runtime(cfg)
    run = cfg["run"]
    return SimpleNamespace(
        config=cfg,
        constitutive=cfg["viscoelasticity"].get("model", "linear"),
        device=cfg["solver"]["device"],
        duration=run.get("duration"),
        input=Path(run["input"]) if run.get("input") else None,
        num_tendon=cfg["robot"].get("num_tendon", 6),
        ramp_time=cfg["robot"].get("ramp_time", 0.5),
        output=output,
        actuation=cfg.get("actuation", {}),
        usd=run.get("usd", False),
        plasticity_settings=cfg["plasticity"],
    )


def build_newton_robot(
    args, *, worlds=1, scene_objects=(), joint_loads=None, apply_body_loads=None
):
    from solvers.newton import SpiRob

    cfg = args.config
    s = cfg["solver"]
    m = cfg["mechanics"]
    e = cfg["elasticity"]
    options = dict(cfg["robot"])
    options["density"] = options.get("density", 172.5) * m.get("mass_scale", 1.0)
    options.update(
        stiffness=e.get("youngs_modulus_pa", 1e6),
        poisson_ratio=e.get("poisson_ratio", 0.5),
        twist_stiffness=m.get("twist_stiffness"),
        joint_limit_deg=m.get("joint_limit_deg", 30.0),
        substeps=s.get("substeps", 64),
        integration=s["integration"],
        joint_damping=s.get("joint_damping", 0.15),
        velocity_annealing_rate_s_inv=s.get("velocity_annealing_rate_s_inv", 10.0),
    )
    contact = s.get("contact") if scene_objects else None
    if contact:
        # Joint drives are implicit, but Newton evaluates contact forces explicitly.
        options["substeps"] = max(options["substeps"], contact["minimum_substeps"])
    if worlds == 1 and s["integration"] == "implicit":
        # The 20-link twin's forward-only tiled solve fits in 99 KiB per block
        # on Ampere. Keep the ordinary solve for other layouts and smaller GPUs.
        device = wp.get_device(args.device)
        options["use_tile_gemm"] = (
            device.is_cuda
            and device.arch >= 80
            and device.max_shared_memory_per_block >= 99 * 1024
            and options.get("links", 20) == 20
        )
    material = {k: v for k, v in cfg["viscoelasticity"].items() if k != "model"}
    cls = SpiRob
    extra = {}
    if args.actuation.get("mode") == "routed":
        from solvers.routed import RoutedSpiRob

        if worlds != 1 or joint_loads is not None or apply_body_loads is not None:
            raise ValueError(
                "Routed cables provide their own single-scene load provider"
            )
        cls = RoutedSpiRob
        if args.actuation.get("fixture") == "post":
            from scene import cylindrical_post

            scene_objects = (*scene_objects, cylindrical_post())
        extra = {
            k: v
            for k, v in args.actuation.items()
            if k in ("tip_shape", "k_len", "c_len", "max_pull")
        }
    else:
        extra = dict(joint_loads=joint_loads, apply_body_loads=apply_body_loads)
    with wp.ScopedDevice(args.device):
        arm = cls(
            **options, **extra, scene_objects=scene_objects, worlds=worlds, config=cfg
        )
        if contact:
            # Newton averages both shapes' gains. Keep the per-object friction
            # coefficient (mu) independent of the tangential velocity gain.
            arm.model.shape_material_ke.fill_(contact["stiffness"])
            arm.model.shape_material_kd.fill_(contact["damping"])
            arm.model.shape_material_kf.fill_(contact["friction_gain"])
    return arm, options, material


def build_simulation(config, **kwargs):
    if config["solver"]["name"] == "newton_vfp":
        from solvers.newton_vfp import NewtonVFP

        return NewtonVFP(config, **kwargs)
    if config["solver"]["name"] == "vfp":
        from solvers.newton_vfp import NewtonVFP

        if kwargs.keys() - {"scene_objects"}:
            raise ValueError("VFP supports only single-arm free-space simulation")
        config["solver"]["device"] = "cpu"
        return NewtonVFP(config)
    return build_newton_robot(newton_args(config, None), **kwargs)[0]
