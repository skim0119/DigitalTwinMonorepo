"""Unified Click entry point for simulation, fitted replay, and state videos."""

from pathlib import Path

import click

from simulation import build_simulation, newton_args
from spirob.cli_support import VariadicCommand
from spirob.config import (
    load_config,
    save_config,
    validate_runtime,
)
from spirob.paths import CONFIGS, OUTPUT


@click.command(cls=VariadicCommand)
@click.option(
    "--interactive", is_flag=True, help="Open the live Newton tendon controls in Viser."
)
@click.option(
    "--no-debug-board", is_flag=True, help="Disable the interactive twin control panel."
)
@click.option(
    "--debug-board-port", type=click.IntRange(1, 65535), default=8010, show_default=True
)
@click.option("--debug-board-host", default="0.0.0.0", show_default=True)
@click.option(
    "--port",
    type=click.IntRange(1, 65535),
    default=8080,
    show_default=True,
    help="Local port for the interactive viewer.",
)
@click.option(
    "--config",
    type=click.Path(exists=True, path_type=Path),
    default=CONFIGS,
    show_default=True,
    help="Newton configuration, or directory containing default.json.",
)
@click.option(
    "--fixture", type=click.Choice(["none", "post"]), help="Routed XPBD scene."
)
@click.option(
    "--tip-shape",
    type=click.Choice(["procedural", "flat", "round"]),
    help="Routed terminal link visual.",
)
@click.option("--usd/--no-usd", default=None, help="Record a Newton batch animation.")
@click.option(
    "-C",
    "--constitutive",
    type=click.Choice(["linear", "maxwell", "fractional"]),
)
@click.option("--plasticity", type=click.Choice(["none", "angular"]))
@click.option("--device", type=str)
@click.option("--duration", type=click.FloatRange(min=0, min_open=True))
@click.option(
    "--input", "--actuation", "input_path", type=click.Path(exists=True, path_type=Path)
)
@click.option("--output", type=click.Path(path_type=Path))
@click.option("--substeps", type=click.IntRange(min=1))
@click.option(
    "--velocity-annealing-rate-s-inv", "--annealing-rate", type=click.FloatRange(min=0)
)
@click.option("--joint-damping", type=click.FloatRange(min=0))
@click.option("--num-tendon", type=click.IntRange(min=1))
@click.option("--ramp-time", type=click.FloatRange(min=0))
@click.option("--twist-stiffness", type=click.FloatRange(min=0))
@click.option("--equilibrium-stiffness", type=click.FloatRange(min=0, min_open=True))
@click.option("--branch-stiffness", type=float, multiple=True)
@click.option("--relaxation-time", type=float, multiple=True)
@click.option("--fractional-coefficient", type=click.FloatRange(min=0))
@click.option(
    "--alpha", type=click.FloatRange(min=0, max=1, min_open=True, max_open=True)
)
@click.option("--history-seconds", type=click.FloatRange(min=0, min_open=True))
@click.option("--states/--no-states", default=True, show_default=True)
@click.option(
    "--video",
    is_flag=True,
    help="Render posture, tip frames, strains, and material states.",
)
@click.option("--video-fps", type=click.IntRange(min=1), default=15, show_default=True)
@click.option(
    "--speed",
    type=click.FloatRange(min=0, min_open=True),
    default=4.0,
    show_default=True,
)
def main(
    interactive,
    no_debug_board,
    debug_board_port,
    debug_board_host,
    fixture,
    tip_shape,
    usd,
    port,
    config,
    constitutive,
    plasticity,
    device,
    duration,
    input_path,
    output,
    substeps,
    velocity_annealing_rate_s_inv,
    joint_damping,
    num_tendon,
    ramp_time,
    twist_stiffness,
    equilibrium_stiffness,
    branch_stiffness,
    relaxation_time,
    fractional_coefficient,
    alpha,
    history_seconds,
    states,
    video,
    video_fps,
    speed,
):
    """Run SpiRob with modular elasticity, viscoelasticity, and optional plasticity."""
    try:
        cfg = load_config(config)
        if constitutive and constitutive != cfg["viscoelasticity"]["model"]:
            cfg["viscoelasticity"] = {}
        for section, key, value in (
            ("solver", "device", device),
            ("solver", "substeps", substeps),
            ("solver", "velocity_annealing_rate_s_inv", velocity_annealing_rate_s_inv),
            ("solver", "joint_damping", joint_damping),
            ("run", "duration", duration),
            ("run", "input", str(input_path) if input_path else None),
            ("robot", "num_tendon", num_tendon),
            ("robot", "ramp_time", ramp_time),
            ("mechanics", "twist_stiffness", twist_stiffness),
            ("elasticity", "youngs_modulus_pa", equilibrium_stiffness),
            ("viscoelasticity", "model", constitutive),
            ("plasticity", "model", plasticity),
            (
                "viscoelasticity",
                "branch_stiffness",
                list(branch_stiffness) if branch_stiffness else None,
            ),
            (
                "viscoelasticity",
                "relaxation_time",
                list(relaxation_time) if relaxation_time else None,
            ),
            ("viscoelasticity", "coefficient", fractional_coefficient),
            ("viscoelasticity", "alpha", alpha),
            ("viscoelasticity", "history_seconds", history_seconds),
        ):
            if value is not None:
                cfg[section][key] = value
        if fixture is not None or tip_shape is not None:
            actuator = cfg.setdefault("actuation", {})
            if fixture is not None:
                actuator["fixture"] = fixture
            if tip_shape is not None:
                actuator["tip_shape"] = tip_shape
        if usd is not None:
            cfg["run"]["usd"] = usd
        if interactive:
            validate_runtime(cfg)
            if input_path or video or duration is not None or output:
                raise ValueError(
                    "Live mode uses the browser controls; batch input, duration, video and output flags are unavailable"
                )
            from visualization.interactive import run_viewer

            robot = build_simulation(cfg)
            run_viewer(
                robot,
                port,
                actuator=cfg.get("actuation", {}),
                panel_port=None if no_debug_board else debug_board_port,
                panel_host=debug_board_host,
            )
            return
        destination = output or Path(cfg["run"].get("output", OUTPUT))
        destination.mkdir(parents=True, exist_ok=True)
        run_configuration(
            cfg,
            destination,
            states=states or video,
            video=video,
            fps=video_fps,
            speed=speed,
        )
    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
        raise click.ClickException(str(exc)) from exc


def run_configuration(cfg, output, *, states=True, video=False, fps=15, speed=4.0):
    validate_runtime(cfg)
    from spirob.recording import StateRecorder

    recorder = StateRecorder() if states or video else None
    prefix = _run_newton(cfg, output, recorder)
    save_config(str(prefix) + "_config.json", cfg)
    if recorder:
        arrays = recorder.save(prefix)
    if video:
        from visualization.animate import render_video

        render_video(
            arrays,
            Path(str(prefix) + ".mp4"),
            measured=None,
            fps=fps,
            speed=speed,
            title=f"SpiRob · {cfg['solver']['name']} · {cfg['viscoelasticity'].get('model', 'linear')}",
        )
    return prefix


def _run_newton(cfg, output, recorder):
    from solvers.newton_replay import run_dynamic

    args = newton_args(cfg, output)
    import warp as wp

    with wp.ScopedDevice(args.device):
        run_dynamic(args, record_state=recorder)
    return output / args.constitutive


if __name__ == "__main__":
    main()
