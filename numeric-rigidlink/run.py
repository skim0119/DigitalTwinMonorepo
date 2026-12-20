"""Batch simulation, fitted replay, and state videos."""

from pathlib import Path

import click

from simulation import newton_args
from spirob.cli_support import VariadicCommand
from spirob.config import save_config, validate_runtime
from spirob.model_cli import model_options, resolve_model
from spirob.paths import OUTPUT


@click.command(cls=VariadicCommand)
@model_options
@click.option("--duration", type=click.FloatRange(min=0, min_open=True))
@click.option(
    "--input", "--actuation", "input_path", type=click.Path(exists=True, path_type=Path)
)
@click.option(
    "--scene",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="Scene JSON from the twin.",
)
@click.option("--output", type=click.Path(path_type=Path))
@click.option("--usd/--no-usd", default=None, help="Record a Newton batch animation.")
@click.option("--plots/--no-plots", default=True, help="Save summary plots.")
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
    duration,
    input_path,
    scene,
    output,
    usd,
    plots,
    states,
    video,
    video_fps,
    speed,
    **model,
):
    """Run SpiRob with modular elasticity, viscoelasticity, and optional plasticity."""
    try:
        cfg = resolve_model(**model)
        if duration is not None:
            cfg["run"]["duration"] = duration
        if input_path:
            cfg["run"]["input"] = str(input_path)
        if usd is not None:
            cfg["run"]["usd"] = usd
        assets = ()
        if scene:
            from environment import load_scene

            assets = load_scene(scene.read_bytes())
        destination = output or Path(cfg["run"].get("output", OUTPUT))
        destination.mkdir(parents=True, exist_ok=True)
        run_configuration(
            cfg,
            destination,
            states=states or video,
            video=video,
            fps=video_fps,
            speed=speed,
            assets=assets,
            plots=plots,
        )
    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
        raise click.ClickException(str(exc)) from exc


def run_configuration(
    cfg, output, *, states=True, video=False, fps=15, speed=4.0, assets=(), plots=True
):
    validate_runtime(cfg)
    from spirob.recording import StateRecorder

    recorder = StateRecorder() if states or video else None
    prefix = _run_newton(cfg, output, recorder, assets, plots)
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


def _run_newton(cfg, output, recorder, assets, plots):
    from solvers.newton_replay import run_dynamic

    args = newton_args(cfg, output)
    args.assets = assets
    import warp as wp

    with wp.ScopedDevice(args.device):
        run_dynamic(args, record_state=recorder, plots=plots)
    return output / args.constitutive


if __name__ == "__main__":
    import sys

    # Backward compatibility for the original viewer command.
    if "--interactive" in sys.argv[1:]:
        sys.argv.remove("--interactive")
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "digital-twin"))
        from standalone import main
    main()
