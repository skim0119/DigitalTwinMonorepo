"""Standalone Viser controls for force and routed cable models."""

from pathlib import Path
import sys

import click

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "numeric-rigidlink"))

from simulation import build_simulation
from spirob.cli_support import VariadicCommand
from spirob.model_cli import model_options, resolve_model
from viewer.interactive import run_viewer


@click.command(cls=VariadicCommand)
@model_options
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
def main(port, no_debug_board, debug_board_host, debug_board_port, **model):
    """Open the live Newton tendon controls in Viser."""
    try:
        cfg = resolve_model(**model)
        run_viewer(
            build_simulation(cfg),
            port,
            config=cfg,
            panel_port=None if no_debug_board else debug_board_port,
            panel_host=debug_board_host,
        )
    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
        raise click.ClickException(str(exc)) from exc


if __name__ == "__main__":
    main()
