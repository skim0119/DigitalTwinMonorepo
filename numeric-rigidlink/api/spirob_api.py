"""Headless, lockstep HTTP control for the force-driven SpiRob."""

from __future__ import annotations

import argparse
from contextlib import asynccontextmanager
from typing import Annotated

import numpy as np
import uvicorn
import warp as wp
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, FiniteFloat

from simulation import build_simulation
from solvers.rollout import branch_from, tips
from spirob.config import load_config
from spirob.geometry import MAX_TENDON_FORCE_N
from spirob.paths import CONFIGS


class ForceCommand(BaseModel):
    forces_n: list[FiniteFloat]
    frames: int = Field(default=1, strict=True, ge=1, le=60)


class StepCommand(ForceCommand):
    expected_tick: int = Field(strict=True, ge=0)


class RolloutCommand(BaseModel):
    expected_tick: int = Field(strict=True, ge=0)
    candidates: list[Annotated[list[ForceCommand], Field(min_length=1)]] = Field(
        min_length=1
    )


def create_app(device=None, num_tendon=None, ramp_time=None, *, config=CONFIGS):
    cfg = load_config(config)
    if cfg.get("actuation", {}).get("mode", "force") != "force":
        raise ValueError("The lockstep force API accepts prescribed tension only")
    if device is not None:
        cfg["solver"]["device"] = device
    if num_tendon is not None:
        cfg["robot"]["num_tendon"] = num_tendon
    if ramp_time is not None:
        cfg["robot"]["ramp_time"] = ramp_time
    device = cfg["solver"]["device"]

    @asynccontextmanager
    async def lifespan(app):
        with wp.ScopedDevice(device):
            app.state.robot = build_simulation(cfg)
        app.state.branch = None
        app.state.tick = 0
        yield

    app = FastAPI(title="SpiRob simulation", lifespan=lifespan)

    def observe(robot, tick, index=0, xyz=None):
        tip = tips(robot)[index] if xyz is None else xyz
        return {
            "tick": tick,
            "sim_time_s": robot.sim_time,
            "frame_dt_s": robot.frame_dt,
            "ramp_time_s": robot.ramp_time,
            "tip_xyz_m": tip.tolist(),
            "applied_forces_n": robot.applied_tensions.reshape(robot.worlds, -1)[
                index
            ].tolist(),
            "tendon_angles_deg": np.degrees(
                robot.tendon_angles[np.argsort(cfg["mechanics"]["tendon_order"])]
                if "tendon_order" in cfg["mechanics"]
                else robot.tendon_angles
            ).tolist(),
            "max_force_n": MAX_TENDON_FORCE_N,
        }

    # Calls run on one event loop with no await inside a state transaction.
    @app.get("/state")
    async def state():
        return observe(app.state.robot, app.state.tick)

    def validate_forces(command):
        num_tendon = len(app.state.robot.tendon_angles)
        if len(command.forces_n) != num_tendon or any(
            not 0.0 <= force <= MAX_TENDON_FORCE_N for force in command.forces_n
        ):
            raise HTTPException(
                422, f"Provide {num_tendon} forces in [0, {MAX_TENDON_FORCE_N}] N"
            )

    def check_tick(expected_tick):
        if expected_tick != app.state.tick:
            raise HTTPException(409, "State changed. Read /state before stepping.")

    @app.post("/step")
    async def step(command: StepCommand):
        validate_forces(command)
        check_tick(command.expected_tick)
        targets = np.asarray(command.forces_n)
        with wp.ScopedDevice(device):
            for _ in range(command.frames):
                app.state.robot.advance_frame(targets)
                app.state.tick += 1
        return observe(app.state.robot, app.state.tick)

    @app.post("/rollout")
    async def rollout(command: RolloutCommand):
        check_tick(command.expected_tick)
        for sequence in command.candidates:
            for action in sequence:
                validate_forces(action)

        sequences = command.candidates
        trajectories = [[] for _ in sequences]
        boundaries = [np.cumsum([action.frames for action in seq]) for seq in sequences]
        with wp.ScopedDevice(device):
            branch = branch_from(app.state.robot, len(sequences), app.state.branch)
            app.state.branch = branch
            for frame in range(1, max(b[-1] for b in boundaries) + 1):
                targets = np.asarray(
                    [
                        seq[min(len(seq) - 1, len(out))].forces_n
                        for seq, out in zip(sequences, trajectories)
                    ]
                )
                branch.advance_frame(targets.reshape(branch.applied_tensions.shape))
                finished = [i for i, b in enumerate(boundaries) if frame in b]
                if finished:
                    xyz = tips(branch)
                    for i in finished:
                        trajectories[i].append(
                            observe(branch, command.expected_tick + frame, i, xyz[i])
                        )
        return {"base_tick": command.expected_tick, "trajectories": trajectories}

    @app.post("/reset")
    async def reset():
        with wp.ScopedDevice(device):
            app.state.robot.reset()
        # Keep the revision monotonic so commands issued before reset stay stale.
        app.state.tick += 1
        return observe(app.state.robot, app.state.tick)

    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", default=CONFIGS, help="Newton simulation configuration"
    )
    parser.add_argument("--device", help="cpu or cuda:0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--num-tendon", type=int)
    parser.add_argument("--ramp-time", type=float)
    args = parser.parse_args()
    uvicorn.run(
        create_app(args.device, args.num_tendon, args.ramp_time, config=args.config),
        host="127.0.0.1",
        port=args.port,
    )


if __name__ == "__main__":
    main()
