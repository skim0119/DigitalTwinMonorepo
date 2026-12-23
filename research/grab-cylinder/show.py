"""Optional, simulated-only session in the existing digital twin viewer."""

from threading import Event
import json
import logging
import time

import numpy as np
from policy import DEMO, FPS, observe, passed, run, schedule, summary
from target import sample
from plant import Arm
from environment import scene_data
from instrumentation import Plant
from rotations import rotate
from solvers.vfp import VFP
from spirob.config import load_config
from spirob.paths import CONFIGS


class ContactArm(VFP):
    """Feed the study integrator through the twin's virtual motor and mocap stack."""

    def __init__(self, target):
        self.engine = Arm(target)
        super().__init__(load_config(CONFIGS / "vfp.json"))

    def reset(self):
        super().reset()
        self.engine.reset()
        self.previous = np.zeros(6)
        self.normal = np.zeros(20)
        self.frame = 0

    def advance_frame(self):
        ramp = (
            self.previous
            + (self.applied_tensions - self.previous) * np.arange(1, 5)[:, None] / 4
        )
        poses, loads = self.engine.advance(ramp, stride=4)
        self.ends[:] = poses[0]
        self.normal = loads[0]
        self.previous = self.applied_tensions.copy()
        self.frame += 1
        self.sim_time = self.frame / FPS
        q = self.state_0.body_q.numpy()
        q[:] = self.ends
        q[:, :3] -= rotate(self.ends[:, 3:], self.offset)


def trial(view, editor, display, selector, base, stopping, process_board):
    target = sample(47)
    # Install the same scene on the ordinary twin for return to manual mode.
    editor.command(dict(action="load", scene=scene_data([target])), False)
    preview = run(target, DEMO, motor=base.settings)
    report = summary(preview)
    if not passed(report):
        raise RuntimeError(f"Wrap verification failed: {report}")
    logging.info("Cylinder verification %s", json.dumps(report))
    robot = ContactArm(target)
    model = Plant(robot, base.settings, base.motor_mapping)
    positions, rates = schedule(DEMO, base.settings)
    server = view.server
    mocap, shared = display.mocap, display.shared
    view.robot = mocap.robot = robot
    selector.choice.disabled = True
    selector.choice.visible = selector.apply.visible = False
    selector.status.content = (
        "**VFP · 2026-12-20**  \nStudy with inertia and cylinder contact"
    )
    old_target, old_zoom = view.view_target, view.view_zoom.value
    view.view_target = np.array([0.024, 0.025, -0.127])
    view.view_zoom.value = 1.55
    view.reset_view()
    panel = server.gui.add_folder("Cylinder grasp", order=-2000)
    leave, restart = Event(), Event()
    with panel:
        status = server.gui.add_markdown("Preparing simulated arm…")
        play = server.gui.add_button("Replay grasp and release", color="green")
        play.on_click(lambda _: restart.set())
        release = server.gui.add_button("Continue to release", visible=False)
        release.on_click(lambda _: setattr(view.paused, "value", False))
        server.gui.add_markdown(
            f"**Fixed cylinder** · R {target.radius_mm:g} mm · {target.height_mm:g} mm long  \n"
            "VFP · dynamic contact · simulation only"
        )
        server.gui.add_button("Exit study to twin controls").on_click(
            lambda _: leave.set()
        )
    points = server.scene.add_point_cloud(
        "/study/contact",
        np.zeros((1, 3), np.float32),
        (252, 45, 104),
        point_size=0.004,
        point_shape="circle",
        visible=False,
    )
    view.reset_button.visible = False
    view.paused.value = False
    final_hold = round(3.3 * FPS)
    cycles = 0
    automatic = True
    deadline = time.monotonic()
    wait_until = deadline + 3
    last_client = deadline
    last_update = 0.0
    last_sim = 0.0
    view.plot_history.clear()
    try:
        while not stopping.is_set() and not leave.is_set():
            now = time.monotonic()
            if server.get_clients():
                last_client = now
            elif now - last_client > 300:
                break
            process_board()
            editor.process(True)
            if restart.is_set() or (
                robot.frame == len(positions) and automatic and now >= wait_until
            ):
                if restart.is_set():
                    automatic = False
                    restart.clear()
                robot.reset()
                model.reset()
                mocap.pending.clear()
                view.plot_history.clear()
                view.paused.value = False
                wait_until = now
                last_sim = 0.0
            i = robot.frame
            moving = i < len(positions) and not view.paused.value and now >= wait_until
            if moving:
                loads = model.advance(i / FPS, positions[i])
                # Each frame must agree with the independent batched path.
                if not np.allclose(
                    robot.ends, preview["poses"][4 * i + 3], atol=1.0e-7
                ):
                    raise RuntimeError(f"Streaming pose diverged at frame {i}")
                with shared.lock:
                    shared.true_kgf = loads
                    shared.steps = positions[i]
                    shared.rate = rates[i]
                if robot.frame == final_hold:
                    logging.info(
                        "Cylinder hold cycle %d, clients %d, loaded links %s",
                        cycles + 1,
                        len(server.get_clients()),
                        (np.flatnonzero(robot.normal > 0.08) + 1).tolist(),
                    )
                    if automatic and cycles >= 2:
                        view.paused.value = True
                        automatic = False
                if robot.frame == len(positions):
                    cycles += 1
                    logging.info(
                        "Cylinder cycle %d released, all %d frames matched",
                        cycles,
                        robot.frame,
                    )
                    wait_until = now + 1.5
            mocap.update(now)
            if (moving and robot.frame % 2 == 0) or now - last_update >= 0.2:
                t = robot.sim_time
                hit = robot.engine.surface(robot.ends[None])
                stats = observe(target, robot.ends[None], robot.normal[None], hit)
                active = stats["active"][0]
                points.visible = bool(active.any())
                if points.visible:
                    points.points = hit[0, active, :3].astype(np.float32)
                span = stats["span_deg"][0]
                phase = (
                    "Approach"
                    if t < 1.55
                    else "Wrap"
                    if t < 2.4
                    else "Hold"
                    if t <= 3.4
                    else "Release"
                    if t < 5
                    else "Clear"
                    if stats["gap_mm"].min() > 5
                    else "Unloading"
                )
                status.content = (
                    f"**{phase}** · {t:.2f} s  \n"
                    f"Loaded links **{active.sum()}** · Contact arc **{span:.0f}°**"
                )
                release.visible = bool(view.paused.value and 2.4 <= t <= 3.4)
                if t != last_sim:
                    view.record_response()
                view.render()
                # The force plot carries magnitudes. Keep tendons thin enough
                # to see the contact surface even during the closing pulse.
                for line in view.tendon_lines:
                    line.thickness = 1.5
                editor.render()
                with shared.lock:
                    shared.realtime_factor = max(
                        0.0, (t - last_sim) / max(0.001, now - last_update)
                    )
                    if not moving:
                        shared.rate = np.zeros(6)
                if robot.frame % 6 == 0 or not moving:
                    display.update()
                last_sim, last_update = t, now
            deadline = max(deadline + 1 / FPS, time.monotonic() - 0.05)
            stopping.wait(max(0, deadline - time.monotonic()))
    finally:
        panel.remove()
        points.remove()
        selector.choice.visible = selector.apply.visible = True
        view.reset_button.visible = True
        view.paused.value = False
        view.view_target, view.view_zoom.value = old_target, old_zoom
        view.reset_view()


if __name__ == "__main__":
    from twin.__main__ import main

    main(study=trial)
