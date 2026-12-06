# Live case-12 MPC

The workstation runs the archived sliding-fit model. Each decision uses the measured tip-minus-base world translation in mm, the current six commanded forces and recent measured load history in native motor order. The observer advances at 60 Hz with four material substeps, using the load sampled at the end of each feedback interval. Its initial material state assumes an unloaded straight arm. Simulated single-tendon pulls are aligned to the six measured horizontal creep directions by orthogonal least squares. The registration assumes the same mocap world axes and mount as the calibration. The target plane is 258.6 mm below the base. L2 is optional and does not enter the tip tracking objective.

Run the local integration check from the checkout root:

    (cd research/circle-control && ../../.venv/bin/python -m unittest test_case12_live)

For a future hardware trial, start the planner on the workstation and wait for “Planner ready”:

    .venv/bin/python research/circle-control/case12_planner.py --path figure-eight

In a second workstation terminal, the following command opens the tunnel **and starts actuation**. Use it only when the arm is available. The circle uses the same command with the planner's path set to circle.

    ssh -o ExitOnForwardFailure=yes -R 127.0.0.1:8765:127.0.0.1:8765 spirob 'bash -c "source ~/ros2_spirob_ws/install/setup.bash && cd ~/spirob_py_code && exec .venv/bin/python research/circle-control/case12_pi.py --data ~/mpc-trials"'

The Pi keeps the hardware lock and refreshes its 200 ms force-command lifetime independently. It requests plans at up to 4 Hz with one outstanding solve. It aborts on lost feedback, invalid or over-limit loads, refresh gaps, bad replies or a plan older than 750 ms measured from the Pi request. Commands slew at 0.55 kgf/s between 0.10 and 1.25 kgf per motor. The trial logs commands, loads, tip position and timestamped planner replies to JSONL. Restart the planner for each trial.
