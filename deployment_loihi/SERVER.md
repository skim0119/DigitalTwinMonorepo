# Laptop experiment with Kapoho Bay

The laptop runs the 20-link simulation. Use the server's own Python client and binary protocol over an SSH tunnel. There is no NxSDK requirement on the laptop, no physical motor interface and no server source deployment.

## Setup

Work in `deployment_loihi/`. The local checkout already contains the two client files, isolated environment, compiled plant and private token placeholder. For a fresh checkout on the Mac, use Python 3.11, a C++17 compiler and an SSH alias named `loihi`.

```sh
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -r requirements-server.in
make clients
(umask 077; test -e .env || cp .env.example .env)
make check-server
```

Put the token in the local `.env` after `LOIHI_TOKEN=`. The client reads the file directly without interpolation. The secret, copied client modules, recordings and build directory are ignored by Git. Keep the SSH tunnel running. If a new tunnel is needed, run this in a separate terminal.

```sh
ssh -N -o ExitOnForwardFailure=yes -o ServerAliveInterval=30 -L 127.0.0.1:8765:127.0.0.1:8765 loihi
```

## Run sequence

Use an available board session. Each remote command loads and initializes one network, starts level 3 logging, starts a session, then stops the session and logging and closes the socket. The laptop deliberately leaves server shutdown to the operator. A timeout ends the run without retry because a timed-out step may have advanced the circuit.

```sh
make arm
.venv/bin/python -c 'from client_session import connect; print(connect().status())'
.venv/bin/python test_loihi.py
.venv/bin/python arm_client.py --driver shadow --case middle
```

- `make arm` runs passive, smooth and fast sensory controls locally.
- `test_loihi.py` sends the 100 supplied constant test vectors to `recurrent_lif`.
- Shadow mode sends 600 genuine simulated gauge residual vectors to `recurrent_lif`. The local fast controller continues driving the arm. Outputs from the server are recorded for communication testing only.
- Local results are under `build/server/trial-*/`. JSON lines contain session, sequence, source sequence, network tick, measurement vector, response, payout and client round trip. The summary records the server log name, median, p99, maximum and number over 10 ms. Logging remains on the server until explicitly retrieved. Use `connect().download_log(name, destination)` from Python with a fresh destination.
- These are logical 100 Hz sweeps, paced with a nominal 10 ms period. The 100 ms failure timeout allows latency measurement. Do not interpret a completed run as a real-time deadline guarantee.

## Contract for the server agent

The additional network name `spirob_sensory_ei` is proposed. Enable the following **only after** the server agent confirms this network, its calibration and zero pipeline lag. This client does not install the network.

```sh
.venv/bin/python arm_client.py --driver closed --case clear
.venv/bin/python arm_client.py --driver closed --case distal
.venv/bin/python arm_client.py --driver closed --case middle
```

1. Initialize phase zero, warm the autonomous 120-cell CPG and four-pole decoder for 2,400 logical 2.5 ms steps with no reflex input. Start sequence zero on the next lap. Use the six motor azimuths 0°, 60°, …, 300°.
2. Receive six signed measured-minus-free tension errors in N. The laptop applies the two-sample age, including zeros for sequences 0 and 1. Use the phase at the end of tick i−2 for projection. Do not add another two ticks of delay.
3. Follow the [sensory circuit](../numeric-rigidlink/research/adaptive-compliance/SENSORY.md) and the [shared reference implementation](../numeric-rigidlink/research/sofa-compliance/controller.cpp), mode 23. Perform one sensory and E–I update, then four CPG and motor filter updates. Return the final six shortening commands in mm and signed payout in mm. Report the current request as source sequence, increment the network tick once per accepted request and preserve state across the 600 steps.
4. The laptop holds these six commands for four rigid-link mechanical substeps. This 100 Hz interface differs from the paper's continuous 400 Hz commands. All local comparators use the same hold and a new free template. The FEM solver is never run. The sphere radius is 14 mm and the two centers match the numerical benchmark. The local test feeds the reference commands back through a mock session and checks every subsequent sensor sample and arm output. This verifies the client loop only.

A server exposing only `recurrent_lif` supports the communication and shadow tests. A missing research network or a delayed reply must be investigated before interpreting closed-loop results.
