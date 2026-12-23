"""Start the opt-in study in an already provisioned, idle Docker twin."""

import json
import os
from pathlib import Path
import subprocess
import sys
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "digital-twin"))
from manage import GENERATED, TWIN, compose_command  # noqa: E402


def main():
    state = json.loads((GENERATED / "compose-state.json").read_text())

    def get(port, path):
        with urlopen(
            f"http://127.0.0.1:{state['TWIN_PORT_' + port]}{path}", timeout=4
        ) as r:
            return json.load(r)

    info = get("MONITOR", "/api/status")
    if (
        info["owner"]
        or info["fault"]
        or any(info["position_steps"])
        or get("EXPERIMENT", "/status")["state"] != "ready"
    ):
        raise SystemExit("Finish the current simulation and reset its motors first.")
    command = compose_command(state)
    if state["TWIN_MODEL_DEVICE"].startswith("cuda"):
        command += ["-f", str(TWIN / "gpu.yaml")]
    command += [
        "-f",
        str(Path(__file__).with_name("compose.yaml")),
        "up",
        "--no-build",
        "--force-recreate",
        "--wait",
    ]
    subprocess.run(command, cwd=ROOT, env={**os.environ, **state}, check=True)


if __name__ == "__main__":
    main()
