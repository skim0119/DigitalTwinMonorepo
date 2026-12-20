"""Resolve one twin profile and run Docker Compose without host dependencies."""
import ipaddress
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from twin.config import load_settings

ROOT = Path(__file__).resolve().parent.parent
TWIN = ROOT / "digital-twin"
DATA = ROOT / "data"
GENERATED = DATA / "digital-twin" / ".generated"
TLS_DIR = Path.home() / ".config/spirob-twin/tls"
DEFAULT_PROFILE = TWIN / "settings.json"
PORT_NAMES = ("experiment", "debug_board", "monitor", "viewer")


def read_json(path):
    with path.open(encoding="utf-8") as stream:
        value = json.load(stream)
    if not isinstance(value, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return value


def profile_path(value):
    if not value:
        local = TWIN / "settings.local.json"
        return local if local.is_file() else DEFAULT_PROFILE
    # Preserve the previously documented container path for existing profiles.
    prefix = "/repo/digital-twin/"
    if value.startswith(prefix):
        return TWIN / value[len(prefix):]
    path = Path(value).expanduser()
    return path if path.is_absolute() else ROOT / path


def resolve_profile(path, environ):
    defaults = read_json(DEFAULT_PROFILE)
    profile = load_settings(path)
    default_runtime = defaults["runtime"]
    supplied = profile.get("runtime", {})
    if not isinstance(supplied, dict):
        raise ValueError("runtime must be an object")
    unknown = supplied.keys() - default_runtime.keys()
    if unknown:
        raise ValueError(f"Unknown runtime settings: {', '.join(sorted(unknown))}")
    runtime = {**default_runtime, **supplied}
    if not isinstance(runtime["ports"], dict):
        raise ValueError("runtime.ports must be an object")
    unknown_ports = runtime["ports"].keys() - set(PORT_NAMES)
    if unknown_ports:
        raise ValueError(f"Unknown port names: {', '.join(sorted(unknown_ports))}")
    runtime["ports"] = {**default_runtime["ports"], **runtime["ports"]}
    if type(runtime["experiment_keep_runs"]) is not int or runtime["experiment_keep_runs"] < 0:
        raise ValueError("runtime.experiment_keep_runs must be a nonnegative integer")
    ports = list(runtime["ports"].values())
    if any(type(port) is not int or not 1 <= port <= 65535 for port in ports) or len(set(ports)) != 4:
        raise ValueError("The four runtime ports must be distinct integers between 1 and 65535")
    try:
        address = ipaddress.ip_address(runtime["bind_host"])
    except (ValueError, TypeError):
        raise ValueError("runtime.bind_host must be an IP address") from None
    runtime["bind_host"] = str(address)
    for key, var in (("model_config", "TWIN_CONFIG"), ("device", "TWIN_DEVICE")):
        if environ.get(var):
            runtime[key] = environ[var]
        if not isinstance(runtime[key], str) or not runtime[key].strip():
            raise ValueError(f"runtime.{key} must be a nonempty string")

    numeric = ROOT / "numeric-rigidlink"
    model = Path(runtime["model_config"]).expanduser()
    if str(model).startswith("/repo/numeric-rigidlink/"):
        model = numeric / str(model)[len("/repo/numeric-rigidlink/"):]
    elif not model.is_absolute():
        if model.parts and model.parts[0] == "numeric-rigidlink":
            model = ROOT / model
        else:
            model = numeric / model
    model = model.resolve()
    if not model.is_relative_to(numeric.resolve()):
        raise ValueError("The model configuration must be inside numeric-rigidlink")
    config_file = model / "default.json" if model.is_dir() else model
    if not config_file.is_file():
        raise ValueError(f"Model configuration does not exist: {model}")
    runtime["model_config"] = model.relative_to(numeric.resolve()).as_posix()

    directory = runtime["recordings_dir"]
    if not isinstance(directory, str) or not directory.strip():
        raise ValueError("runtime.recordings_dir must be a nonempty path")
    recordings = Path(directory).expanduser()
    recordings = (recordings if recordings.is_absolute() else ROOT / recordings).resolve()
    if not recordings.is_relative_to(DATA.resolve()) or recordings == DATA.resolve():
        raise ValueError("Recordings must be in a folder under the repository's data/ directory")
    ignored = subprocess.run(["git", "check-ignore", "-q", "--no-index", "--", str(recordings / "run.json")],
                             cwd=ROOT, check=False)
    if ignored.returncode != 0:
        raise ValueError("The recordings directory must be Git-ignored")
    runtime["recordings_dir"] = str(recordings.relative_to(ROOT))
    profile["runtime"] = runtime
    return profile, recordings


def write_json_atomic(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            json.dump(data, stream, indent=2, allow_nan=False)
            stream.write("\n")
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    temporary.replace(path)


def compose_command(variables):
    command = ["docker", "compose", "--project-name", "digital-twin", "-f", str(TWIN / "compose.yaml")]
    if "TWIN_TLS_DIR" in variables:
        command += ["-f", str(TWIN / "https.yaml")]
    return command


def enable_https(variables):
    if not all((TLS_DIR / name).is_file() for name in ("viewer.pem", "viewer.key")):
        raise ValueError(f"Expected viewer.pem and viewer.key in {TLS_DIR}")
    if any(key.startswith("TWIN_PORT_") and port == "8443" for key, port in variables.items()):
        raise ValueError("Port 8443 is reserved for the HTTPS viewer")
    variables["TWIN_TLS_DIR"] = str(TLS_DIR)


def start(environ):
    settings, recordings = resolve_profile(profile_path(environ.get("TWIN_SETTINGS")), environ)
    runtime = settings["runtime"]
    recordings.mkdir(parents=True, exist_ok=True)
    generated = GENERATED / "settings.json"
    write_json_atomic(generated, settings)
    host = runtime["bind_host"]
    compose_host = f"[{host}]" if ":" in host else host
    variables = {
        "TWIN_SETTINGS_SOURCE": str(generated),
        "TWIN_RUNS_SOURCE": str(recordings),
        "TWIN_MODEL_CONFIG": runtime["model_config"],
        "TWIN_MODEL_DEVICE": runtime["device"],
        "TWIN_BIND_HOST": compose_host,
        **{f"TWIN_PORT_{key.upper()}": str(port) for key, port in runtime["ports"].items()},
    }
    if TLS_DIR.exists():
        enable_https(variables)
    environment = {**os.environ, **variables}
    command = compose_command(variables)
    if runtime["device"].startswith("cuda"):
        command += ["-f", str(TWIN / "gpu.yaml")]
    command += ["up", "--build", "--wait", "--force-recreate"]
    subprocess.run(command, env=environment, cwd=ROOT, check=True)
    write_json_atomic(GENERATED / "compose-state.json", variables)
    shown_host = "127.0.0.1" if host == "0.0.0.0" else "[::1]" if host == "::" else compose_host
    for name in ("viewer", "debug_board", "experiment"):
        print(f"{name.replace('_', ' ').title()}: http://{shown_host}:{runtime['ports'][name]}/", flush=True)
    if "TWIN_TLS_DIR" in variables:
        print("VR viewer: HTTPS on port 8443 (use the certificate hostname)", flush=True)
    print(f"GPIO monitor target: {shown_host}:{runtime['ports']['monitor']} (run stream-gpio-monitor separately)", flush=True)
    print(f"Recordings: {recordings}", flush=True)


def other(action):
    state = GENERATED / "compose-state.json"
    variables = read_json(state) if state.is_file() else {
        "TWIN_SETTINGS_SOURCE": os.devnull,
        "TWIN_RUNS_SOURCE": tempfile.gettempdir(),
        "TWIN_MODEL_CONFIG": "unused",
        "TWIN_MODEL_DEVICE": "cpu",
        "TWIN_BIND_HOST": "127.0.0.1",
        **{f"TWIN_PORT_{key.upper()}": str(index + 1) for index, key in enumerate(PORT_NAMES)},
    }
    if action == "https":
        if not state.is_file():
            raise ValueError("Start the twin before adding HTTPS")
        enable_https(variables)
        command = compose_command(variables) + ["up", "--no-deps", "--wait", "--force-recreate", "https"]
        subprocess.run(command, env={**os.environ, **variables}, cwd=ROOT, check=True)
        write_json_atomic(state, variables)
        return
    command = compose_command(variables) + (["down"] if action == "stop" else ["logs", "-f"])
    subprocess.run(command, env={**os.environ, **variables}, cwd=ROOT, check=True)


def main():
    if len(sys.argv) != 2 or sys.argv[1] not in ("start", "stop", "logs", "https"):
        raise SystemExit("Usage: python3 digital-twin/manage.py {start|stop|logs|https}")
    try:
        if sys.argv[1] == "start":
            start(os.environ)
        else:
            other(sys.argv[1])
    except (OSError, TypeError, ValueError, KeyError, subprocess.CalledProcessError) as error:
        raise SystemExit(f"Digital twin setup failed: {error}") from None


if __name__ == "__main__":
    main()
