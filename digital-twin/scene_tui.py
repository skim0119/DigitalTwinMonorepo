"""Edit the running Docker twin over SSH. Changes reset the idle simulated arm."""
import argparse
import base64
from concurrent.futures import Future, TimeoutError
import json
from pathlib import Path
import socket
import socketserver
import subprocess
import sys
import threading


# Linux abstract socket scoped to this container's network namespace.
ADDRESS = "\0spirob-scene"
LIMIT = 24 * 1024**2


def serve_scene(stack, editor):
    class Handler(socketserver.StreamRequestHandler):
        def handle(self):
            self.connection.settimeout(15)
            future = Future()
            try:
                data = self.rfile.read(LIMIT + 1)
                if len(data) > LIMIT:
                    raise ValueError("Scene input exceeds 24 MiB")
                editor.pending.put(("cli", (json.loads(data), future)))
                response = future.result(timeout=120)
            except TimeoutError:
                if future.cancel():
                    response = {"error": "Scene request timed out before processing"}
                else:
                    response = {"error": "Still applying scene. Check with list."}
            except Exception as error:
                response = {"error": str(error)}
            self.wfile.write(json.dumps(response).encode())

    server = stack.enter_context(socketserver.UnixStreamServer(ADDRESS, Handler))
    worker = threading.Thread(target=server.serve_forever, daemon=True)
    worker.start()
    stack.callback(worker.join)
    stack.callback(server.shutdown)


def exchange(data):
    """Run inside the container. Only JSON crosses the socket."""
    with socket.socket(socket.AF_UNIX) as client:
        client.settimeout(150)
        client.connect(ADDRESS)
        client.sendall(data)
        client.shutdown(socket.SHUT_WR)
        with client.makefile("rb") as reply:
            return json.load(reply)


def parse_request(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("host", help="SSH host, or 'local' for local Docker")
    parser.add_argument("--presets", type=Path, help="Use a saved scene JSON as the terminal palette")
    commands = parser.add_subparsers(dest="action")
    commands.add_parser("tui", help="Open the persistent scene controls (default)")
    commands.add_parser("list", help="Show applied objects")
    commands.add_parser("remove").add_argument("name")
    commands.add_parser("load", help="Replace the scene from JSON").add_argument("file", type=Path)
    for kind in ("box", "sphere", "cylinder", "capsule", "mesh"):
        cmd = commands.add_parser(kind, help="Add or update by name")
        cmd.add_argument("--name", default=kind)
        cmd.add_argument("--at", nargs=3, type=float, default=[35, 0, -180], metavar=("X", "Y", "Z"))
        cmd.add_argument("--rotate", nargs=3, type=float, default=[0, 0, 0], metavar=("RX", "RY", "RZ"))
        cmd.add_argument("--contact", action=argparse.BooleanOptionalAction, default=kind != "mesh")
        cmd.add_argument("--friction", type=float, default=.4)
        if kind == "mesh":
            cmd.add_argument("file", type=Path)
            cmd.add_argument("--mm-per-unit", type=float, default=1.)
            cmd.add_argument("--hull", action="store_true")
        elif kind == "box":
            cmd.add_argument("--size", nargs=3, type=float, default=[30, 60, 60], metavar=("X", "Y", "Z"))
        else:
            cmd.add_argument("--radius", type=float, default=15.)
            if kind != "sphere":
                cmd.add_argument("--height", type=float, default=100.)
    args = parser.parse_args(argv)
    if args.action in (None, "tui"):
        return args.host, {"action": "tui", "presets": args.presets}
    if args.action == "list":
        return args.host, {"action": "list"}
    if args.action == "remove":
        return args.host, {"action": "remove", "name": args.name}
    if args.action == "load":
        return args.host, {"action": "load", "scene": json.loads(args.file.read_bytes())}
    item = dict(kind=args.action.title(), name=args.name, position_mm=args.at,
                rotation_deg=args.rotate, contact=args.contact, friction=args.friction)
    for dim in ("size", "radius", "height"):
        if hasattr(args, dim):
            item[dim + "_mm"] = getattr(args, dim)
    if args.action == "mesh":
        ext = args.file.suffix[1:].upper()
        if ext not in ("OBJ", "STL") or args.file.stat().st_size > 8 * 1024**2:
            parser.error("Expected an STL or OBJ up to 8 MiB")
        item.update(kind=ext, mm_per_unit=args.mm_per_unit,
                    proxy="Convex hull" if args.hull else "Bounding box",
                    mesh_base64=base64.b64encode(args.file.read_bytes()).decode())
    return args.host, {"action": "put", "object": item}


def relay_command(host, mode):
    command = ["docker", "exec", "-i", "digital-twin-twin-1", "python", "-m", "scene_tui", mode]
    if host != "local":
        command = ["ssh", "-T", "-o", "ConnectTimeout=6", "--", host, *command]
    return command


def main(argv):
    if argv == ["--stream"]:
        # One SSH/Docker session per terminal. Release the twin socket after each request.
        for line in sys.stdin.buffer:
            print(json.dumps(exchange(line.rstrip(b"\n"))), flush=True)
        return
    if argv == ["--relay"]:
        result = exchange(sys.stdin.buffer.read(LIMIT + 1))
        if "error" in result:
            raise SystemExit(result["error"])
        print(json.dumps(result, indent=2))
        return
    host, request = parse_request(argv)
    if request["action"] == "tui":
        from scene_panel import run
        return run(host, relay_command(host, "--stream"), request["presets"])
    command = relay_command(host, "--relay")
    data = json.dumps(request, allow_nan=False, separators=(",", ":")).encode()
    if len(data) > LIMIT:
        raise ValueError("Scene input exceeds 24 MiB")
    raise SystemExit(subprocess.run(command, input=data).returncode)


if __name__ == "__main__":
    try:
        main(sys.argv[1:])
    except (OSError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc
