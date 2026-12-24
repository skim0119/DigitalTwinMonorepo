"""Laptop-only recording control. No camera dependencies in the client."""

import json
from pathlib import Path
import socket

SOCKET = Path.home() / ".spirob-camera.sock"


def request(action, session=None):
    with socket.socket(socket.AF_UNIX) as sock:
        sock.settimeout(15)
        sock.connect(str(SOCKET))
        sock.sendall(json.dumps(dict(action=action, session=session)).encode() + b"\n")
        with sock.makefile() as stream:
            reply = json.loads(stream.readline())
    if "error" in reply:
        raise RuntimeError(reply["error"])
    return reply
