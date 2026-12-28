"""Opt-in laptop recording through XRScope's loopback API."""

from contextlib import contextmanager
import json
import os
import time
from urllib.parse import urlencode
from http.client import HTTPConnection


def request(action="", camera=None, savepath=None):
    query = {} if camera is None else {"camera": camera}
    if action == "start":
        query["bake"] = "false"
        if savepath is not None:
            query["savepath"] = str(savepath)
    path = "/api/recording" + ("/" + action if action else "") + "?" + urlencode(query)
    conn = HTTPConnection(
        "127.0.0.1", int(os.environ.get("XRK_PORT", "8731")), timeout=2
    )
    try:
        conn.request("POST" if action else "GET", path)
        res = conn.getresponse()
        data = json.loads(res.read())
        if res.status != 200:
            raise RuntimeError(data.get("error", "XRKineScope request failed"))
        return data
    except (OSError, ValueError) as exc:
        raise RuntimeError(
            "Can't reach XRKineScope. Start it locally or switch video off."
        ) from exc
    finally:
        conn.close()


def available():
    cameras = request()["cameras"]
    if not cameras:
        raise ValueError(
            "No XRKineScope cameras connected. Connect a camera or switch video off."
        )
    if any(c["recording"] or c.get("saving") for c in cameras):
        raise ValueError("XRKineScope is busy. Finish saving before continuing.")
    return sorted(c["id"] for c in cameras)


@contextmanager
def record(job, savepath=None):
    ids = job.get("xrkinescope", [])
    if not ids:
        yield None
        return
    if available() != ids:
        raise ValueError("XRKineScope cameras changed. Check equipment again.")
    takes = {}
    errors = []
    try:
        for cam in ids:
            reply = request("start", cam, savepath) if savepath else request("start", cam)
            if not reply["changed"]:
                raise RuntimeError(f"{cam} did not start a new recording")
            takes[cam] = dict(requested_ms=reply["serverDate"])
            if savepath and not reply.get("customDestination"):
                raise RuntimeError("Restart XRKineScope with recording folder support.")
        end = time.monotonic() + 5
        while True:
            status = {c["id"]: c for c in request()["cameras"]}
            if all(status.get(c, {}).get("recording") for c in ids):
                for cam in ids:
                    takes[cam]["takeId"] = status[cam].get("takeId")
                break
            if time.monotonic() > end:
                raise RuntimeError(
                    "XRKineScope did not confirm recording. Check the cameras."
                )
            time.sleep(0.1)
        job["xr_takes"] = takes
        yield errors
    finally:
        for cam, info in takes.items():
            try:
                current = request(camera=cam)
                if info.get("takeId") and current.get("takeId") != info["takeId"]:
                    raise RuntimeError("Take changed")
                if not request("stop", cam)["changed"]:
                    raise RuntimeError("Recording already ended")
            except Exception as exc:
                errors.append(f"Check {cam} recording · {exc}")
        if errors:
            print(*errors, sep="\n")
