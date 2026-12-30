"""Save camera clips at 8 Mbps without changing their alignment to Motive."""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from threading import Lock


# One background transcode per workstation process, independent of the camera API.
worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="video")
lock = Lock()
status = dict(pending=0, completed=0, failed=0, error=None)


def progress():
    with lock:
        return status.copy()


def enqueue(folder):
    folder = folder.resolve()
    with lock:
        status["pending"] += 1
    return worker.submit(_process, folder)


def _process(folder):
    errors = []
    try:
        path = folder / "session.json"
        meta = json.loads(path.read_text())
        for camera, take in meta["takes"].items():
            try:
                clip = folder / take["file"]
                if clip.is_symlink() or clip.resolve().parent != folder / "video":
                    raise ValueError("Invalid recording path")
                take["saved_bps"] = encode(clip, clip)
                take["encoding"] = "completed"
            except Exception as exc:
                take.update(encoding="failed", encodingError=str(exc))
                errors.append(f"{camera}: {exc}")
        meta["encoding"] = "failed" if errors else "completed"
        temp = folder / ".encoding.tmp"
        temp.write_text(json.dumps(meta, allow_nan=False, indent=2))
        temp.replace(path)
        event = dict(session=meta["session"], time=datetime.now(timezone.utc).isoformat(),
                     encoding=meta["encoding"], takes=meta["takes"])
        with (folder.parents[1] / "video_encoding.jsonl").open("a") as log:
            log.write(json.dumps(event) + "\n")
    except Exception as exc:
        errors.append(str(exc))
    finally:
        with lock:
            status["pending"] -= 1
            status["failed" if errors else "completed"] += 1
            if errors:
                status["error"] = folder.name + " · " + " · ".join(errors)
                print(status["error"], flush=True)


def probe(path):
    result = subprocess.run([
        "taskpolicy", "-b", "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
        "packet=pts:stream=width,height,time_base,color_range,color_space,bit_rate:stream_side_data=rotation",
        "-of", "json", str(path),
    ], capture_output=True, check=True, timeout=120)
    data = json.loads(result.stdout)
    stream = data["streams"][0]
    return stream, sorted(p["pts"] for p in data["packets"])


def encode(clip, dest):
    original = clip.stat()
    source, timestamps = probe(clip)
    scale = source["time_base"].split("/")[-1]
    with TemporaryDirectory(dir=dest.parent) as tmp:
        output = Path(tmp) / "output.mp4"
        command = [
            "taskpolicy", "-b", "ffmpeg", "-nostdin", "-loglevel", "error", "-xerror",
            "-threads", "2", "-noautorotate",
            "-i", str(clip), "-map", "0:v:0", "-map", "0:a?", "-c:a", "copy",
            "-c:v", "h264_videotoolbox", "-allow_sw", "0", "-b:v", "8M",
            "-fps_mode", "passthrough", "-enc_time_base", source["time_base"],
        ]
        for key, option in (("color_range", "-color_range"), ("color_space", "-colorspace")):
            if key in source:
                command.extend([option, source[key]])
        subprocess.run([*command, "-video_track_timescale", scale,
                        "-movflags", "+faststart", str(output)], check=True, timeout=1800)
        saved, times = probe(output)
        keys = ("width", "height", "time_base", "color_range", "color_space", "side_data_list")
        if not times or times != timestamps or any(saved.get(k) != source.get(k) for k in keys):
            raise ValueError(f"Video timing or image settings changed for {clip}. Original retained.")
        bitrate = int(saved["bit_rate"])
        current = clip.stat()
        if (original.st_ino != current.st_ino or original.st_size != current.st_size
                or original.st_mtime_ns != current.st_mtime_ns):
            raise ValueError(f"Video changed during encoding: {clip}")
        output.replace(dest)
        return bitrate
