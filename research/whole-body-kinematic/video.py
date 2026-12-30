"""Save camera clips at 8 Mbps without changing their alignment to Motive."""

import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory


def probe(path):
    result = subprocess.run([
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
        "packet=pts:stream=width,height,time_base,color_range,color_space,bit_rate:stream_side_data=rotation",
        "-of", "json", str(path),
    ], capture_output=True, check=True)
    data = json.loads(result.stdout)
    stream = data["streams"][0]
    return stream, sorted(p["pts"] for p in data["packets"])


def encode(clip, dest):
    source, timestamps = probe(clip)
    scale = source["time_base"].split("/")[-1]
    with TemporaryDirectory(dir=dest.parent) as tmp:
        output = Path(tmp) / "output.mp4"
        command = [
            "ffmpeg", "-nostdin", "-loglevel", "error", "-xerror", "-noautorotate",
            "-i", str(clip), "-map", "0:v:0", "-map", "0:a?", "-c:a", "copy",
            "-c:v", "libx264", "-preset", "fast", "-threads", "4", "-b:v", "8M",
            "-fps_mode", "passthrough", "-enc_time_base", source["time_base"],
            "-passlogfile", str(Path(tmp) / "pass"),
        ]
        for key, option in (("color_range", "-color_range"), ("color_space", "-colorspace")):
            if key in source:
                command.extend([option, source[key]])
        subprocess.run([*command, "-pass", "1", "-f", "null", "-"], check=True)
        subprocess.run([*command, "-pass", "2", "-video_track_timescale", scale,
                        "-movflags", "+faststart", str(output)], check=True)
        saved, times = probe(output)
        keys = ("width", "height", "time_base", "color_range", "color_space", "side_data_list")
        if not times or times != timestamps or any(saved.get(k) != source.get(k) for k in keys):
            raise ValueError(f"Video timing or image settings changed for {clip}. Original retained.")
        bitrate = int(saved["bit_rate"])
        output.rename(dest)
        return bitrate
