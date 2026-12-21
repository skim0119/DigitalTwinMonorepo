"""Download a closed staging file or session from spirob, then prune empty parents."""

import argparse
import errno
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
STAGING = ROOT / "data/staging"


def digest(path):
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def validate(name):
    if not all(re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]*", part)
               for part in name.split("/")):
        raise ValueError(f"Invalid staging path: {name!r}")


def snapshot(name):
    validate(name)
    target = STAGING / name
    if target.resolve() != target:
        raise ValueError("Refusing symlink in staging path")
    files = {}
    for path in [target, *sorted(target.rglob("*"))]:
        key = path.relative_to(STAGING).as_posix()
        validate(key)
        if path.is_symlink():
            raise ValueError(f"Refusing symlink: {key}")
        if path.is_dir():
            continue
        if not path.is_file():
            raise ValueError(f"Not a regular file: {key}")
        stat = path.stat()
        files[key] = [digest(path), stat.st_ino, stat.st_mtime_ns, stat.st_ctime_ns]
    if not files:
        raise ValueError("No recordings found")
    return files


def cleanup(name, expected):
    if snapshot(name) != expected:
        raise RuntimeError("Staging changed during transfer, keeping remote files")
    for key in expected:
        check = subprocess.run(["fuser", "-s", str(STAGING / key)], capture_output=True)
        if check.returncode != 1 or check.stderr:
            raise RuntimeError(f"Cannot confirm file is closed: {key}")
    target = STAGING / name
    directories = {target.parent}
    if target.is_dir():
        directories.add(target)
        directories.update(p for p in target.rglob("*") if p.is_dir())
    for key, info in expected.items():
        path = STAGING / key
        stat = path.lstat()
        if [stat.st_ino, stat.st_mtime_ns, stat.st_ctime_ns] != info[1:]:
            raise RuntimeError(f"File changed before cleanup: {key}")
        path.unlink()
    for directory in sorted(directories, key=lambda p: -len(p.parts)):
        while directory != STAGING:
            try:
                directory.rmdir()
            except OSError as error:
                if error.errno in (errno.ENOENT, errno.ENOTEMPTY):
                    break
                raise
            directory = directory.parent


def remote(name, expected=None):
    command = ["ssh", "-T", "spirob",
               "cd ~/spirob_py_code && flock -n ~/.spirob-experiment-hardware.lock "
               "python3 scripts/archive_staging.py --remote"]
    return subprocess.check_output(command, input=json.dumps([name, expected]), text=True)


def archive(name):
    validate(name)
    files = json.loads(remote(name))
    base = ROOT / "data/archives"
    base.mkdir(parents=True, exist_ok=True)
    folder = Path(tempfile.mkdtemp(prefix=Path(name).stem[:60] + "-", dir=base))
    print(f"Local archive: {folder}", flush=True)
    for key, info in files.items():
        validate(key)
        path = folder / key
        path.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["scp", "-q", "spirob:spirob_py_code/data/staging/" + key,
                        str(path)], check=True)
        if digest(path) != info[0]:
            raise RuntimeError(f"Checksum mismatch: {key}")
    (folder / "SHA256SUMS").write_text("".join(
        f"{info[0]}  {key}\n" for key, info in files.items()))
    remote(name, files)
    print(f"Verified and removed {len(files)} staged file(s)", flush=True)
    return folder


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", nargs="?", help="Path relative to data/staging/")
    parser.add_argument("--remote", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.remote:
        import sys
        name, expected = json.load(sys.stdin)
        if expected is None:
            print(json.dumps(snapshot(name)))
        else:
            cleanup(name, expected)
    elif args.name:
        archive(args.name)
    else:
        parser.error("Provide a staged file or session directory")
