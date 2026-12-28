"""Read-only GPU telemetry while a browser search is active."""

from contextlib import contextmanager
import subprocess
import threading

import twin_compute


# The viewer and the search can use the same device. Attribute only the
# current user's planner container processes to the planner column.
QUERY = """
nvidia-smi --query-gpu=index,utilization.gpu --format=csv,noheader,nounits || exit 1
echo PROCESSES
docker top "spirob-planner-$(id -u)" -eo pid 2>/dev/null
echo ACTIVITY
nvidia-smi pmon -s u -c 1
"""


def sample(host):
    command = ["ssh", "-T", "-oBatchMode=yes", "-oConnectTimeout=3",
               "-oStrictHostKeyChecking=yes", "-oClearAllForwardings=yes",
               "-oForwardAgent=no", host, QUERY]
    data = subprocess.run(command, stdin=subprocess.DEVNULL, capture_output=True,
                          text=True, timeout=7).stdout
    devices, _, rest = data.partition("PROCESSES")
    processes, _, activity = rest.partition("ACTIVITY")
    pids = set(processes.split())
    usage = {}
    for line in activity.splitlines():
        fields = line.split()
        if len(fields) >= 4 and fields[1] in pids and fields[3].isdigit():
            usage[fields[0]] = usage.get(fields[0], 0) + int(fields[3])
    rows = []
    for line in devices.splitlines():
        index, _, load = line.replace(" ", "").partition(",")
        if index.isdigit() and load.isdigit():
            rows.append(dict(host=host, gpu=int(index), total=int(load),
                             planner=usage.get(index)))
    return rows


@contextmanager
def monitor(server):
    hosts = server if isinstance(server, list) else [server]
    if len(hosts) > 8:
        raise ValueError("Select up to eight digital twins.")
    for host in hosts:
        if host is not None:
            twin_compute.check_host(host)
    readings = {host: [] for host in hosts if host is not None}
    stop = threading.Event()

    def poll(host):
        while not stop.is_set():
            try:
                readings[host] = sample(host)
            except (OSError, subprocess.TimeoutExpired):
                readings[host] = []
            stop.wait(1)

    for host in readings:
        threading.Thread(target=poll, args=(host,), daemon=True).start()
    try:
        yield readings
    finally:
        stop.set()
