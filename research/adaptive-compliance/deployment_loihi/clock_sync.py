import subprocess, time
def clock_offset():
    samples = []
    with subprocess.Popen(
        [
            "ssh",
            "-T",
            "-o",
            "BatchMode=yes",
            "loihi",
            'python3 -u -c "import sys,time; [print(time.time()) for line in sys.stdin]"',
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    ) as p:
        for i in range(12):
            a = time.time()
            print("time", file=p.stdin, flush=True)
            v = float(p.stdout.readline())
            z = time.time()
            if i:
                samples.append((z - a, v - (a + z) / 2))
        p.stdin.close()
    rtt, offset = min(samples)
    if rtt > 0.05:
        raise RuntimeError("Clock uncertainty")
    return offset
