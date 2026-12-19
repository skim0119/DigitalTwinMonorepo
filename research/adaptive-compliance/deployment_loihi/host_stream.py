import sys,time,os,json,select,tempfile
from pathlib import Path
from collections import deque
from contextlib import ExitStack,contextmanager
sys.path.insert(0,str(Path.home()/'github/kapohobay-server'))
from loihi_client import LoihiClient,ControllerError
from loihi_protocol import Status
NAME = "spirob_dual_add_v1"


@contextmanager
def board(folder):
    offset=0
    client=LoihiClient(token=readline().strip())
    with ExitStack() as stack:
        stack.callback(client.close)
        state = client.status()
        cfg = state["config"]
        if (
            state["backend"] != "loihi1"
            or state["state"] != "empty"
            or state["logging"]
            or state["fault"]
            or cfg["mode"] != "external"
            or cfg["ticks"] != 1
            or cfg["max_age_ms"] != 100
        ):
            raise RuntimeError(
                "Need idle, empty Loihi 1 in external one-tick mode with 100 ms age limit"
            )
        client.load_network(NAME)
        stack.callback(client.shutdown)
        client.initialize()
        recording = client.start_logging(level=3)
        stack.callback(client.stop_logging)
        info = client.start()
        stack.callback(client.stop)
        if (info["inputs"], info["outputs"]) != (6, 6):
            raise RuntimeError("Wrong network dimensions")
        stream = stack.enter_context(open(folder / "board.jsonl", "x"))
        print(
            json.dumps(dict(recording=recording, network=NAME, offset=offset)),
            file=stream,
            flush=True,
        )
        seq = tick = 0

        def step(q, source=None):
            nonlocal seq, tick
            if len(q) != 6 or any(type(n) is not int or not 0 <= n <= 32 for n in q):
                raise ValueError("Invalid drives")
            start = time.monotonic()
            try:
                r = client.step(
                    [n / 32 for n in q],
                    sequence=seq,
                    timestamp_us=int((time.time() + offset) * 1e6),
                    timeout_ms=450,
                )
            except ControllerError as exc:
                if exc.status != Status.STALE:
                    raise
                bits = None
            else:
                if (
                    r.network_tick != tick + 1
                    or r.source_sequence != seq
                    or r.payout_mm != 0
                    or not all(x in (0, 1) for x in r.output)
                ):
                    raise RuntimeError("Unexpected chip reply")
                tick += 1
                bits = list(map(int, r.output))
            print(
                json.dumps(
                    dict(
                        request=source,
                        seq=seq,
                        tick=tick,
                        q=q,
                        bits=bits,
                        ms=(time.monotonic() - start) * 1000,
                    )
                ),
                file=stream,
                flush=True,
            )
            # STALE consumes neither a server sequence number nor a chip tick.
            seq += int(bits is not None)
            return bits

        if step([0] * 6) != [0] * 6:
            raise RuntimeError("No quiet tick")
        yield step


def stream(poll, post, step, teacher, clock=time.monotonic):
    """Buffer historical frames only. Never insert a tick inside a teaching trace."""
    waiting = deque()
    seq = accepted = 0
    started = last = clock()
    due = None
    while True:
        now = clock()
        # Replenish the reserve after a slow tick before deciding to sleep.
        # Hardware service time counts towards pacing, including STALE retries.
        if teacher and waiting:
            while len(waiting) < 10:
                extra = poll(0)
                if extra is False:
                    break
                if extra is None:
                    raise RuntimeError("Pi closed with queued frames")
                waiting.append(extra)
            now = clock()
        if waiting and (now >= due or (teacher and len(waiting) >= 9)):
            i, q = waiting.popleft()
            if i != seq:
                raise RuntimeError("Pi sequence gap")
            bits = step(q, i)
            if teacher:
                # STALE leaves the board tick and sequence unchanged.
                for _ in range(3):
                    if bits is not None:
                        break
                    bits = step(q, i)
                if bits is None:
                    raise RuntimeError("Teaching frame repeatedly rejected")
            seq += 1
            accepted += int(bits is not None)
            post([i, accepted if bits is not None else None, bits])
            last = clock()
            # Drain bursts quickly and retain a small reserve for Wi-Fi gaps.
            due = now + 0.075 if teacher else last
            continue
        if not seq and now - started > 35:
            raise RuntimeError("No Pi samples")
        if not seq and now - last >= 0.025:
            # STALE did not refresh the hardware watchdog. Do not add
            # another polling interval before the next silent keepalive.
            for _ in range(3):
                quiet = step([0] * 6)
                if quiet is not None:
                    break
            if quiet != [0] * 6:
                raise RuntimeError("Loihi idle stream failed")
            last = clock()
            continue
        if seq and not waiting and now - last > 0.30:
            break
        timeout = 0.075 if not waiting else min(0.075, max(0, due - now))
        packet = poll(min(timeout, 0.025) if not seq else timeout)
        if packet is None:
            if waiting:
                raise RuntimeError("Pi closed with queued frames")
            break
        if packet is False:
            continue
        if due is None:
            due = clock() + (0.45 if teacher else 0.0)
        waiting.append(packet)
    return accepted, seq



def readline():
    data=bytearray()
    while len(data)<4096:
        c=os.read(0,1)
        if not c:
            return ''
        if c==b'\n':
            return data.decode()
        data.extend(c)
    raise ValueError('oversize')
def poll(timeout):
    if not select.select([0],[],[],timeout)[0]:
        return False
    row=readline()
    return json.loads(row) if row else None
def post(packet):
    print(json.dumps(packet),flush=True)
dest=Path(tempfile.mkdtemp(dir='.',prefix='relay-'))
with board(dest) as step:
    post(['ready',dest.name])
    counts=stream(poll,post,step,True)
post(['done',counts])
