"""Reuse the debug-board UI and send its commands to the shared controller."""
from concurrent.futures import Future, TimeoutError
from queue import Empty, SimpleQueue
from pathlib import Path
import secrets

from board_http import Handler
from continuous_control import ContinuousTargets, parse_continuous
from spirob.data import NEWTONS_PER_KGF
from spirob.geometry import MAX_TENDON_FORCE_N


class TwinBoardHandler(Handler):
    """Allow the local Motion Board to display the existing control panel."""

    def reply(self, status, body, mime="application/json"):
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Security-Policy", "frame-ancestors http://127.0.0.1:* http://localhost:* http://[::1]:*")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/?embed=1":
            page = (Path(__file__).resolve().parents[2] / "debug-board" / "index.html").read_text()
            page = page.replace('</style>', '''
                .workspace{display:block!important}.workspace aside{display:none!important}
                header h1,header strong,#runner{display:none!important}
                main{padding:12px!important}#visual{margin-top:12px}
                </style>''')
            page = page.replace('<div id="runner"',
                '<button id="twin-start" type="button">Start continuous control</button><div id="runner"')
            page = page.replace('</html>', '''<script>
                const twinStart=document.getElementById('twin-start');
                twinStart.onclick=()=>action('/start',{tool:'continuous'});
                setInterval(()=>{twinStart.disabled=!stopButton.disabled},300);
                </script></html>''')
            return self.reply(200, page.encode(), "text/html; charset=utf-8")
        return super().do_GET()


class Board:
    def __init__(self, actuator, shared):
        self.actuator, self.shared = actuator, shared
        self.requests = SimpleQueue()
        self.session = None
        self.tool = None
        self.targets = [0.0] * 6
        self.locked = [True] * 6
        self.controls = None
        self.limit = min(actuator.calibration.max_force_kgf, MAX_TENDON_FORCE_N / NEWTONS_PER_KGF)

    def action(self, action, values):
        reply = Future()
        self.requests.put((action, values, reply))
        try:
            return reply.result(timeout=5)
        except TimeoutError:
            reply.cancel()
            raise RuntimeError("Simulator is busy") from None

    def process(self):
        while True:
            try:
                action, values, reply = self.requests.get_nowait()
            except Empty:
                break
            if reply.set_running_or_notify_cancel():
                try:
                    reply.set_result(self.handle(action, values))
                except Exception as error:
                    reply.set_exception(error)
        if self.session:
            try:
                if self.tool == "continuous":
                    self.controls.apply(self.targets, self.limit, [])
                self.actuator.command("debug-board",
                                      [v if locked else None for v, locked in zip(self.targets, self.locked)])
            except Exception:
                self.actuator.release("debug-board")
                self.session = self.tool = None
                raise

    def handle(self, action, values):
        if action == "start":
            tool = values["tool"]
            if tool not in ("continuous", "pid"):
                raise ValueError("The twin supports Continuous interaction and PID Multi.")
            if self.session:
                raise RuntimeError("Another debug session is active")
            self.actuator.acquire("debug-board")
            self.session = secrets.token_hex(12)
            self.tool = tool
            self.targets = [0.1 if tool == "pid" else 0.0] * 6
            self.locked = [True] * 6
            self.controls = ContinuousTargets()
            self.controls.locked = self.locked
        elif action == "stop" and self.session:
            self.actuator.release("debug-board")
            self.session = self.tool = None
        elif action == "control":
            if not self.session or values["session"] != self.session:
                raise RuntimeError("Control session ended")
            motor = int(values["motor"])
            if not 0 <= motor < 6:
                raise ValueError("Invalid motor")
            if "locked" in values:
                if values["locked"] not in ("true", "false"):
                    raise ValueError("Invalid PID lock")
                self.locked[motor] = values["locked"] == "true"
            elif self.tool == "continuous":
                self.controls.apply(self.targets, self.limit, [parse_continuous(values, self.limit)])
            else:
                target = float(values["target"])
                if not 0 <= target <= min(5, self.limit):
                    raise ValueError("Force target exceeds the model limit")
                self.targets[motor] = target
        with self.shared.lock:
            loads = self.shared.measured_kgf.tolist()
        telemetry = {}
        if self.session:
            telemetry = dict(targets=self.targets.copy(), loads=loads, locked=self.locked.copy(),
                             minimum=self.controls.minimum, maximum=self.controls.maximum,
                             decay=self.controls.decay)
        available = self.actuator.supported and (self.actuator.owner in (None, "debug-board"))
        return dict(twin=True, tools=["pid", "continuous"] if available else [],
                    motors=[0, 1, 4, 5, 3, 2], session=self.session,
                    running=bool(self.session), stopping=False, tool=self.tool, telemetry=telemetry)
