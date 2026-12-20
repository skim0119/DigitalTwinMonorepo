"""Persistent keyboard controls for named, fixed twin objects (standard library only)."""
from concurrent.futures import ThreadPoolExecutor
import curses
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parent
PRESETS = ROOT / "scene-presets.json"
CACHE = ROOT.parent / "data" / "digital-twin" / "scene-tui"
FIELDS = ("X mm", "Y mm", "Z mm", "RX deg", "RY deg", "RZ deg", "Scale")
SIZES = {"Box": ("size_mm",), "Sphere": ("radius_mm",),
         "Cylinder": ("radius_mm", "height_mm"), "Capsule": ("radius_mm", "height_mm"),
         "OBJ": ("mm_per_unit",), "STL": ("mm_per_unit",)}
DEFAULTS = dict(position_mm=[55, 0, -180], rotation_deg=[0, 0, 0], size_mm=[30, 60, 60],
                radius_mm=15, height_mm=100, mm_per_unit=1, visible=True, contact=True,
                friction=.4, proxy="Bounding box")


def palette(path):
    data = json.loads(path.read_bytes())
    objects = data.get("objects") if isinstance(data, dict) else None
    if (not isinstance(objects, list) or data.get("version") != 1
            or not 1 <= len(objects) <= 32):
        raise ValueError("Use a version 1 scene with 1–32 presets")
    result = {}
    for item in objects:
        name = item.get("name") if isinstance(item, dict) else None
        if (not isinstance(name, str) or not re.fullmatch(r"[a-zA-Z0-9 _-]{1,48}", name)
                or name in result or item.get("kind") not in tuple(SIZES)):
            raise ValueError("Each preset needs a unique name and a supported shape")
        result[name] = {**DEFAULTS, **item}
        preset = result[name]
        for key in ("position_mm", "rotation_deg", *SIZES[item["kind"]]):
            vector = key in ("position_mm", "rotation_deg", "size_mm")
            values = preset[key] if vector else [preset[key]]
            if (not isinstance(values, list) or len(values) != (3 if vector else 1)
                    or not all(type(v) in (float, int) and math.isfinite(v) for v in values)):
                raise ValueError(f"Invalid {key} for {name}")
        if item["kind"] in ("STL", "OBJ") and not isinstance(item.get("mesh_base64"), str):
            raise ValueError(f"Missing mesh data for {name}")
    return result


def cache_path(host, path):
    safe = re.sub("[^a-zA-Z0-9_.-]", "_", host)
    suffix = "" if path == PRESETS else "-" + hashlib.sha256(str(path).encode()).hexdigest()[:12]
    return CACHE / (safe + suffix + ".json")


def save(path, states):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as output:
        json.dump(states, output, allow_nan=False, indent=2)
    Path(output.name).replace(path)


def initial(item):
    return dict(enabled=False, visible=item["visible"], contact=item["contact"],
                values=[*item["position_mm"], *item["rotation_deg"], 1.])


def transformed(item, state):
    values = state["values"]
    scale = values[6]
    result = dict(item, visible=state["visible"], contact=state["contact"],
                  position_mm=values[:3], rotation_deg=values[3:6])
    for field in SIZES[item["kind"]]:
        size = item[field]
        result[field] = ([round(x * scale, 9) for x in size] if isinstance(size, list)
                         else round(size * scale, 9))
    return result


def same_object(item, live):
    if not item or not live:
        return item is live
    fields = ("kind", "visible", "contact", "position_mm", "rotation_deg", "friction",
              *SIZES[item["kind"]])
    if any(item[key] != live.get(key) for key in fields):
        return False
    if item.get("mesh_base64"):
        digest = hashlib.sha256(item["mesh_base64"].encode()).hexdigest()
        return live.get("mesh_id") == digest and live.get("proxy") == item["proxy"]
    return True


class Panel:
    def __init__(self, host, path, cache):
        self.host, self.cache = host, cache
        self.items = palette(path)
        self.names = list(self.items)
        self.states = {name: initial(item) for name, item in self.items.items()}
        self.fresh = set(self.names)
        self.touched = set()
        if cache.exists():
            stored = json.loads(cache.read_bytes())
            if not isinstance(stored, dict):
                raise ValueError(f"Invalid scene cache in {cache}")
            for name in self.names:
                if name in stored:
                    state = stored[name]
                    if (not isinstance(state, dict)
                            or any(type(state.get(k)) is not bool for k in ("enabled", "visible", "contact"))
                            or not isinstance(state.get("values"), list) or len(state["values"]) != 7
                            or not all(type(v) in (int, float) and math.isfinite(v) for v in state["values"])
                            or state["values"][6] <= 0):
                        raise ValueError(f"Invalid saved transform for {name} in {cache}")
                    self.states[name] = state
                    if state.pop("pending", False):
                        self.touched.add(name)
                    self.fresh.remove(name)
        self.live = None
        self.index = self.field = 0
        self.step = 1
        self.entry = None
        self.message = "Connecting to the twin…"
        self.applying = {}
        self.queued = {}
        self.send_at = 0.

    @property
    def name(self):
        return self.names[self.index]

    def update_live(self, result):
        self.live = {item["name"]: item for item in result["objects"]}
        for name in self.fresh:
            obj = self.live.get(name)
            if obj and obj["kind"] == self.items[name]["kind"]:
                self.states[name] = dict(initial(obj), enabled=True)
        self.fresh.clear()

    def persist(self):
        save(self.cache, {name: dict(state, pending=name in self.touched)
                          for name, state in self.states.items()})

    def changes(self):
        changes = {}
        if self.live is not None:
            for name, item in self.items.items():
                state = self.states[name]
                before = self.live.get(name)
                if before is not None and name not in self.touched:
                    continue
                after = transformed(item, state) if state["enabled"] else None
                if not same_object(after, before):
                    changes[name] = dict(before=before, after=after)
        return changes

    def queue_toggle(self):
        # Snapshot only this preset. Other cached edits still need Enter.
        name = self.name
        state = self.states[name]
        after = transformed(self.items[name], state) if state["enabled"] else None
        self.queued[name] = dict(before=self.live.get(name), after=after)
        self.send_at = time.monotonic() + .35
        self.message = "Sending toggles to the idle twin…"

    def start_patch(self):
        self.applying = {name: edit for name, edit in self.queued.items()
                         if not same_object(edit["after"], edit["before"])}
        self.queued.clear()
        if self.applying:
            self.message = "Applying scene…"
            return dict(action="patch", changes=self.applying)
        self.message = "No change to the live scene."

    def acknowledge(self, result):
        self.update_live(result)
        # Repeated taps while a reset is in progress must target the new live state.
        for name in self.applying.keys() & self.queued.keys():
            self.queued[name]["before"] = self.live.get(name)
        self.applying = {}
        self.touched.intersection_update(self.changes())
        self.persist()
        self.message = "Live on " + self.host + " · " + (", ".join(self.live) or "no objects")

    def adjust(self, value):
        maximum = 10000 if self.field < 3 else 36000
        if not math.isfinite(value) or abs(value) > maximum or (self.field == 6 and value < .0001):
            raise ValueError("Out of range. Scale must be positive.")
        self.states[self.name]["values"][self.field] = round(value, 6)

    def key(self, key):
        state = self.states[self.name]
        enter = key in (10, 13, curses.KEY_ENTER)
        if self.entry is not None:
            if key == 27:
                self.entry = None
                return
            if not enter:
                if key in (8, 127, curses.KEY_BACKSPACE):
                    self.entry = self.entry[:-1]
                elif 0 <= key < 128 and chr(key) in "-.0123456789" and len(self.entry) < 14:
                    self.entry += chr(key)
                return
            entry, self.entry = self.entry, None
            self.adjust(float(entry))
        elif key == ord("q"):
            return "quit"
        elif key in (curses.KEY_UP, curses.KEY_DOWN):
            self.index = (self.index + (1 if key == curses.KEY_DOWN else -1)) % len(self.names)
            return
        elif key in (curses.KEY_LEFT, curses.KEY_RIGHT, 9):
            self.field = (self.field + (-1 if key == curses.KEY_LEFT else 1)) % len(FIELDS)
            return
        elif key in (ord("["), ord("]")):
            self.step = max(0, min(2, self.step + (1 if key == ord("]") else -1)))
            return
        elif key == ord("e"):
            self.entry = ""
            return
        elif enter:
            if self.live is None:
                self.message = "Waiting for connection. Press Enter again when online."
            elif self.changes() or self.queued:
                return "apply"
            else:
                self.message = "No pending changes."
            return
        elif key in (ord(" "), ord("c"), ord("v")):
            field = {ord(" "): "enabled", ord("c"): "contact", ord("v"): "visible"}[key]
            if (field == "enabled" and self.live is not None
                    and self.name not in self.queued and self.name not in self.applying):
                # After a twin restart, cached ON can still mean absent on the server.
                state[field] = self.name not in self.live
            else:
                state[field] = not state[field]
        elif key == ord("r"):
            state["values"] = initial(self.items[self.name])["values"]
        elif key in (ord("+"), ord("="), ord("-")):
            self.adjust(state["values"][self.field] + (-1 if key == ord("-") else 1) * self.increment())
        else:
            return
        self.fresh.discard(self.name)
        self.touched.add(self.name)
        self.persist()
        if key == ord(" "):
            if self.live is None:
                self.message = "Offline. Saved locally. Press Enter once connected."
            else:
                self.queue_toggle()
            return
        self.message = "Saved locally. Enter applies all marked changes." if state["enabled"] else (
            "Saved locally. This object is off.")

    def increment(self):
        return ((.01, .05, .25) if self.field == 6 else (.1, 1., 10.))[self.step]

    def draw(self, screen):
        height, width = screen.getmaxyx()
        screen.erase()

        def line(y, x, text, style=0):
            if y < height and x < width - 1:
                screen.addnstr(y, x, text, width - x - 1, style)

        if height < 18 or width < 65:
            line(0, 0, "Resize to 65 x 18 or larger.  q quit")
            screen.refresh()
            return
        accent = curses.color_pair(1) | curses.A_BOLD
        changes = self.changes()
        status = "APPLYING" if self.applying else "OFFLINE" if self.live is None else "CONNECTED"
        line(0, 1, f"SPIROB   /   {self.host}", accent)
        line(0, width - 13, status, accent)
        line(2, 1, "  PRESET                  LOCAL     LIVE     VISIBLE   CONTACT", curses.A_DIM)
        rows = min(len(self.names), height - 13)
        offset = max(0, min(self.index - rows // 2, len(self.names) - rows))
        for i in range(offset, offset + rows):
            name = self.names[i]
            state = self.states[name]
            active = "?" if self.live is None else "on" if name in self.live else "off"
            label = "*" if name in changes else " "
            text = (f"{label} {name[:22]:24}{'on' if state['enabled'] else 'off':10}{active:9}"
                    f"{'yes' if state['visible'] else 'no':10}{'yes' if state['contact'] else 'no'}")
            line(3 + i - offset, 1, text.ljust(width-2), curses.A_REVERSE if i == self.index else 0)
        y = rows + 4
        item = transformed(self.items[self.name], self.states[self.name])
        if item["kind"] == "Box":
            size = " x ".join(f"{v:g}" for v in item["size_mm"]) + " mm"
        elif item["kind"] in ("STL", "OBJ"):
            size = f"{item['mm_per_unit']:g} mm/unit"
        else:
            size = f"R {item['radius_mm']:g} mm"
            if item["kind"] != "Sphere":
                size += f"  H {item['height_mm']:g} mm"
        line(y, 1, f"{self.name}  /  {size}"[:width-20], accent)
        line(y, width - 18, f"Step  {self.increment():g}")
        values = self.states[self.name]["values"]
        for i, (name, value) in enumerate(zip(FIELDS, values)):
            x = 1 + 9 * i
            line(y+1, x, name.center(8), curses.A_DIM)
            line(y+2, x, f"{value:^8.6g}", curses.A_REVERSE if i == self.field else curses.A_BOLD)
        line(y+4, 1, f"Set {FIELDS[self.field]}  {self.entry}_   Enter accept   Esc cancel"
             if self.entry is not None else self.message, accent)
        line(y+5, 1, "Up/down object   Space live on/off   v visible  c contact  q quit")
        line(y+6, 1, "Left/right field   +/- adjust   [ ] step   e value   r reset")
        line(y+7, 1, f"Enter  Apply {len(changes)} marked (*) and reset idle arm", curses.A_BOLD)
        screen.refresh()


class Connection:
    """One JSON request at a time, on a worker so SSH never blocks the keyboard."""
    def __init__(self, command):
        self.command = command
        self.process = None

    def close(self):
        if self.process:
            self.process.terminate()
            try:
                self.process.wait(timeout=1)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
            self.process.stdin.close()
            self.process.stdout.close()
            self.process = None

    def send(self, request):
        if not self.process or self.process.poll() is not None:
            self.close()
            self.process = subprocess.Popen(self.command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                            stderr=subprocess.DEVNULL)
        data = json.dumps(request, allow_nan=False, separators=(",", ":")).encode()
        self.process.stdin.write(data + b"\n")
        self.process.stdin.flush()
        line = self.process.stdout.readline()
        if not line:
            raise OSError("Connection closed. Check SSH and Docker.")
        return json.loads(line)


def dashboard(screen, panel, connection):
    screen.timeout(100)
    if curses.has_colors():
        curses.use_default_colors()
        curses.init_pair(1, curses.COLOR_CYAN, -1)
    try:
        curses.curs_set(0)
    except curses.error:
        pass
    pool = ThreadPoolExecutor(max_workers=1)
    pending = None
    refresh = 0
    quitting = False
    try:
        while True:
            if pending and pending.done():
                try:
                    result = pending.result()
                    if "error" in result:
                        panel.queued.clear()
                        panel.message = "Not applied. " + result["error"]
                        quitting = False
                    elif panel.applying:
                        panel.acknowledge(result)
                    else:
                        if panel.live is None:
                            panel.message = "Space toggles live and resets the idle arm. Enter applies edits."
                        panel.update_live(result)
                except (OSError, ValueError) as exc:
                    connection.close()
                    panel.live = None
                    panel.queued.clear()
                    panel.message = f"Retrying. {exc}"
                pending = None
                refresh = time.monotonic() + 3
                panel.applying = {}
            if quitting and not panel.queued and not panel.applying:
                break
            if not pending:
                now = time.monotonic()
                if panel.queued and now >= panel.send_at:
                    request = panel.start_patch()
                    if request:
                        pending = pool.submit(connection.send, request)
                elif now >= refresh:
                    pending = pool.submit(connection.send, dict(action="status"))
            panel.draw(screen)
            key = screen.getch()
            if key == -1 or quitting:
                continue
            try:
                command = panel.key(key)
                if command == "quit":
                    quitting = True
                    panel.send_at = 0
                if command == "apply":
                    panel.queued.update(panel.changes())
                    panel.send_at = 0
            except (ValueError, OSError) as error:
                panel.message = str(error)
    finally:
        pool.shutdown(wait=False, cancel_futures=True)
        connection.close()


def run(host, command, path=None):
    if not sys.stdin.isatty() or not sys.stdout.isatty():
        raise SystemExit("Use an interactive terminal to open the scene panel.")
    path = path.resolve() if path else PRESETS
    panel = Panel(host, path, cache_path(host, path))
    if command[0] == "ssh":
        command[1:1] = ["-o", "BatchMode=yes", "-o", "ServerAliveInterval=10",
                        "-o", "ServerAliveCountMax=2"]
    try:
        curses.wrapper(dashboard, panel, Connection(command))
    except KeyboardInterrupt:
        pass
