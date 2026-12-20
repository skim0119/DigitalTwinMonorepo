"""Viser scene editor. Only the simulation thread installs a new environment."""
from dataclasses import replace
import hashlib
import json
import logging
import queue

import numpy as np
from scipy.spatial.transform import Rotation

from environment import Asset, KINDS, PROXIES, check_scene, load_scene, scene_data
from visualization.contact_overlay import ContactOverlay


def describe(assets, *, fingerprints=False):
    result = scene_data(assets)
    for item in result["objects"]:
        payload = item.pop("mesh_base64")
        if fingerprints and payload:
            item["mesh_id"] = hashlib.sha256(payload.encode()).hexdigest()
    return result


def patch_scene(active, changes):
    """Apply a terminal batch atomically, preserving everything outside its selection."""
    current = {a.name: a for a in active}
    snapshot = {a["name"]: a for a in describe(active, fingerprints=True)["objects"]}
    for name, change in changes.items():
        # JSON converts tuples in the server snapshot to lists on the wire.
        if json.loads(json.dumps(snapshot.get(name))) != change["before"]:
            raise ValueError(f"{name} changed in another viewer. Review and apply again.")
        if change["after"] is None:
            current.pop(name, None)
        else:
            item = Asset(**change["after"])
            if name != item.name:
                raise ValueError("Mismatched object name")
            current[name] = item
    return check_scene(tuple(current.values()))


class EnvironmentEditor:
    def __init__(self, view, apply_scene):
        self.view = view
        self.apply_scene = apply_scene
        self.scene = view.server.scene
        self.pending = queue.SimpleQueue()
        self.active = self.draft = ()
        self.editing = False
        self.awaiting_resume = False
        self.selected = None
        self.handles = {}
        gui = view.server.gui
        with gui.add_folder("Environment", order=-10, expand_by_default=False):
            self.status = gui.add_markdown("No objects. Edit while the motors are idle.")
            self.start = gui.add_button("Edit scene and pause")
            self.start.on_click(lambda _: self.pending.put(("start", None)))
            self.edit = gui.add_folder(None, visible=False)
            with self.edit:
                gui.add_markdown("Preview only. Apply before resuming. All objects are fixed.")
                with gui.add_folder("Add object"):
                    self.kind = gui.add_dropdown("Shape", (*KINDS, "Post"))
                    gui.add_button("Add shape").on_click(
                        lambda _: self.pending.put(("add", self.kind.value)))
                    gui.add_upload_button("Import STL or OBJ", mime_type=".stl,.obj").on_upload(
                        lambda e: self.pending.put(("import", e.target.value)))
                self.select = gui.add_dropdown("Object", ("Empty",))
                self.select.on_update(self._select)
                self.properties = gui.add_folder(None, visible=False)
                with self.properties:
                    self.fields = {
                        "visible": gui.add_checkbox("Visible", True),
                        "contact": gui.add_checkbox("Contact", True,
                            hint="Turn off to keep this object purely visual."),
                        "position_mm": gui.add_vector3("Position (mm)", (0., 0., 0.), step=.1),
                        "rotation_deg": gui.add_vector3("XYZ rotation (°)", (0., 0., 0.), step=.5),
                        "size_mm": gui.add_vector3("Size (mm)", (30., 60., 60.),
                                                  min=(.1,)*3, step=.1),
                        "radius_mm": gui.add_number("Radius (mm)", 15., min=.1, step=.1),
                        "height_mm": gui.add_number("Height (mm)", 100., min=.1, step=.1,
                            hint="For capsules, this excludes the rounded ends."),
                        "mm_per_unit": gui.add_number("mm per mesh unit", 1., min=.0001, step=.0001,
                            hint="1 for mm, 1000 for metres. Mesh origin is the bounds center."),
                        "proxy": gui.add_dropdown("Collider", PROXIES),
                        "friction": gui.add_number("Surface friction", .4, min=0., max=5., step=.05),
                    }
                    for field, widget in self.fields.items():
                        widget.on_update(self._change(field))
                    self.info = gui.add_markdown("")
                    gui.add_button_group("Object actions", ("Duplicate", "Delete")).on_click(
                        lambda e: self.pending.put((e.target.value.lower(), None)))
                gui.add_upload_button("Load scene JSON", mime_type=".json").on_upload(
                    lambda e: self.pending.put(("load", e.target.value)))
                gui.add_button("Apply and reset arm", color="green").on_click(
                    lambda _: self.pending.put(("apply", None)))
                gui.add_button("Discard edits").on_click(
                    lambda _: self.pending.put(("discard", None)))
            gui.add_button("Save scene JSON").on_click(
                lambda e: self.pending.put(("save", e.client)))
            self.overlay = ContactOverlay(gui, self.scene)
        self.gizmo = self.scene.add_transform_controls(
            "/environment/placement", scale=.065, depth_test=False, visible=False)
        self.gizmo.on_update(self._drag)

    def _select(self, event):
        if event.client is not None:
            self.pending.put(("select", event.target.value))

    def _change(self, field):
        def changed(event):
            if event.client is not None:
                self.pending.put(("change", {field: event.target.value}))
        return changed

    def _drag(self, event):
        q = np.asarray(event.target.wxyz)[[1, 2, 3, 0]]
        xyz = Rotation.from_quat(q).as_euler("xyz", degrees=True)
        self.pending.put(("drag", dict(position_mm=(np.asarray(event.target.position) * 1000).tolist(),
                                       rotation_deg=xyz.tolist())))

    def _name(self, kind):
        names = {a.name for a in self.draft}
        return next(f"{kind} {i}" for i in range(1, len(names)+2) if f"{kind} {i}" not in names)

    def _show_fields(self, *, dragging=False):
        a = self.selected
        self.properties.visible = self.gizmo.visible = self.editing and a is not None
        if not self.properties.visible:
            return
        for field, widget in self.fields.items():
            widget.value = getattr(a, field)
        self.fields["size_mm"].visible = a.kind == "Box"
        self.fields["radius_mm"].visible = a.kind in ("Cylinder", "Sphere", "Capsule")
        self.fields["height_mm"].visible = a.kind in ("Cylinder", "Capsule")
        self.fields["mm_per_unit"].visible = bool(a.mesh_base64)
        self.fields["proxy"].visible = bool(a.mesh_base64) and a.contact
        self.fields["friction"].visible = a.contact
        if not dragging:
            self.gizmo.position = a.position
            self.gizmo.wxyz = np.roll(a.rotation.as_quat(), 1)
        size = " × ".join(f"{v:.2f}" for v in a.geometry().extents * 1000)
        self.info.content = f"{a.kind} · {size} mm · " + (
            "Contact on" if a.contact else "Visual only")

    def _draw(self):
        for name in self.handles.keys() - {a.name for a in self.draft}:
            _, visual, wire = self.handles.pop(name)
            visual.remove()
            if wire is not None:
                wire.remove()
        for a in self.draft:
            old, visual, wire = self.handles.get(a.name, (None, None, None))
            # Pose edits only move existing nodes, even for large meshes.
            if old is a:
                continue
            if (old is None or old.geometry() is not a.geometry()
                    or old.contact != a.contact or old.proxy != a.proxy):
                if visual is not None:
                    visual.remove()
                if wire is not None:
                    wire.remove()
                path = f"/environment/objects/{a.name}"
                mesh = a.geometry()
                visual = self.scene.add_mesh_simple(
                    path + "/visual", mesh.vertices, mesh.faces, side="double",
                    color=(226, 139, 57) if a.contact else (77, 172, 190))
                wire = None
                if a.contact:
                    shape = a.geometry(collider=True)
                    wire = self.scene.add_mesh_simple(
                        path + "/collider", shape.vertices, shape.faces,
                        color=(59, 238, 162), wireframe=True, visible=False)
            for node in (visual, wire):
                if node is not None:
                    node.position = a.position
                    node.wxyz = np.roll(a.rotation.as_quat(), 1)
            visual.visible = a.visible
            if wire is not None:
                wire.visible = self.overlay.geometry.value
            self.handles[a.name] = a, visual, wire

    def _set(self, assets, selected=None):
        self.draft = check_scene(assets)
        self.selected = selected or next(iter(self.draft), None)
        self.select.options = tuple(a.name for a in self.draft) or ("Empty",)
        self.select.visible = bool(self.draft)
        if self.selected:
            self.select.value = self.selected.name
        self._show_fields()
        self._draw()
        self._status()

    def _status(self):
        count = sum(a.contact for a in self.draft)
        label = "object" if len(self.draft) == 1 else "objects"
        self.status.content = (f"{len(self.draft)} {label} · {count} with contact" +
                               (" · Preview" if self.editing else " · Active"))

    def _finish(self):
        self.editing = self.edit.visible = False
        self.start.visible = True
        self._set(self.active)

    def _action(self, action, value):
        if action == "save":
            if value is not None:
                value.send_file_download("spirob-scene.json", json.dumps(
                    scene_data(self.draft), allow_nan=False).encode(), save_immediately=True)
            return
        if action == "start":
            self.view.paused.value = True
            self.awaiting_resume = False
            self.editing = self.edit.visible = True
            self.start.visible = False
            self._set(self.active)
            return
        if not self.editing:
            return
        a = self.selected
        if action == "apply":
            self.status.content = "Preparing scene and contact solver…"
            self.apply_scene(self.draft)
            self.active = self.draft
            self._finish()
            self.status.content += " · Unpause to run"
            self.awaiting_resume = True
        elif action == "discard":
            self._finish()
        elif action == "load":
            self._set(load_scene(value.content))
        elif action == "select":
            self.selected = next(item for item in self.draft if item.name == value)
            self._show_fields()
        elif action in ("add", "import", "duplicate"):
            if action == "import":
                item = Asset.upload(self._name("Mesh"), value.name, value.content)
            elif action == "duplicate":
                x, y, z = a.position_mm
                item = replace(a, name=self._name(a.kind), position_mm=(x+30, y, z))
            elif value == "Post":
                item = Asset(self._name("Post"), "Cylinder", position_mm=(36, 0, -230),
                             rotation_deg=(90, 0, 0), friction=0.)
            else:
                item = Asset(self._name(value), value)
            self._set((*self.draft, item), item)
        elif action == "delete":
            self._set(tuple(item for item in self.draft if item is not a))
        elif action in ("change", "drag") and a:
            item = replace(a, **value)
            self.draft = tuple(item if obj is a else obj for obj in self.draft)
            self.selected = item
            self._show_fields(dragging=action == "drag")
            self._draw()
            self._status()

    def command(self, request, busy):
        """Run CLI edits on the same simulation thread as GUI edits."""
        action = request["action"]
        if action not in ("list", "status"):
            if busy or self.editing:
                raise RuntimeError("Finish the active control session or GUI edit first")
            if action == "patch":
                assets = patch_scene(self.active, request["changes"])
            elif action == "load":
                assets = load_scene(json.dumps(request["scene"]).encode())
            elif action == "remove":
                assets = tuple(a for a in self.active if a.name != request["name"])
                if assets == self.active:
                    raise ValueError("Unknown object name")
            elif action == "put":
                item = Asset(**request["object"])
                by_name = {a.name: a for a in self.active}
                by_name[item.name] = item
                assets = check_scene(tuple(by_name.values()))
            else:
                raise ValueError("Unknown scene action")
            if assets != self.active:
                paused = self.view.paused.value
                self.view.paused.value = True
                try:
                    self.apply_scene(assets)
                    self.active = assets
                    self._finish()
                finally:
                    self.view.paused.value = paused
        return describe(self.active, fingerprints=action in ("patch", "status"))

    def process(self, busy):
        self.start.disabled = busy
        if self.awaiting_resume and not self.view.paused.value:
            self.awaiting_resume = False
            self._status()
        if self.editing and (busy or not self.view.paused.value):
            self._finish()
            self.status.content += " · Unapplied edits discarded on resume"
        while not self.pending.empty():
            action, value = self.pending.get_nowait()
            if action == "cli":
                request, future = value
                if future.set_running_or_notify_cancel():
                    try:
                        future.set_result(self.command(request, busy))
                    except Exception as error:
                        future.set_exception(error)
                continue
            if busy and action != "save":
                continue
            try:
                self._action(action, value)
            except Exception as error:
                logging.warning("Scene edit failed", exc_info=True)
                self._show_fields()
                self.status.content = f"**Edit failed** · {str(error)[:200]}"

    def render(self):
        for _, _, wire in self.handles.values():
            if wire is not None:
                wire.visible = self.overlay.geometry.value
        self.overlay.render(self.view.robot, () if self.editing else self.active)
