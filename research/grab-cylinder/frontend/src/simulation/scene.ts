import type { Scene } from "../types"
import { api } from "../api"
import { $ } from "../dom"
import { app } from "../session"
import { lock, task } from "../tasks"
import { errorMessage, status } from "../ui"
import { V, build, draw, model, updateGoal } from "../visualization/viewer"
import { testInitialMachines } from "./machines"
import { clearPlans, describe, plan, tab, waypoints } from "./planning"

// Only the cylinder editor persists. Never restore a tracked snapshot or a job.
export const defaults = {
  center: [37, -55, -137],
  yaw: -151.5,
  elevation: 31.3,
  radius: 20,
  length: 180,
  pair: 29.5,
  tip: 8,
  roll: 0,
}
type Placement = typeof defaults
let measured: Placement = null,
  useMeasured = false,
  pending: { values: Placement; revision: number; temporary: boolean } = null,
  version = 0
let beforeExample: Placement = null
const storeKey = "grasp-planner.custom.v1"
export let saved: { on?: boolean; values?: ReturnType<typeof fromSnapshot> } = {}
try {
  saved = JSON.parse(localStorage.getItem(storeKey)) || {}
} catch {}
function remember(values = saved.values) {
  saved = { on: app.custom && !app.fallbackReason, values }
  try {
    localStorage.setItem(storeKey, JSON.stringify(saved))
  } catch {}
}
function fromSnapshot(s: Scene) {
  const [x, y, z] = s.geom.axis,
    yaw = Math.atan2(y, x)
  const tangent = V(-Math.sin(yaw), Math.cos(yaw), 0)
  const radial = s.markers ? V(...s.markers[1]).sub(V(...s.markers[2])) : tangent
  const roll = Math.atan2(radial.dot(V(x, y, z).cross(tangent)), radial.dot(tangent))
  return {
    center: s.geom.center_mm,
    yaw: (yaw * 180) / Math.PI,
    elevation: (Math.atan2(z, Math.hypot(x, y)) * 180) / Math.PI,
    roll: (roll * 180) / Math.PI,
    length: s.length,
    radius: s.radius,
    pair: s.side == null ? 30 : s.side + s.length / 2,
    tip: s.tip ?? 8,
  }
}
const controls: Record<string, { slider: HTMLInputElement; number: HTMLInputElement }> = {}
function addFields(container: string, fields: [string, string, number, number][]) {
  const group = document.createElement("div")
  group.className = "fields"
  for (const [key, name, min, max] of fields) {
    const label = document.createElement("label")
    const number = document.createElement("input"),
      slider = document.createElement("input")
    number.type = "number"
    slider.type = "range"
    number.id = "custom-" + key
    label.htmlFor = number.id
    label.textContent = name
    slider.setAttribute("aria-label", name + " slider")
    for (const el of [number, slider]) {
      Object.assign(el, { min, max, step: "0.1" })
      el.oninput = () => {
        if (el === slider) number.value = slider.value
        else if (number.value && number.validity.valid) slider.value = number.value
        changeScene()
      }
    }
    number.required = true
    const field = document.createElement("div")
    label.append(number)
    field.append(label, slider)
    group.append(field)
    controls[key] = { number, slider }
  }
  $(container).append(group)
}
addFields("poseFields", [
  ["x", "X · mm", -500, 500],
  ["y", "Y · mm", -500, 500],
  ["z", "Z · mm", -500, 500],
])
addFields("poseFields", [
  ["yaw", "Azimuth · °", -180, 180],
  ["elevation", "Elevation · °", -79, 90],
])
addFields("poseFields", [
  ["radius", "Radius · mm", 5, 80],
  ["length", "Length · mm", 60, 500],
])
addFields("markerFields", [
  ["pair", "Pair from mount · mm", 0, 468],
  ["tip", "Tip offset · mm", 0, 25],
])
addFields("markerFields", [["roll", "Marker roll · °", -180, 180]])

function setControls(values: Placement) {
  const { center, ...dimensions } = values
  const [x, y, z] = center
  const fields: Record<string, number> = { ...dimensions, x, y, z }
  for (const [key, { slider, number }] of Object.entries(controls)) {
    if (key === "pair") slider.max = number.max = "468"
    slider.value = String(Math.round(fields[key] * 10) / 10)
    number.value = slider.value
  }
  changeScene(!!beforeExample)
}
function changeScene(temporary = false) {
  waypoints.invalidate()
  tab("cylinder")
  const revision = ++version
  pending = null
  clearPlans()
  status("error", "")
  const { length, pair } = controls
  if (length.number.validity.valid) {
    const max = +(+length.number.value - 32).toFixed(1)
    if (max < +pair.number.max && +pair.number.value > max) pair.number.value = String(max)
    pair.slider.max = pair.number.max = String(max)
  }
  const fields: Record<string, number> = {}
  for (const [key, { number }] of Object.entries(controls)) {
    if (!number.validity.valid) {
      app.scene = null
      $("usable").textContent = ""
      status(
        "error",
        number.labels[0].textContent + " · Enter " + number.min + " to " + number.max + ".",
      )
      lock(false)
      return
    }
    fields[key] = +number.value
  }
  const { x, y, z, ...rest } = fields
  const values = { ...rest, center: [x, y, z] } as Placement
  pending = { values, revision, temporary }
  if (!app.updating) updateScene()
}
async function updateScene() {
  app.updating = true
  lock(false)
  while (pending) {
    const { values, revision, temporary } = pending
    pending = null
    try {
      const snapshot = await api("custom", { values })
      if (revision !== version) continue
      const keepView = !!app.scene?.custom
      app.scene = snapshot
      model.visible = true
      describe(app.scene, keepView)
      $("usable").textContent = +(values.length - values.pair - 30).toFixed(1) + " mm usable"
      $("ringKey").textContent = "Goal"
      if (!temporary) remember(values)
    } catch (err) {
      if (revision === version) {
        app.scene = null
        status("error", errorMessage(err))
      }
    }
  }
  app.updating = false
  lock(false)
}
export function switchSource(on: boolean, example: Placement = null, reason = "") {
  app.fallbackReason = reason
  const url = new URL(location.href)
  url.searchParams.delete("upright")
  if (on && !reason) url.searchParams.set("custom", "")
  else url.searchParams.delete("custom")
  history.replaceState(null, "", url)
  $("experiment").hidden = !app.hasLab || on
  app.custom = on
  $("refresh").title = on ? "Retry mocap" : "Refresh mocap"
  $("refresh").ariaLabel = $("refresh").title
  beforeExample = null
  clearPlans()
  app.scene = null
  model.visible = false
  draw()
  document.body.classList.remove("live")
  $("custom").setAttribute("aria-checked", String(on))
  $("custom").title = reason
    ? "Mocap unavailable. Refresh to retry."
    : on
      ? "Reconnect to mocap"
      : "Use a custom cylinder"
  $("cylinderPanel").hidden = $("cylinderTab").hidden = !on
  $("batch").hidden = $("diagram").hidden = $("setup").hidden = true
  $("material").hidden = $("fitWarning").hidden = true
  $("editor").hidden = !on
  $("facts").replaceChildren()
  $("report").textContent = ""
  $("dimensions").textContent = ""
  $("name").textContent = on ? "Custom cylinder" : "Motion capture"
  $("mode").textContent = on ? "Simulation" : "Mocap"
  $("restore").textContent = measured ? "Use last mocap" : "Reset"
  tab(on ? "cylinder" : "plans")
  status("error", "")
  status("waiting", on ? "" : "Refresh to read the cylinder from mocap.")
  lock(false)
  remember()
  if (on) {
    const values = useMeasured ? measured : saved.values || defaults
    if (example) {
      beforeExample = values
      $("restore").textContent = "Restore"
    }
    setControls(example || values)
    useMeasured = false
  }
}
$("restore").onclick = () => {
  const original = beforeExample || measured || defaults
  beforeExample = null
  $("restore").textContent = measured ? "Use last mocap" : "Reset"
  setControls(original)
}
export function refresh() {
  if (app.custom) switchSource(false)
  task("Reading mocap…", async () => {
    clearPlans()
    app.scene = null
    model.visible = false
    $("diagram").hidden = true
    draw()
    $("mode").textContent = "Snapshot"
    $("name").textContent = "Cylinder"
    $("dimensions").textContent = ""
    $("facts").replaceChildren()
    $("report").textContent = ""
    try {
      app.scene = await api("refresh")
    } catch (err) {
      // Only a missing preview snapshot can fall back. Never substitute a
      // simulated scene in Experiment, or when a measured plan fails.
      if (app.experimentOpen) throw err
      switchSource(true, null, errorMessage(err) || "No mocap snapshot")
      return
    }
    // A missing snapshot should never wait on a remote GPU probe.
    if (checkMachinesOnRefresh) {
      checkMachinesOnRefresh = false
      status("waiting", "Checking machines…")
      await testInitialMachines()
    }
    measured = fromSnapshot(app.scene)
    useMeasured = true
    model.visible = true
    describe(app.scene)
    if (!app.scene.live) {
      tab("goal")
    } else tab("plans")
  })
}
$("auto").onclick = $("customSearch").onclick = () => task("Searching…", () => plan(true))
$("material").onchange = () => {
  clearPlans()
  $("fitWarning").hidden = $("material").value !== "profile"
  build(true)
  updateGoal()
  status("error", "")
  status("waiting", "")
}
$("plan").onclick = () => task("Planning…", () => plan(false))
$("refresh").onclick = refresh
$("custom").onclick = () => {
  switchSource(!app.custom)
  if (!app.custom) refresh()
}

let checkMachinesOnRefresh = false
export function initialRefresh() {
  checkMachinesOnRefresh = true
  refresh()
}
