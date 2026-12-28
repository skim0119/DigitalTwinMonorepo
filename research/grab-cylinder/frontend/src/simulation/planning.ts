import { api, consoleMode } from "../api"
import { $ } from "../dom"
import { renderPlans, usePlans } from "../Plans"
import { withProgress } from "../progress"
import { app, currentGoal } from "../session"
import { lock, recentRun, task } from "../tasks"
import type { Goal, Scene, RecentPlan, PlanResult, Selection } from "../types"
import { buttons, signed, status } from "../ui"
import { pause, seek, setPhases, showReplay, timeline } from "../visualization/playback"
import { build, draw, goal, orbit, scene, setPose, updateGoal } from "../visualization/viewer"
import { waypointEditor } from "../waypoints"

let restoreWorkspace: (panel: Panel, recall?: string) => void
export function onRestore(handler: typeof restoreWorkspace) {
  restoreWorkspace = handler
}
let goals: Goal[] = []
export type Panel = "cylinder" | "goal" | "plans"

export function tab(panel: Panel | "experiment") {
  document.body.classList.toggle("adjust", panel === "goal")
  document.body.classList.toggle("cylinderEdit", panel === "cylinder")
  $("cylinderTab").ariaPressed = String(panel === "cylinder")
  $("adjust").ariaPressed = String(panel === "goal")
  $("compare").ariaPressed = String(panel === "plans")
}
function navigateTo(panel: Panel) {
  if (app.experimentOpen) return restoreWorkspace(panel)
  pause()
  tab(panel)
  if (matchMedia("(min-width:891px)").matches) {
    const target = panel === "cylinder" ? "cylinderPanel" : panel === "goal" ? "goalPanel" : "planTools"
    $(target).scrollIntoView({ block: "nearest" })
    const control =
      panel === "cylinder"
        ? $("custom-x")
        : panel === "goal"
          ? $("position")
          : $("list").querySelector<HTMLButtonElement>('button[aria-pressed="true"]')
    control?.focus({ preventScroll: true })
    control?.scrollIntoView({ block: "nearest" })
  } else $("tabs").scrollIntoView({ block: "nearest" })
}
$("cylinderTab").onclick = () => navigateTo("cylinder")
$("adjust").onclick = $("nextGoal").onclick = () => navigateTo("goal")
$("compare").onclick = () => navigateTo("plans")
export function setGoal([d, z, a]: number[]) {
  app.sign = d
  $("position").value = String(z)
  $("angle").value = String(a)
  updateGoal()
}
function modelComparison(p: {
  winding: number
  model_check?: Record<
    string,
    {
      error?: string
      clear: boolean
      admissible: boolean
      ready: boolean
      winding: number
      gap_max_mm?: number
      turn: number
      wrapped: boolean
    }
  >
}) {
  return Object.entries(p.model_check || {})
    .map(([fit, x]) => {
      const name = app.scene.fits[fit]
      if (x.error) return name + " · " + x.error
      const status = []
      if (!x.clear) status.push("marker conflict")
      if (!x.admissible) status.push("overlap")
      if (!x.ready) status.push("release failed")
      if (x.winding && x.winding !== p.winding) status.push("reverse winding")
      const gap = x.gap_max_mm == null ? "" : " · " + x.gap_max_mm.toFixed(1) + " mm gap"
      return (
        name +
        " " +
        Math.round(x.turn) +
        "° · " +
        (status.join(", ") || (x.wrapped ? "wrap" : "partial")) +
        gap
      )
    })
    .join("  /  ")
}
export const algorithm = $("algorithm") as HTMLSelectElement
const isGuided = (value: string) => value === "guided_cem"
function updateGraspMode() {
  const guided = !app.scene.live && isGuided(algorithm.value)
  waypoints.mode(guided, app.scene.revision, currentGoal().join(","))
  if (goal) goal.visible = true
  $("diagram").hidden = false
  $("plan").textContent = app.scene.live
    ? "Plan batch"
    : guided
      ? "Plan through poses"
      : "Plan this goal"
}
algorithm.onchange = () => {
  updateGraspMode()
  draw()
}
function listRecentPlans(runs: RecentPlan[] = []) {
  $("recentRuns").hidden = false
  recentRun.replaceChildren(
    new Option(runs.length ? "Open in simulation…" : "No cached plans for this setup", ""),
  )
  for (const { id, time, goal, speed, algorithm } of runs) {
    const stamp = new Date(time * 1000).toLocaleTimeString()
    const target = goal
      ? (goal[0] < 0 ? "CW" : "CCW") + " · " + signed(goal[1]) + " mm · " + goal[2] + "°"
      : "Auto"
    const name = algorithms[algorithm]
    recentRun.add(
      new Option([stamp, name, target, Math.round(speed * 100) + "%"].filter(Boolean).join(" · "), id),
    )
  }
}
recentRun.onchange = () => {
  const recall = recentRun.value
  recentRun.value = ""
  if (!recall || app.busy || app.updating) return
  if (app.experimentOpen) return restoreWorkspace("goal", recall)
  task("Opening saved run…", () => openSavedRun(recall))
}
export async function openSavedRun(recall: string) {
  pause()
  const data = await api("plan", { recall })
  clearPlans()
  showPlans(data)
}
export function showPlans(data: PlanResult, index = 0) {
  if (data.blocked) {
    waypoints.blocked(data)
    throw Error("No clear trajectory found. Adjust the approach or grasp.")
  }
  if (data.recent) {
    app.scene.recent = data.recent
    listRecentPlans(data.recent)
  }
  $("compare").disabled = false
  tab("plans")
  app.result = data
  $("list").classList.toggle("alternatives", !data.session)
  renderPlans(data.trials, !!data.session, index, select)
  $("timeline").hidden = false
  $("hardware").hidden = !data.session
  $("run").disabled = true
  if (data.session) {
    $("summary").textContent =
      data.duration.toFixed(1) +
      " s plus settling · " +
      data.peak.toFixed(2) +
      " kgf peak · " +
      Math.round(data.speed * 100) +
      "% speed"
    $("clips").hidden = !app.scene.clips
  }
  select(index)
}
export function select(i: number) {
  pause()
  app.trial = app.result.trials[i]
  timeline.replay = "nominal"
  $("feedback").hidden =
    !!app.trial.path_kgf || !app.result.plan_id || app.scene.live || !!app.trial.verified
  $("deploy").hidden = !app.hasLab || app.custom || !app.result.plan_id
  $("deploy").disabled = app.busy || !!app.scene.moved || (!!app.trial.nominal && !app.trial.verified)
  $("tracking").hidden = !app.trial.comparison
  if (app.trial.comparison) showReplay("nominal")
  const p = app.trial.prediction
  const transfer = modelComparison(p)
  const gap = p.gap_max_mm == null ? "" : "Max gap " + p.gap_max_mm.toFixed(1) + " mm"
  const spacing =
    p.marker_spacing_mm == null ? "" : "Closest markers " + p.marker_spacing_mm.toFixed(1) + " mm"
  const change =
    app.trial.nominal?.side && app.trial.nominal.side !== p.side && p.side
      ? app.trial.nominal.side + " → " + p.side
      : ""
  const readiness =
    app.hasLab && !app.custom
      ? app.trial.verified
        ? "VFP motion verified · " +
          Math.round(app.trial.speed * 100) +
          "% speed" +
          (!p.min_links ? " · No sustained hold" : !p.winding ? " · No sustained winding" : "")
        : app.result.speed < 0.25
          ? "Simulation only · Choose at least 25% speed"
          : app.trial.nominal
            ? "Verification expired · Optimize again"
            : "Deploy checks this motion at the current rest"
      : ""
  status(
    "transfer",
    [app.trial.path_note, readiness, change, gap, spacing, transfer && "Same targets with " + transfer]
      .filter(Boolean)
      .join(" · "),
  )
  usePlans.setState({ selected: i })
  $("time").max = String((app.trial.stop - app.trial.start) / 60)
  setPhases()
  const g = app.trial.goal || [p.winding, p.axial_mm ?? 0, p.angle_deg ?? 90]
  setGoal(g)
  app.dirty = false
  if (app.result.session) {
    const indices = goals.flatMap((g, k) =>
      !+$("group").value || g[0] === +$("group").value ? [k] : [],
    )
    editing = indices[i % indices.length]
    renderQueue()
  } else if (app.scene.live) {
    goals[editing] = currentGoal()
    renderQueue()
  }
  $("optimize").disabled = app.busy || !app.result.plan_id
  $("plans").textContent = app.result.session
    ? "Batch prediction"
    : app.result.trials.length +
      (app.result.trials.length === 1 ? " simulated plan" : " simulated plans") +
      (app.result.elapsed_s ? " · " + Math.round(app.result.elapsed_s) + " s" : "")
  if (app.result.algorithm) {
    algorithm.value = app.result.algorithm
    updateGraspMode()
    $("plans").textContent = algorithms[app.result.algorithm] + " · " + $("plans").textContent
  }
  waypoints.show(app.result, app.trial)
  $("ringKey").textContent = app.trial.goal ? "Goal" : "Suggested goal"
  if (!app.result.session)
    $("speed").value =
      [...$("speed").options].find((o) => +o.value === (app.trial.speed ?? app.result.speed))?.value ||
      "1"
  seek(
    (app.trial.hold - app.trial.start) / 60 + Math.min(0.5, (app.trial.release - app.trial.hold) / 120),
  )
  timeline.restart = true
}
export async function refineRow(
  data: Selection["data"],
  index: number,
  revision: string,
  speed: number,
) {
  const row = data.trials[index]
  const physical = app.hasLab && !app.custom && data.speed >= 0.25
  if (physical && !consoleMode.physical_optimize)
    throw Error("Restart the planner to verify physical plans.")
  try {
    const path = app.experimentOpen ? "simulation/refine" : "refine"
    const updated = await withProgress(path, { plan_id: data.plan_id, index, revision, speed })
    if (physical && !updated.trial.verified) throw Error("Physical verification unavailable.")
    data.plan_id = updated.plan_id
    data.trials[index] = updated.trial
    delete data.distances
  } catch (err) {
    delete row.verified
    throw err
  }
}
$("optimize").onclick = () => {
  if (!app.result?.plan_id || app.dirty) return
  const index = app.result.trials.indexOf(app.trial)
  task("Optimizing plan " + (index + 1) + "…", async () => {
    pause()
    try {
      await refineRow(app.result, index, app.scene.revision, +$("speed").value)
    } finally {
      showPlans(app.result, index)
    }
    timeline.restart = true
    buttons("list")[index].scrollIntoView({ block: "nearest" })
  })
}
$("simulateMpc").onclick = () => {
  if (!app.result?.plan_id || app.dirty || !$("seed").reportValidity()) return
  task("Simulating MPC…", async () => {
    pause()
    app.trial.comparison = await withProgress("mpc", {
      plan_id: app.result.plan_id,
      index: app.result.trials.indexOf(app.trial),
      seed: +$("seed").value,
      markers: $("sensors").value,
    })
    showReplay("mpc")
    seek(app.trial.hold / 60 + 0.5)
    timeline.restart = true
  })
}
let editing = 0
function renderQueue() {
  $("queue").replaceChildren()
  goals.forEach(([d, z, a], i) => {
    const row = document.createElement("div")
    row.className = "row"
    const button = document.createElement("button")
    button.textContent =
      (i === editing ? "Editing " : "Goal ") +
      (i + 1) +
      " · " +
      (d < 0 ? "CW" : "CCW") +
      " · " +
      signed(z) +
      " mm · " +
      a +
      "°"
    button.onclick = () => {
      editing = i
      setGoal(goals[i])
      renderQueue()
    }
    const remove = document.createElement("button")
    remove.textContent = "Remove"
    remove.disabled = goals.length === 1
    remove.onclick = () => {
      goals.splice(i, 1)
      editing = 0
      setGoal(goals[0])
      edit()
    }
    row.append(button, remove)
    $("queue").append(row)
  })
}
export function edit() {
  if (!app.scene) return
  pause()
  if (!app.experimentOpen) tab("goal")
  $("outdated").hidden = !app.trial
  $("deploy").disabled = true
  app.dirty = true
  updateGoal()
  if (!app.scene.live && isGuided(algorithm.value)) waypoints.editGoal(currentGoal().join(","))
  $("ringKey").textContent = "New goal"
  $("optimize").disabled = true
  $("hardware").hidden = true
  $("feedback").hidden = true
  timeline.replay = "nominal"
  if (app.trial) seek(+$("time").value)
  if (app.scene.live) {
    goals[editing] = currentGoal()
    renderQueue()
  }
  if (app.result) {
    $("plans").textContent = "Previous prediction"
    if (app.result.session) clearPlans()
  }
}
$("add").onclick = () => {
  goals.push(currentGoal())
  editing = goals.length - 1
  edit()
}
for (const id of ["position", "angle", "rounds", "speed", "group"]) $(id).oninput = edit
buttons("directions").forEach(
  (b) =>
    (b.onclick = () => {
      app.sign = +b.dataset.sign
      edit()
    }),
)
export function clearPlans() {
  $("compare").disabled = !app.experimentOpen
  $("outdated").hidden = true
  $("deploy").hidden = true
  pause()
  app.trial = app.result = null
  $("timeline").hidden = $("hardware").hidden = true
  $("feedback").hidden = true
  renderPlans([], false, -1, select)
  waypoints.show(null, null)
  status("transfer", "")
  $("optimize").disabled = true
  $("plans").textContent = app.scene?.live ? "Batch prediction" : "Simulated alternatives"
}
export function describe(s: Scene, keepView = false) {
  listRecentPlans(s.recent)
  const previous = keepView ? currentGoal() : null
  const fit = $("material").value
  $("material").replaceChildren(
    ...Object.entries(s.fits).map(([id, label]) => new Option(String(label), id)),
  )
  $("material").hidden = s.live || Object.keys(s.fits).length < 2
  if (!s.live && s.fits[fit]) $("material").value = fit
  $("fitWarning").hidden = $("material").value !== "profile"
  $("editor").hidden = $("setup").hidden = false
  document.body.classList.toggle("live", s.live)
  $("mode").textContent = s.live
    ? "Physical rig"
    : app.fallbackReason
      ? "Mocap unavailable"
      : "Simulation"
  $("name").textContent = s.cylinder
  $("dimensions").textContent = "Ø" + s.radius * 2 + " × " + s.length + " mm"
  $("facts").replaceChildren()
  const facts = [
    ...(s.custom
      ? ["Custom placement · No mocap", app.fallbackReason]
      : ["Snapshot at " + new Date().toLocaleTimeString(), "Tracking · " + s.tracked.join(", ")]),
    "Center XYZ · " + s.geom.center_mm.map((v) => v.toFixed(1)).join(", ") + " mm",
    s.live ? "Measured start required" : "Nominal rest · 0.1 kgf preload",
    s.tip != null ? (s.assumed ? "Assumed" : "Configured") + " tip offset · " + s.tip + " mm" : "",
    app.hasLab ? "Video is controlled in Experiment." : "XRKineScope · Not connected to planner",
  ]
  if (s.missing.length) facts.push("Missing for physical planning · " + s.missing.join(", "))
  if (s.side != null) facts.push("End passes · Single-marker tip only. The two-marker mount is blocked.")
  for (const fact of facts.filter(Boolean)) {
    const p = document.createElement("p")
    p.textContent = fact
    $("facts").append(p)
  }
  $("position").min = String(
    s.side == null ? Math.floor(-s.length / 2) + 1 : Math.floor(s.side + 20) + 1,
  )
  $("position").max = String(Math.ceil(s.length / 2 - (s.side == null ? 0 : 10)) - 1)
  $("rounds").value = String(s.rounds)
  if (![...$("speed").options].some((o) => +o.value === s.speed))
    $("speed").add(new Option(Math.round(s.speed * 100) + "%", String(s.speed)))
  $("speed").value = [...$("speed").options].find((o) => +o.value === s.speed).value
  $("batch").hidden = !s.live
  $("algorithmRow").hidden = s.live || !algorithm.length
  $("groupRow").hidden = !s.clips
  $("group").value = "0"
  $("report").textContent = s.live ? "Physical mode · Check the rig before starting." : ""
  goals = s.goals.map((g) => [...g])
  editing = 0
  build(keepView)
  setGoal(previous || (s.live ? goals[0] : [1, 0, 90]))
  updateGraspMode()
  if (s.live) renderQueue()
  $("roi").replaceChildren()
  $("setup").inert = false
  for (const cam of s.cameras || []) {
    const label = document.createElement("label")
    label.textContent = cam.name + " · ROI (x y width height, full or saved)"
    const box = document.createElement("input")
    box.value = cam.roi_px?.join(" ") ?? (cam.roi_px === null ? "full" : "saved")
    box.onchange = edit
    label.append(box)
    $("roi").append(label)
  }
}
export async function plan(auto: boolean) {
  pause()
  if (!app.scene.live && isGuided(algorithm.value)) waypoints.request()
  $("hardware").hidden = true
  clearPlans()
  status("waiting", auto ? "Searching both sides…" : "Simulating motion…")
  const data = await submitPlan({
    planner: "pathway",
    auto,
    fit: $("material").value,
    goals: auto ? [] : app.scene.live ? goals : [currentGoal()],
    algorithm: app.scene.live ? undefined : algorithm.value || undefined,
    group: +$("group").value,
    roi: [...$("roi").querySelectorAll("input")].map((el) => el.value.trim()),
    rounds: app.scene.live ? +$("rounds").value : 1,
    speed: +$("speed").value,
  })
  showPlans(data)
}

function submitPlan(args: Record<string, unknown> & { algorithm?: string }) {
  if (isGuided(args.algorithm)) {
    args.goals = [currentGoal()]
    args.speed = 1
    if (!args.preview_waypoint && !args.waypoint_goal) args.waypoints = waypoints.request()
  }
  return withProgress("plan", args)
}

export const waypoints = waypointEditor(consoleMode.waypoint_limits, {
  changed: edit,
  draw,
  scene,
  orbit,
  geometry: () =>
    api("plan", {
      planner: "pathway",
      algorithm: "guided_cem",
      geometric_preview: true,
      goals: [currentGoal()],
    }),
  rest: () => {
    let z = 0
    return app.scene.rest ?? app.scene.lengths.map((length) => [0, 0, (z -= length)])
  },
  ready: () => !app.busy && !app.updating,
  cancelGrasp: (id) => api(app.hasLab ? "simulation/plan" : "plan", { cancel_grasp: id }),
  endpoints: (id) =>
    api("plan", {
      planner: "pathway",
      algorithm: "guided_cem",
      waypoint_goal: true,
      grasp_id: id,
      goals: [currentGoal()],
    }),
  display: (xyz) => {
    pause()
    setPose(xyz)
  },
  preview: async (points, final) => {
    if (app.busy) throw Error("Wait for the current simulation.")
    lock(true)
    pause()
    try {
      return await submitPlan({
        planner: "pathway",
        algorithm: "guided_cem",
        preview_waypoint: true,
        waypoints: points,
        final,
        rounds: 1,
        speed: +$("speed").value,
      })
    } finally {
      lock(false)
    }
  },
})
export const algorithms: Record<string, string> = consoleMode.algorithms ?? {}
for (const [id, label] of Object.entries(algorithms)) algorithm.add(new Option(label, id))
