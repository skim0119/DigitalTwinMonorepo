import type { Scene, PlanResult, Trial, Selection, ProfileTiming } from "../types"
import * as T from "three"
import { profileEditor as createProfileEditor } from "../actuation"
import { api, consoleMode } from "../api"
import { $ } from "../dom"
import { withProgress } from "../progress"
import { app, currentGoal, params } from "../session"
import { searchServers } from "../simulation/machines"
import { clearPlans, refineRow, showPlans } from "../simulation/planning"
import { refresh } from "../simulation/scene"
import { task } from "../tasks"
import { status } from "../ui"
import { pause, seek, timeline } from "../visualization/playback"
import { addTrack, renderTrial } from "../visualization/trial"
import {
  V,
  axis,
  build,
  center,
  draw,
  mesh,
  model,
  orbit,
  resize,
  targetPosture,
} from "../visualization/viewer"
import { bindRunControls } from "./control"
import { formatBytes, recordingList } from "./recordings"

document.body.classList.toggle("lab", app.hasLab)

const listRuns = recordingList(openProfile)
export const rigPage = app.hasLab && params.has("rig")
const workspacePage = app.hasLab && !params.has("recording") && !params.has("profile")
if (workspacePage) {
  const title = rigPage ? "Live rig" : "Planning"
  document.title = title + " · SpiRob"
  document.querySelector("h1").textContent = title
  $("rigSetup").hidden = false
  $("rigSetup").textContent = (rigPage ? "Planning" : "Live rig") + " ↗"
  window.name = workspaceName(rigPage)
}

if (!rigPage && !params.has("profile") && !params.has("recording")) {
  const planningWindow: WorkspaceWindow = window
  planningWindow.takePlan = (target) => {
    if (pendingPlan?.target !== target) return
    const selection = pendingPlan.selection
    pendingPlan = null
    return selection
  }
}
const { tipSource, showTip, updateVideo } = bindRunControls(liveRefresh, listRuns, openRun, () =>
  trackingPending() ? undefined : wantsTracking() ? trackingToken : null,
)

// Reuse the other tab without navigating it. Reloading loses the live heartbeat.
function workspaceName(rig: boolean) {
  return "spirob-" + location.port + (rig ? "-rig" : "-planning")
}
export type WorkspaceWindow = Window & {
  receivePlan?: (selection: Selection) => void
  takePlan?: (target: Window) => Selection | undefined
}
let pendingPlan: { target: Window; selection: Selection } | null = null
function openWorkspace(deploy = false) {
  if (deploy && (app.busy || app.custom || !app.trial || app.dirty || !app.result?.plan_id)) return
  const peer: WorkspaceWindow = window.open("", workspaceName(!rigPage))
  if (!peer) {
    status("error", "Allow pop-ups for this planner to open the other page.")
    return
  }
  peer.focus()
  if (deploy) {
    const index = app.result.trials.indexOf(app.trial)
    // Transfer only the selected row. The server checks revision, ID and index.
    const selection: Selection = structuredClone({
      scene: app.scene,
      index,
      goal: currentGoal(),
      time: +$("time").value,
      speed: String(app.trial.speed ?? app.result.speed),
      data: {
        plan_id: app.result.plan_id,
        speed: app.result.speed,
        trials: { [index]: app.trial },
        waypoints: app.result.waypoints,
      },
    })
    if (peer.receivePlan) return peer.receivePlan(selection)
    pendingPlan = { target: peer, selection }
  }
  if (peer.location.href === "about:blank") peer.location.replace(rigPage ? "/" : "/?rig")
}
$("rigSetup").onclick = () => openWorkspace()
$("deploy").onclick = () => openWorkspace(true)
function selectedSummary(row: Trial, index: number) {
  const p = row.prediction
  const direction = (row.goal?.[0] ?? app.sign) < 0 ? "Clockwise" : "Counterclockwise"
  $("selectedPlan").querySelector("h2").textContent = `Plan ${index + 1} · ${direction}`
  $("selectedPlan").querySelector("p").textContent = row.profile_edited
    ? "Preview outdated"
    : [
        p.axial_mm != null && Math.round(p.axial_mm) + " mm",
        p.angle_deg != null && Math.round(p.angle_deg) + "°",
        (p.turn ?? p.min_turn_deg) != null && Math.round(Math.abs(p.turn ?? p.min_turn_deg)) + "° wrap",
      ]
        .filter(Boolean)
        .join(" · ")
  $("selectedPlan").hidden = false
}
export function receivePlan(selection: Selection) {
  if (app.busy || !$("forcePanel").hidden || !$("confirmRig").hidden) {
    status("error", "Live rig is busy. Deploy again when ready.")
    return
  }
  pause()
  app.previewSession = selection
  const row = selection.data.trials[selection.index]
  selectedSummary(row, selection.index)
  $("pointSpeed").value = selection.speed
  $("pointSpeed").disabled = !!row.path_kgf
  deploySelected()
}
export function pointPanel(on: boolean) {
  app.experimentOpen = on
  $("compare").disabled = !on && !app.previewSession?.data
  $("tabs").hidden = $("custom").hidden = on
  document.body.classList.remove("review")
  document.body.classList.toggle("point", on)
  document.body.classList.toggle("live", on)
  $("pointPanel").hidden = !on
  $("tipSetup").hidden = params.has("recording") || params.has("profile")
  $("selectedPlan").hidden = true
  $("ringKey").textContent = on ? "Measured tip" : "Goal"
  document.querySelector(".legend span").textContent = on ? "Twin" : "Arm"
  $("ringKey").hidden = false
  $("refresh").onclick = on ? liveRefresh : refresh
  $("confirmRig").hidden = true
  $("returnLive").hidden = true
  if (on) {
    $("mode").textContent = "Physical rig"
    updateVideo()
    listRuns(consoleMode.recordings)
    $("editor").hidden = $("setup").hidden = true
  }
}
function pidReady() {
  if (consoleMode.point_protocol === "grab-cylinder/point-pid-1") return true
  status("error", "Restart the planner with the force PID update before deploying.")
  return false
}
$("manualProfile").onclick = () => openProfile("manual")
$("resumeEdit").onclick = () => openProfile("reuse", consoleMode.last_edit)
function openProfile(action: "reuse" | "manual", parent?: string) {
  if (!pidReady()) return
  return task("Reading the current rest for the next round…", async () => {
    await readLive()
    const view = await api(action, {
      parent,
      goal: app.previewSession?.goal || currentGoal(),
      speed: +$("pointSpeed").value,
    })
    showTrial(view)
    $("resumeEdit").hidden = true
    $("routes").hidden = true
    $("name").textContent =
      action === "manual"
        ? "New force profile"
        : "Round " +
          app.trial.repetition +
          (app.trial.trajectory_session ? " · Earlier trajectory" : " · No saved trajectory")
    $("editForces").disabled = $("startRig").disabled = false
    openForces()
    $("startRig").textContent =
      action === "manual" ? "Start profile" : "Start round " + app.trial.repetition
  })
}
function resetRig() {
  $("controlMode").hidden = true
  $("controlLaw").value = "forward"
  trackingToken = null
  $("resumeEdit").hidden = true
  $("manualProfile").hidden = true
  if (!params.has("recording")) $("routes").hidden = false
  clearPlans()
  document.body.classList.remove("review")
  $("startRig").textContent = "Start motion"
  $("editForces").disabled = $("startRig").disabled = true
  $("comparison").hidden = $("confirmRig").hidden = true
  status("rigStatus", "")
  status("routeNote", "")
}
export function measuredScene(s: Scene) {
  app.scene = s
  model.visible = true
  $("ringKey").hidden = false
  $("name").textContent = s.cylinder
  $("dimensions").textContent = "Ø" + s.radius * 2 + " × " + s.length + " mm"
  $("diagram").hidden = true
  build(!!app.previewSession?.scene)
  if (!s.rest) $("dimensions").textContent += " · Nominal arm"
  mesh(new T.SphereGeometry(4), 0xba2367, model, true).position.fromArray(s.geom.markers_mm.arm_tip)
  draw()
}
async function readLive(deploying = false) {
  if (!deploying) {
    app.previewSession = null
    $("selectedPlan").hidden = true
  }
  resetRig()
  app.scene = null
  model.visible = false
  draw()
  document.body.classList.add("live")
  $("mode").textContent = "Physical rig"
  $("name").textContent = "Live setup"
  $("dimensions").textContent = ""
  listRuns(consoleMode.recordings)
  $("tipReading").textContent = ""
  const snapshot = await api("refresh", { tip_source: tipSource.value })
  showTip(snapshot)
  measuredScene(snapshot)
  $("manualProfile").hidden = deploying
  $("resumeEdit").hidden = deploying || !consoleMode.last_edit
  if (!deploying) $("pointSpeed").disabled = false
  const previous = app.previewSession?.scene
  if (previous) {
    const old = previous.geom
    previous.moved =
      center.distanceTo(V(...old.center_mm)) > 3 || axis.angleTo(V(...old.axis)) > (3 * Math.PI) / 180
  }
}
export function liveRefresh() {
  return task("Reading base, R20 and tip…", readLive)
}
$("returnLive").onclick = liveRefresh
let trackingToken: string | null = null
const wantsTracking = () => $("controlLaw").value === "tip"
const trackingPending = () => wantsTracking() && !trackingToken
function invalidateTracking() {
  if (trackingToken && app.trial?.showTip && app.result?.session) {
    delete app.trial.trackingFrames
    build(true)
    targetPosture(app.trial.terminal_mm)
    app.trial.showTip = app.trial.planned ? addTrack(app.trial.planned, 0x214c83) : () => {}
    seek(+$("time").value)
  }
  trackingToken = null
  $("confirmRig").hidden = true
  $("trackingOptions").hidden = !wantsTracking()
  $("prepareTracking").hidden = false
  status("trackingStatus", "Uses the current forces. Missing tip data fades corrections to zero.")
  $("startRig").disabled = !app.result?.session || trackingPending()
}
$("controlLaw").onchange = invalidateTracking
const trackingInputs = [$("tipGain"), $("tipLimit"), $("tipWrap")]
for (const input of trackingInputs) input.oninput = invalidateTracking
$("prepareTracking").onclick = () => {
  if (!app.result?.session || !trackingInputs.every((input) => input.reportValidity())) return
  task("Computing tip response…", async () => {
    const time = +$("time").value
    pause()
    const [gain, limit, wrap] = trackingInputs.map((input) => input.valueAsNumber)
    const prep = await withProgress("prepare-tracking", {
      server: searchServers(),
      settings: { gain, limit, wrap },
    })
    trackingToken = prep.token
    $("prepareTracking").hidden = true
    $("startRig").disabled = false
    status(
      "trackingStatus",
      "Ready · " +
        prep.compute +
        " · " +
        prep.seconds.toFixed(1) +
        " s · Corrections fade on tracking loss.",
    )
    build(true)
    app.trial.trackingFrames = prep.frames
    targetPosture(app.trial.terminal_mm)
    const track = addTrack(prep.reference, 0x007668)
    app.trial.showTip = (i) => track(i)
    seek(time)
  })
}

export function showTrial(data: PlanResult) {
  trackingToken = null
  renderTrial(data)
  invalidateTracking()
}
export async function openRun(id: string) {
  resetRig()
  $("tipReading").textContent = "Detect the tip for the next run."
  const data = await api("recording", { id })
  measuredScene(data.scene)
  showTrial(data)
  document.body.classList.add("review")
  listRuns(consoleMode.recordings, id)
  const a = data.recording
  $("comparison").hidden = false
  $("mode").textContent = a.tracking ? "Tip tracking · Replay" : "Replay"
  $("pointStats").textContent = !app.trial.planned
    ? "No simulated reference"
    : a.rms_mm == null
      ? "No paired samples"
      : "Hold mean " +
        (a.hold_mm == null ? "unavailable" : a.hold_mm.toFixed(1) + " mm") +
        " · Motion RMS " +
        a.rms_mm.toFixed(1) +
        " mm"
  if (a.peak != null) $("pointStats").textContent += " · Peak " + a.peak.toFixed(2) + " kgf"
  if (a.marker_spacing_mm != null)
    $("pointStats").textContent += " · Closest markers " + a.marker_spacing_mm.toFixed(1) + " mm"
  if (!app.trial.measured) $("tipDelta").textContent = a.status
  const timing =
    a.command_seconds == null
      ? ""
      : a.command_seconds.toFixed(2) + " s elapsed · " + a.plan_seconds.toFixed(2) + " s into plan"
  const counts = a.matched == null ? "" : a.matched + " / " + a.commands + " commands paired with mocap"
  const sizes = consoleMode.recordings.find((row) => row.id === id)?.bytes
  const streams =
    sizes &&
    [
      ["mocap", "Mocap"],
      ["controls", "Tendons"],
      ["auxiliary", "Auxiliary"],
    ]
      .filter(([key]) => sizes[key] != null)
      .map(([key, label]) => label + " " + formatBytes(sizes[key]))
      .join(" · ")
  $("runDetails").textContent = [
    a.status,
    timing,
    counts,
    sizes &&
      "Local folder · " +
        formatBytes(sizes.total) +
        (a.cameras.length ? " (excludes XRKineScope video)" : ""),
    streams,
    a.error && "Controller log · " + a.error,
    a.record?.mocap === false ? "Mocap off" : a.valid + " / " + a.frames + " mocap frames",
    a.record?.controls === false && "Tendon recording off",
    a.record?.auxiliary === false && "Auxiliary recording off",
    a.cameras.join(", ") || "No video",
    a.path,
  ]
    .filter(Boolean)
    .join("\n")
}
async function loadPath(time: number, edit: { values: number[][]; simulate: boolean; timing?: ProfileTiming } = null) {
  const { data, index, scene } = app.previewSession
  const view = edit
    ? await api("edit-deployed-path", edit)
    : await api("deploy", {
        plan_id: data.plan_id,
        index,
        preview_revision: scene.revision,
        pathway: true,
        speed: data.trials[index].speed,
      })
  if (view.row) data.trials[index] = view.row
  const row = data.trials[index]
  app.scene = { ...scene, revision: view.revision, live: true }
  if (view.draft) {
    view.trials = [{ ...row }]
    view.profile = row.profile
  }
  view.pathway = true
  showTrial(view)
  app.trial.terminal_mm = row.terminal_mm
  targetPosture(app.trial.terminal_mm)
  seek(time)
  selectedSummary(row, index)
  $("name").textContent =
    "Plan " +
    (index + 1) +
    (view.draft
      ? " · Draft"
      : !app.trial.frames?.length
        ? " · Force profile only"
        : row.profile_edited
          ? " · Preview outdated"
          : " · Force PID")
  $("editForces").disabled = false
  $("startRig").disabled = !view.session || !$("forcePanel").hidden || trackingPending()
  $("startRig").textContent = "Start plan " + (index + 1)
  status(
    "rigStatus",
    view.draft || (scene.moved ? "Cylinder moved since planning. Check the selected forces." : ""),
  )
}
function deploySelected(retune = false) {
  if (!pidReady()) return
  if (app.previewSession.data.trials[app.previewSession.index].path_kgf) {
    return task("", async () => {
      resetRig()
      await loadPath(app.previewSession.time)
    })
  }
  return task("Reading the arm and loading the force profile…", async () => {
    const { data, index, scene } = app.previewSession
    const speed = +$("pointSpeed").value
    if (retune && data.trials[index].verified) {
      resetRig()
      status("waiting", "Rechecking the selected plan at the new speed…")
      await refineRow(data, index, scene.revision, speed)
      app.previewSession.speed = String(speed)
    }
    let view
    try {
      await readLive(true)
      view = await withProgress("deploy", {
        plan_id: data.plan_id,
        index,
        preview_revision: scene.revision,
        direct: !data.trials[index].verified,
        verified: data.trials[index].verified,
        speed,
      })
      app.previewSession.speed = String(speed)
    } catch (err) {
      delete data.trials[index].verified
      throw err
    }
    showTrial(view)
    app.trial.terminal_mm = data.trials[index].terminal_mm
    if (scene.moved) status("rigStatus", "Cylinder moved since planning. Check the selected forces.")
    targetPosture(app.trial.terminal_mm)
    seek(retune ? +$("time").value : app.previewSession.time)
    $("selectedPlan").hidden = false
    $("name").textContent =
      "Plan " + (index + 1) + (app.trial.frames?.length ? " · Force PID" : " · Force profile only")
    $("editForces").disabled = $("startRig").disabled = false
    $("startRig").textContent = "Start plan " + (index + 1)
  })
}
$("pointSpeed").onchange = () => {
  if (app.result?.session && app.previewSession?.data) deploySelected(true)
}
const profileEditor = consoleMode.profiles || params.has("profile") ? createProfileEditor : null
const forces = profileEditor?.(orbit, {
  pause,
  seek,
  simulated: () => {
    const plan = app.result?.pathway ? app.previewSession?.data : app.result
    const poses = plan?.waypoints ?? app.trial?.planning?.search?.waypoints
    return poses?.find((pose) => pose.final)?.motor
  },
  apply: (values, simulate, gains, timing) =>
    task(simulate ? "Simulating applied forces…" : "Applying forces…", async () => {
      const appliedMessage = simulate ? "Preview updated" : "Applied · Preview outdated"
      pause()
      const time = +$("time").value
      if (editingPlan) {
        const index = app.result.trials.indexOf(app.trial)
        const revised = await api("edit-path", { plan_id: app.result.plan_id, index, values, simulate, timing })
        showPlans(revised, index)
        forces.open(app.trial.profile)
        seek(time)
        $("forceStatus").textContent = appliedMessage
        return
      }
      if (app.result.pathway) {
        await loadPath(time, { values, simulate, timing })
        forces.open(app.result.profile)
        $("forceStatus").textContent = app.result.draft || appliedMessage
        return
      }
      const view = await api(params.has("profile") ? "edit-demo" : "edit-profile", {
        values,
        simulate,
        gains,
        timing,
      })
      if (!timing) view.profile.measured = app.result.profile.measured
      view.trials[0].terminal_mm = app.trial?.terminal_mm
      showTrial(view)
      if (!params.has("profile")) $("mode").textContent = profileMode()
      targetPosture(app.trial.terminal_mm)
      forces.open(view.profile)
      seek(time)
      $("forceStatus").textContent = app.trial.frames?.length
        ? appliedMessage
        : "Applied · Force profile only"
    }),
})
timeline.sync = forces?.sync
let editingPlan = false,
  previousMode = ""
function profileMode() {
  return app.trial.trajectory_session
    ? "Earlier trajectory"
    : app.trial.frames?.length
      ? "Twin preview"
      : "Force profile only"
}
export function openForces(planned = false) {
  const profile = planned ? app.trial?.profile : app.result?.profile
  if (!forces || !profile) {
    status("error", "Restart the planner to enable profile editing.")
    return
  }
  pause()
  editingPlan = planned
  previousMode = $("mode").textContent
  $("confirmRig").hidden = true
  $("startRig").disabled = true
  document.body.classList.add("profiling")
  $("mode").textContent = params.has("profile") ? "Simulation only" : profileMode()
  $("closeForces").hidden = params.has("profile")
  forces.open(profile)
  resize()
}
$("adjustPlan").onclick = () => openForces(true)
$("editForces").onclick = () => openForces()
$("closeForces").onclick = () => {
  pause()
  document.body.classList.remove("profiling")
  $("mode").textContent = previousMode
  $("forcePanel").hidden = true
  if (!editingPlan) $("startRig").disabled = !app.result?.session || trackingPending()
  editingPlan = false
  status("error", "")
  resize()
}
