import type { Scene } from "../types"
import * as T from "three"
import { profileEditor as createProfileEditor } from "../actuation"
import { api, consoleMode } from "../api"
import { $ } from "../dom"
import { withProgress } from "../progress"
import { app, currentGoal, params } from "../session"
import {
  clearPlans,
  describe,
  edit,
  onRestore,
  openSavedRun,
  Panel,
  refineRow,
  select,
  setGoal,
  showPlans,
  tab,
} from "../simulation/planning"
import { refresh } from "../simulation/scene"
import { task } from "../tasks"
import { status } from "../ui"
import { pause, seek, showReplay, timeline } from "../visualization/playback"
import { renderTrial } from "../visualization/trial"
import {
  axis,
  build,
  center,
  draw,
  links,
  mesh,
  model,
  orbit,
  resize,
  setPose,
  V,
} from "../visualization/viewer"
import { bindRunControls } from "./control"
import { formatBytes, recordingList } from "./recordings"

document.body.classList.toggle("lab", app.hasLab)
$("experiment").hidden = !app.hasLab

const listRuns = recordingList(adaptRound)
const { tipSource, showTip, updateVideo } = bindRunControls(liveRefresh, listRuns, openRun)

function restoreWorkspace(panel: Panel, recall?: string) {
  task("Restoring the digital twin…", async () => {
    await api("disarm")
    const prev = app.previewSession
    pointPanel(false)
    resetRig()
    app.scene = prev.scene
    if (app.scene) {
      model.visible = true
      describe(app.scene)
      if (prev.data) {
        showPlans(prev.data)
        if (prev.index > 0) select(prev.index)
        if (prev.replay !== "nominal" && app.trial.comparison) showReplay(prev.replay)
        seek(prev.time)
        timeline.restart = prev.restart
      }
      setGoal(prev.goal)
      $("speed").value = prev.speed
      if (prev.dirty) edit()
      if (prev.scene.moved)
        status(
          "error",
          "Saved simulation · The cylinder moved. Refresh to plan at the measured position.",
        )
    } else {
      model.visible = false
      $("mode").textContent = "Simulation"
      $("name").textContent = "Refresh to read mocap"
      draw()
    }
    tab(panel)
    app.previewSession = null
    if (recall) await openSavedRun(recall)
  })
}
$("experiment").onclick = () => enterExperiment(false)
$("deploy").onclick = () => enterExperiment(true)
function enterExperiment(deploy: boolean) {
  if (app.busy || app.custom || app.experimentOpen || !app.hasLab) return
  if (
    deploy &&
    (!app.trial || app.dirty || app.scene.moved || (app.trial.nominal && !app.trial.verified))
  )
    return
  if (deploy && +$("speed").value < 0.25) {
    status("error", "10% is simulation only. Choose 25% or higher and replan before deploying.")
    return
  }
  app.previewSession = {
    scene: app.scene,
    data: app.result,
    index: app.result?.trials.indexOf(app.trial),
    goal: currentGoal(),
    time: +$("time").value,
    speed: $("speed").value,
    dirty: app.dirty,
    restart: timeline.restart,
    replay: timeline.replay,
  }
  tab("experiment")
  pointPanel(true)
  $("pointSpeed").value = String(Math.max(0.25, +app.previewSession.speed))
  $("pointSpeed").disabled = !!(deploy && app.trial?.path_kgf)
  if (deploy) deploySelected()
  else liveRefresh()
}
export function pointPanel(on: boolean) {
  app.experimentOpen = on
  $("compare").disabled = !on && !app.previewSession?.data
  $("experiment").setAttribute("aria-pressed", String(on))
  document.body.classList.remove("review")
  document.body.classList.toggle("point", on)
  document.body.classList.toggle("live", on)
  $("pointPanel").hidden = !on
  $("tipSetup").hidden = params.has("recording") || params.has("profile")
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
onRestore(restoreWorkspace)
function pidReady() {
  if (consoleMode.point_protocol === "grab-cylinder/point-pid-1") return true
  status("error", "Restart the planner with the force PID update before deploying.")
  return false
}
function adaptRound(parent: string) {
  if (!pidReady()) return
  return task("Reading the current rest for the next round…", async () => {
    await readLive()
    const view = await withProgress("adapt", { parent })
    showTrial(view)
    $("routes").hidden = true
    $("name").textContent = "Round " + app.trial.repetition + " · Force PID"
    $("editForces").disabled = $("startRig").disabled = false
    openForces()
    $("startRig").textContent = "Start round " + app.trial.repetition
  })
}
function resetRig() {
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
  $("diagram").hidden = $("material").hidden = $("fitWarning").hidden = true
  build()
  if (s.rest) setPose(s.rest)
  else links.forEach((link) => (link.visible = false))
  mesh(new T.SphereGeometry(4), 0xba2367, model, true).position.fromArray(s.geom.markers_mm.arm_tip)
  draw()
}
async function readLive() {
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
  const previous = app.previewSession.scene
  if (previous) {
    const old = previous.geom
    previous.moved =
      center.distanceTo(V(...old.center_mm)) > 3 || axis.angleTo(V(...old.axis)) > (3 * Math.PI) / 180
  }
  if (app.scene.fit_error) throw Error(app.scene.fit_error)
  if (previous?.moved) status("routeNote", "Placement changed. Refresh before using a previous plan.")
}
function liveRefresh() {
  return task("Reading base, R20 and tip…", readLive)
}
$("returnLive").onclick = liveRefresh

export const showTrial = renderTrial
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
  $("mode").textContent = "Replay"
  $("pointStats").textContent =
    a.rms_mm == null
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
function deploySelected(retune = false) {
  if (!pidReady()) return
  return task("Reading the arm and checking the selected motion…", async () => {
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
      await readLive()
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
    $("name").textContent = "Plan " + (index + 1) + " · Forward · Force PID"
    $("editForces").disabled = $("startRig").disabled = false
    $("startRig").textContent = "Start plan " + (index + 1)
  })
}
$("pointSpeed").onchange = () => {
  if (app.result?.session) deploySelected(true)
}

const profileEditor = consoleMode.profiles || params.has("profile") ? createProfileEditor : null
const forces = profileEditor?.(orbit, {
  pause,
  seek,
  apply: (values) =>
    task("Checking revised forces in the twin…", async () => {
      pause()
      const time = +$("time").value
      const view = await api(params.has("profile") ? "edit-demo" : "edit-profile", { values })
      view.profile.measured = app.result.profile.measured
      showTrial(view)
      forces.open(view.profile)
      seek(time)
      $("forceStatus").textContent = "Simulation updated · " + view.duration.toFixed(1) + " s"
    }),
})
timeline.sync = forces?.sync
export function openForces() {
  if (!forces || !app.result?.profile) {
    status("error", "Restart the planner to enable profile editing.")
    return
  }
  pause()
  $("confirmRig").hidden = true
  $("startRig").disabled = true
  document.body.classList.add("profiling")
  $("mode").textContent = params.has("profile") ? "Simulation only" : "Twin preview"
  $("closeForces").hidden = params.has("profile")
  forces.open(app.result.profile)
  resize()
}
$("editForces").onclick = openForces
$("closeForces").onclick = () => {
  pause()
  document.body.classList.remove("profiling")
  $("mode").textContent = "Physical rig"
  $("forcePanel").hidden = true
  $("startRig").disabled = false
  status("error", "")
  resize()
}
