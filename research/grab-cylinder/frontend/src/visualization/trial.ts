import type { PlanResult } from "../types"
import * as T from "three"
import { consoleMode } from "../api"
import { $ } from "../dom"
import { app, params } from "../session"
import { sideName, signed, status } from "../ui"
import { seek, setPhases, timeline } from "./playback"
import { V, build, links, mesh, model } from "./viewer"

export function addTrack(path: number[][], color: number) {
  const vertices = []
  for (let i = 1; i < path.length; i++)
    if (path[i] && path[i - 1]) vertices.push(V(...path[i - 1]), V(...path[i]))
  const line = new T.LineSegments(
    new T.BufferGeometry().setFromPoints(vertices),
    new T.LineBasicMaterial({ color, transparent: true, opacity: 0.78 }),
  )
  model.add(line)
  const dot = mesh(new T.SphereGeometry(4.4), color, model, true)
  return (i: number) => {
    dot.visible = !!path[i]
    if (path[i]) dot.position.fromArray(path[i])
  }
}
export function renderTrial(data: PlanResult) {
  app.result = data
  app.trial = app.result.trials[0]
  $("controlMode").hidden =
    !consoleMode.tip_tracking || !data.session || !!data.recording || params.has("profile")
  build(!!links)
  $("dimensions").textContent =
    "Ø" +
    app.scene.radius * 2 +
    " × " +
    app.scene.length +
    " mm" +
    (app.trial.frames?.length ? "" : app.scene.rest ? " · Static rest pose" : " · Static nominal arm")
  const planTip = app.trial.planned ? addTrack(app.trial.planned, 0x214c83) : () => {}
  const actual = app.trial.measured && addTrack(app.trial.measured, 0xba2367)
  const stopped = data.recording && data.recording.status !== "complete"
  let last = (app.trial.measured?.length ?? 0) - 1
  while (last >= 0 && !app.trial.measured[last]) last--
  // Keep the whole prediction scrubbable, but stop playback at the last paired frame.
  if (stopped && last >= 0) app.trial.playUntil = last / 20
  $("ringKey").hidden = !actual
  app.trial.showTip = (i) => {
    planTip(i)
    actual?.(i)
    if (actual)
      $("tipDelta").textContent = !app.trial.measured[i]
        ? "Tracking gap"
        : !app.trial.planned?.[i]
          ? "Measured tip"
          : "Tip error " +
            V(...app.trial.measured[i])
              .distanceTo(V(...app.trial.planned[i]))
              .toFixed(1) +
            " mm"
  }
  const p = app.trial.prediction,
    side = sideName(app.trial.approach)
  $("name").textContent =
    side +
    (stopped
      ? " · Interrupted"
      : data.recording
        ? " · Recorded"
        : !app.trial.frames?.length
          ? " · Force profile only"
          : app.trial.trajectory_session
            ? " · Earlier trajectory"
            : app.trial.profile_edited
              ? " · Preview outdated"
              : " · Prediction")
  $("timeline").hidden = false
  $("time").max = String((app.trial.stop - app.trial.start) / 60)
  setPhases()
  // Raw mocap can end between display frames. Open on a paired tip, never in the gap.
  let frame = Math.max(0, last)
  if (stopped && last >= 0 && data.recording.closest_sample != null) {
    const sample = data.recording.closest_sample
    app.trial.measured.forEach((point, i) => {
      if (point && Math.abs(i * 3 + 0.75 - sample) < Math.abs(frame * 3 + 0.75 - sample)) frame = i
    })
  }
  seek(stopped ? frame / 20 : (app.trial.hold - app.trial.start) / 60 + 0.5)
  timeline.restart = true
  if (!data.recording || !app.trial.planned || !p || !Object.keys(p).length) {
    status("routeNote", "")
    return
  }
  const height = p.first_contact_height_mm
  const fit =
    p.contact_station_mm == null
      ? ""
      : " · Position " +
        signed(p.contact_station_mm) +
        " mm · Entry " +
        Math.round(p.first_tangent_deg) +
        "°"
  const gap =
    p.marker_spacing_mm == null ? "" : " · Closest markers " + p.marker_spacing_mm.toFixed(1) + " mm"
  const outcome = p.wrapped ? "Wrap" : p.min_links === 0 ? "No sustained hold" : "Partial attempt"
  const entry =
    p.first_contact_lateral_mm != null
      ? "First contact from " + app.trial.approach
      : height == null
        ? "No loaded contact"
        : "First contact " +
          Math.abs(height).toFixed(1) +
          " mm " +
          (height > 0 ? "above" : "below") +
          " axis"
  status(
    "routeNote",
    "VFP prediction · " +
      entry +
      fit +
      " · " +
      outcome +
      " · " +
      data.peak.toFixed(2) +
      " kgf target" +
      gap,
  )
  if (p.guard_mm?.["tip band"] <= 0) {
    $("routeNote").textContent +=
      " · Near free end · " +
      p.guard_mm["tip marker"].toFixed(1) +
      " mm predicted clearance to padded marker mount"
  }
}
