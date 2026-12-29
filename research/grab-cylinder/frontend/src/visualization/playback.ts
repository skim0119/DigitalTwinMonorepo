import { $ } from "../dom"
import { app } from "../session"
import { buttons } from "../ui"
import { setPose } from "./viewer"

let playing = false
export const timeline = {
  restart: false,
  replay: "nominal",
  sync: null as ((time: number) => void) | null,
}
function holdStart() {
  const profile = app.trial.profile ?? app.result?.profile
  return profile ? profile.ticks[profile.release - 1] : app.trial.hold
}
export function setPhases() {
  $("outdated").hidden = true
  const prep = app.trial.prepare_ticks || 0
  const bounds = [app.trial.start, holdStart(), app.trial.release, app.trial.stop]
  const labels = ["Approach", "Hold", "Release"]
  if (prep) {
    bounds.splice(1, 0, app.trial.start + prep)
    labels.unshift("Prepare")
  }
  $("segments").replaceChildren(
    ...labels.map((_, j) => {
      const segment = document.createElement("span")
      segment.style.flex = String(bounds[j + 1] - bounds[j])
      return segment
    }),
  )
  $("phases").replaceChildren(
    ...labels.map((label, j) => {
      const b = document.createElement("button")
      b.textContent = label
      b.title = label + " · " + ((bounds[j] - app.trial.start) / 60).toFixed(2) + " s"
      b.onclick = () => {
        pause()
        seek((bounds[j] - app.trial.start) / 60)
      }
      return b
    }),
  )
}
export function seek(t: number) {
  timeline.restart = false
  if (!app.trial) return
  const length = (app.trial.stop - app.trial.start) / 60
  t = Math.min(t, length)
  $("time").value = String(t)
  $("clock").textContent = t.toFixed(1) + " / " + length.toFixed(1) + " s"
  const active =
    t < (holdStart() - app.trial.start) / 60
      ? 0
      : t < (app.trial.release - app.trial.start) / 60
        ? 1
        : 2
  const phase = app.trial.prepare_ticks && t >= app.trial.prepare_ticks / 60 ? active + 1 : active
  buttons("phases").forEach((b, i) => {
    b.classList.toggle("current", i === phase)
    b.setAttribute("aria-current", i === phase ? "step" : "false")
    $("segments").children[i].classList.toggle("current", i === phase)
  })
  const frames =
    app.trial.trackingFrames || comparisonRun(timeline.replay)?.frames || app.trial.frames || []
  const i = Math.max(
    0,
    Math.min((frames.length || app.trial.measured?.length || 1) - 1, Math.floor(t * 20)),
  )
  app.trial.showTip?.(i)
  timeline.sync?.(t)
  setPose(frames[i])
}
export function pause() {
  playing = false
  $("glyph").setAttribute("d", "M6 4v16l13-8Z")
  $("play").ariaLabel = "Play motion"
}
$("play").onclick = () => {
  if (playing) return pause()
  playing = true
  $("glyph").setAttribute("d", "M6 4h4v16H6zM14 4h4v16h-4z")
  $("play").ariaLabel = "Pause motion"
  const end = app.trial.playUntil ?? +$("time").max
  const start =
    performance.now() - 1000 * (timeline.restart || +$("time").value >= end ? 0 : +$("time").value)
  function tick(now: number) {
    if (!playing) return
    const t = (now - start) / 1000
    seek(Math.min(t, end))
    if (t >= end) pause()
    else requestAnimationFrame(tick)
  }
  requestAnimationFrame(tick)
}
$("time").oninput = () => {
  pause()
  seek(+$("time").value)
}

function comparisonRun(name: string) {
  if (name === "fixed" || name === "mpc") return app.trial?.comparison?.[name]
}

export function showReplay(run: string) {
  const c = app.trial?.comparison
  if (!c?.fixed || !c?.mpc) {
    timeline.replay = "nominal"
    $("tracking").hidden = true
    return
  }
  timeline.replay = run
  $("tracking").hidden = false
  const { fixed, mpc } = c
  const labels: Record<string, string> = { nominal: "Planned", fixed: "Fixed targets", mpc: "MPC" }
  const tested = comparisonRun(run)
  buttons("replays").forEach((button) => {
    const key = button.dataset.run
    const p = (comparisonRun(key) || app.trial).prediction
    const status =
      comparisonRun(key)?.feasible === false ? " · Failed" : p.wrapped ? " · Wrap" : " · Partial"
    button.textContent = labels[key] + " · " + Math.round(p.turn) + "°" + status
    button.setAttribute("aria-pressed", String(key === run))
  })
  $("metrics").textContent =
    "Tracking error · Fixed " +
    fixed.rms_mm.toFixed(2) +
    " mm → MPC " +
    mpc.rms_mm.toFixed(2) +
    " mm RMS"
  const failed = mpc.decisions.filter((d) => d.no_feasible_forecast).length
  const late = mpc.decisions.filter((d) => d.solve_ms > (1000 * c.interval_ticks) / 60).length
  const notes = []
  if (failed)
    notes.push(
      failed + (failed === 1 ? " forecast failed" : " forecasts failed") + ", prior targets retained",
    )
  if (late)
    notes.push(
      late +
        (late === 1 ? " solve exceeded " : " solves exceeded ") +
        Math.round((1000 * c.interval_ticks) / 60) +
        " ms",
    )
  if (tested) {
    const p = tested.prediction
    if (p.clearance_error) notes.push(p.clearance_error)
    if (!p.admissible) notes.push("Overlap limit exceeded")
    if (!p.rest.ready) notes.push("Release or settling failed")
    if (app.trial.goal && !p.success) notes.push("Goal missed")
  }
  $("trackingNote").textContent = notes.join(" · ")
  $("trackingNote").classList.toggle("miss", !!failed || tested?.feasible === false)
}
buttons("replays").forEach(
  (b) =>
    (b.onclick = () => {
      pause()
      showReplay(b.dataset.run)
      seek(+$("time").value)
    }),
)
