import { api, consoleMode } from "../api"
import { $ } from "../dom"
import { app, params } from "../session"
import { task } from "../tasks"
import { status } from "../ui"
import { pause, seek } from "../visualization/playback"
import type { Recording } from "../types"

const home = $("homePid") as HTMLButtonElement
home.hidden = !(app.hasLab && params.has("rig"))
let homingSession: string | undefined
let probe = 0

async function checkSpirob() {
  const request = ++probe
  if (homingSession) return
  if (document.hidden) {
    home.disabled = true
    return
  }
  const result = await api("spirob-status").catch(() => ({ available: false }))
  if (request !== probe || homingSession) return
  home.disabled = result?.available !== true
  home.title = home.disabled ? "spirob unavailable" : "Home the physical arm"
}

if (!home.hidden) {
  void checkSpirob()
  document.addEventListener("visibilitychange", checkSpirob)
  setInterval(checkSpirob, 10000)
}

async function stopHoming() {
  if (!homingSession) return
  home.textContent = "Stopping PID_multi…"
  home.disabled = true
  try {
    await api("stop", { session: homingSession })
  } catch {
    status("error", "Stop unconfirmed. Use the local stop.")
  }
}

window.addEventListener("pagehide", stopHoming)
home.onclick = async () => {
  if (homingSession) return stopHoming()
  if (app.busy || !confirm("Home the physical arm with PID_multi? Clear the workspace and keep the local stop available.")) return
  await task("", async () => {
    const session = crypto.randomUUID()
    homingSession = session
    $("run").disabled = true
    $("confirmRig").hidden = true
    home.textContent = "Starting PID_multi · Cancel"
    const timer = setInterval(async () => {
      if (home.disabled) return
      try {
        const { phase } = await api("poll", { session })
        if (session === homingSession && !home.disabled && phase === "Homing") {
          home.setAttribute("aria-pressed", "true")
          home.textContent = "Turn off PID_multi"
        }
      } catch {
        if (session === homingSession && home.getAttribute("aria-pressed") === "true" && !home.disabled)
          await stopHoming()
      }
    }, 300)
    try {
      await api("home", { session, confirm: true })
    } finally {
      clearInterval(timer)
      homingSession = undefined
      home.disabled = true
      home.title = "Checking spirob…"
      void checkSpirob()
      home.setAttribute("aria-pressed", "false")
      home.textContent = "Turn on PID_multi"
    }
  })
}

async function control(action: "run" | "clips" | "check") {
  if (app.dirty || !app.result?.session || app.busy) return
  if (
    action === "run" &&
    !confirm("Start physical motion? Confirm the workspace is clear and the local stop is available.")
  )
    return
  await task("Checking rig…", async () => {
    $("run").disabled = true
    $("setup").inert = true
    $("running").hidden = false
    $("phase").textContent = "Connecting"
    const timer = setInterval(async () => {
      try {
        $("phase").textContent = (await api("poll")).phase
      } catch {}
    }, 400)
    try {
      const r = await api(action, { confirm: action === "run" })
      $("report").textContent = [
        r.status,
        r.error,
        r.video,
        r.loads ? "Final kgf " + r.loads.map((v: number[]) => v[0].toFixed(2)).join(", ") : "",
        r.session,
      ]
        .filter(Boolean)
        .join(" · ")
      $("run").disabled = r.status !== "checked"
    } finally {
      clearInterval(timer)
      $("setup").inert = false
      $("running").hidden = true
      if (action === "run") {
        $("hardware").hidden = true
        app.scene = null
        $("report").textContent += " · Check the arm and refresh before planning again."
      }
    }
  })
}
$("align").onclick = () => control("clips")
$("check").onclick = () => control("check")
$("run").onclick = () => control("run")

for (const id of ["stop", "release"])
  $(id).onclick = async () => {
    if (id === "stop") app.stopPending = true
    try {
      await api(id)
      $("phase").textContent = id + " requested"
    } catch {
      status("error", "Request not confirmed. Use the local stop.")
    }
  }

export function bindRunControls(
  liveRefresh: () => unknown,
  listRuns: (rows: Recording[]) => void,
  openRun: (id: string) => Promise<void>,
  trackingSelection: () => string | null | undefined,
) {
  let videoIds = consoleMode.cameras
  const tipSource = $("tipSource") as HTMLSelectElement
  function showTip(snapshot: { tip_source: string; tracked: string[] }) {
    const label = snapshot.tip_source === "rigid" ? "Rigid body · arm_tip" : "Single marker"
    const others = snapshot.tracked.filter((name) => /^arm[-_]/.test(name) && name !== "arm_tip")
    $("tipReading").textContent =
      [label, ...others].join(" · ") +
      (snapshot.tip_source === "rigid" ? " — Align the pivot with the original marker center." : "")
  }
  function detectTip() {
    $("confirmRig").hidden = true
    if (!app.result?.session) return liveRefresh()
    return task("Detecting tip…", async () => {
      $("tipReading").textContent = "Checking…"
      try {
        showTip(await api("tip-source", { tip_source: tipSource.value }))
      } catch (err) {
        $("tipReading").textContent = "Tip unavailable · Check markers and retry"
        throw err
      }
    })
  }
  tipSource.onchange = $("detectTip").onclick = detectTip
  const streamButtons = $("recordOptions").querySelectorAll<HTMLButtonElement>("[data-stream]")
  function recordingOptions() {
    return Object.fromEntries(
      Array.from(streamButtons, (b) => [b.dataset.stream!, b.getAttribute("aria-checked") === "true"]),
    )
  }
  streamButtons.forEach((button) => {
    button.disabled = !consoleMode.recording_options
    button.onclick = () => {
      const on = button.getAttribute("aria-checked") !== "true"
      button.setAttribute("aria-checked", String(on))
      button.querySelector("b")!.textContent = on ? "On" : "Off"
      $("confirmRig").hidden = true
    }
  })
  if (!consoleMode.recording_options) {
    $("recordOptions").querySelector("small")!.textContent =
      "Restart the planner to change sensor recording."
  }
  function updateVideo() {
    $("videoSwitch").setAttribute("aria-checked", String(videoIds.length > 0))
    $("videoState").textContent = videoIds.length ? "On" : "Off"
    $("devices").textContent = videoIds.join(" · ")
  }
  $("videoSwitch").onclick = () =>
    task("Updating video…", async () => {
      $("startRig").disabled = true
      $("confirmRig").hidden = true
      status("rigStatus", "")
      try {
        videoIds = (await api("video", { enabled: !videoIds.length })).cameras
      } catch (err) {
        videoIds = []
        throw err
      } finally {
        updateVideo()
        $("startRig").disabled = !app.result?.session || trackingSelection() === undefined
      }
    })

  async function operate() {
    // A null selection means forward playback. Undefined means tracking is still pending.
    const tracking = trackingSelection()
    if (
      !app.result?.session ||
      app.busy ||
      !$("forcePanel").hidden ||
      params.has("profile") ||
      tracking === undefined
    )
      return

    await task("", async () => {
      pause()
      app.stopPending = false
      $("startRig").disabled = true
      $("confirmRig").hidden = true
      $("running").hidden = false
      $("release").hidden = true
      $("timeline").inert = true
      $("phase").textContent = "Checking equipment"
      let moving = false
      const timer = setInterval(async () => {
        try {
          const progress = await api("poll")
          if ($("running").hidden) return
          $("phase").textContent = progress.phase
          if (moving && progress.elapsed != null) seek(progress.elapsed)
        } catch {} // The main request reports connection errors.
      }, 350)
      let report
      try {
        const options = { cameras: videoIds, tracking, record: recordingOptions() }
        const check = await api("check", { ...options, tip_source: tipSource.value })
        if (app.stopPending || check.status !== "checked") {
          listRuns(check.recordings)
          throw Error(
            app.stopPending ? "Stopped before motion." : check.error || "Equipment check failed.",
          )
        }
        moving = true
        $("release").hidden = false
        $("phase").textContent = "Preflight"
        seek(0)
        $("name").textContent = !app.trial.frames?.length
          ? "Running force profile"
          : app.trial.trajectory_session
            ? "Earlier trajectory"
            : app.trial.profile_edited
              ? "Twin · Preview outdated"
              : "Twin · Predicted motion"
        report = await api("run", { confirm: true, ...options, tip_source: tipSource.value })
      } finally {
        clearInterval(timer)
        $("running").hidden = true
        $("release").hidden = false
        $("timeline").inert = false
        if (moving) {
          $("controlMode").hidden = true
          $("editForces").disabled = true
          app.result = null
        } else $("startRig").disabled = false
      }
      listRuns(report.recordings)
      if (report.recordings.some((r: Recording) => r.id === report.session))
        await openRun(report.session)
      status(
        "rigStatus",
        [
          report.status,
          report.error,
          report.video,
          report.loads ? "kgf " + report.loads.map((row: number[]) => row[0].toFixed(2)).join(", ") : "",
        ]
          .filter(Boolean)
          .join(" · "),
      )
    })
  }
  $("startRig").onclick = () => {
    $("confirmRig").hidden = false
    $("cancelRig").focus()
  }
  $("cancelRig").onclick = () => {
    $("confirmRig").hidden = true
  }
  $("acceptRig").onclick = () => operate()

  return { tipSource, showTip, updateVideo }
}
