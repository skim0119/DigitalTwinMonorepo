import { consoleMode } from "./api"
import { $ } from "./dom"
import { app } from "./session"
import { errorMessage, status } from "./ui"

export const recentRun = $("recentRun") as HTMLSelectElement
export function planActions() {
  const reason = !app.hasLab
    ? "Deploy requires the live planner (--live)."
    : app.custom
      ? "Turn off Offline and refresh mocap to deploy."
      : app.dirty
        ? "Goal changed. Plan again."
        : !app.result?.plan_id || !app.trial
          ? "Select a plan to deploy."
          : app.result.speed < 0.25
            ? "Deploy requires at least 25% speed. Plan again."
            : ""
  const notice =
    reason ||
    (app.scene?.moved ? "Cylinder moved since planning. Deploy keeps the selected forces." : "")
  $("deployReason").textContent = notice
  $("deployReason").hidden = !notice
  $("deploy").disabled = app.busy || !!reason || app.experimentOpen
  $("adjustPlan").disabled =
    app.busy || app.dirty || !app.trial?.profile || !app.result?.plan_id || app.experimentOpen
}
export function lock(on: boolean) {
  app.busy = on
  recentRun.disabled =
    on ||
    app.updating ||
    recentRun.options.length < 2 ||
    !(app.experimentOpen ? app.previewSession?.scene : app.scene)
  planActions()
  $("pointPanel").inert = $("forcePanel").inert = on
  $("twin").disabled = (on && !app.probing) || app.updating
  if (on && !app.probing) $("twinPanel").hidePopover()
  $("refresh").disabled = on || app.updating
  $("custom").disabled = on || app.updating || app.experimentOpen
  $("tabs").inert = on || app.updating
  $("cylinderPanel").inert = on
  $("feedback").inert = on
  $("editor").inert = $("list").inert = $("hardware").inert = on || !app.scene
  $("plan").disabled = on || !app.scene || app.updating
  $("optimize").disabled = on || app.dirty || !app.result?.plan_id || app.updating
  $("optimize").hidden =
    !!app.trial?.path_kgf ||
    !!app.scene?.live ||
    (app.hasLab && !app.custom && !consoleMode.physical_optimize)
}
export async function task(message: string, fn: () => unknown) {
  if (app.busy) return
  lock(true)
  status("error", "")
  status("waiting", message)
  try {
    await fn()
  } catch (err) {
    status("error", errorMessage(err))
  } finally {
    lock(false)
    status("waiting", "")
  }
}
