import { consoleMode } from "./api"
import { $ } from "./dom"
import { app } from "./session"
import { errorMessage, status } from "./ui"

export const recentRun = $("recentRun") as HTMLSelectElement
export function lock(on: boolean) {
  app.busy = on
  recentRun.disabled =
    on ||
    app.updating ||
    recentRun.options.length < 2 ||
    !(app.experimentOpen ? app.previewSession?.scene : app.scene)
  $("deploy").disabled =
    on ||
    app.dirty ||
    !app.result?.plan_id ||
    !app.trial ||
    (!!app.trial.nominal && !app.trial.verified) ||
    !!app.scene?.moved ||
    app.experimentOpen
  $("pointPanel").inert = $("forcePanel").inert = on
  $("twin").disabled = (on && !app.probing) || app.updating
  if (on && !app.probing) $("twinPanel").hidePopover()
  $("refresh").disabled = on || app.updating
  $("custom").disabled = on || app.updating || app.experimentOpen
  $("tabs").inert = on || app.updating
  $("material").disabled = on || app.updating || !app.scene
  $("cylinderPanel").inert = on
  $("feedback").inert = on
  $("editor").inert = $("list").inert = $("hardware").inert = on || !app.scene
  $("auto").disabled = $("plan").disabled = $("customSearch").disabled = on || !app.scene || app.updating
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
