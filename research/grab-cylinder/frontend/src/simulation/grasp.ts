import { $ } from "../dom"
import { pool } from "../api"
import type { Geometry, Pose } from "../types"

type GraspRequests = {
  geometry: () => Promise<Geometry>
  ready: () => boolean
  endpoints: (id: string) => Promise<{ start: number[][]; goal: Pose; cancelled?: boolean }>
  cancelGrasp: (id: string) => Promise<unknown>
}

// Only the latest geometry may publish a result. A running solve releases
// its worker at the next batch boundary before the queued solve starts.
export function backgroundGrasp(
  panel: HTMLElement,
  callbacks: GraspRequests,
  onGeometry: (points: number[][]) => void,
  onGoal: (rest: number[][], goal: Pose) => void,
) {
  let generation = 0,
    pending = false,
    fetching = false
  const computeButton = $("wpRetry") as HTMLButtonElement
  const cancelButton = $("wpCancel")
  cancelButton.onclick = () => {
    invalidate()
    $("wpQuality").textContent = "Grasp cancelled."
    computeButton.hidden = false
  }
  async function refreshGeometry() {
    pending = true
    if (fetching) return
    fetching = true
    try {
      while (pending && !panel.hidden) {
        pending = false
        const token = generation
        try {
          const g = await callbacks.geometry()
          if (token !== generation) continue
          onGeometry(g.xyz)
          const warning =
            g.overlap > 0.6
              ? " · Possible overlap"
              : g.outside > 0
                ? " · Beyond cylinder end"
                : g.turn <= 180
                  ? " · Short of 180° wrap"
                  : ""
          $("wpFit").textContent =
            "Geometry · " +
            Math.round(g.turn) +
            "° arc · " +
            g.fit.toFixed(1) +
            " mm fit error" +
            warning

          scheduleGrasp(token)
        } catch (e) {
          if (token === generation)
            $("wpFit").textContent = e instanceof Error ? e.message : "Geometry unavailable."
        }
      }
    } finally {
      fetching = false
    }
  }
  let timer: number,
    active: string | null = null,
    queued: number | null = null
  let cancelling = false
  function invalidate() {
    cancelButton.hidden = true
    generation++
    window.clearTimeout(timer)
    queued = null
    if (active && !cancelling) {
      cancelling = true
      void callbacks.cancelGrasp(active).catch((e) => console.warn("Grasp cancellation failed", e))
    }
  }
  function scheduleGrasp(token: number) {
    cancelButton.hidden = false
    window.clearTimeout(timer)
    if (active) {
      queued = token
      $("wpQuality").textContent = "Updating grasp…"
    } else {
      $("wpQuality").textContent = "Computing grasp…"
      timer = window.setTimeout(() => compute(token), 300)
    }
  }
  async function compute(token: number) {
    if (token !== generation) return
    cancelButton.hidden = false
    computeButton.hidden = true
    if (panel.hidden) {
      onGeometry(null)
      return
    }
    if (active) {
      queued = token
      return
    }
    if (pool.discovery || !callbacks.ready()) {
      if (pool.discovery) $("wpQuality").textContent = "Checking machines…"
      timer = window.setTimeout(() => compute(token), 100)
      return
    }
    active = crypto.randomUUID()
    $("wpQuality").textContent = "Optimizing grasp…"
    try {
      const result = await callbacks.endpoints(active)
      if (token !== generation || result.cancelled) return
      onGoal(result.start, result.goal)
    } catch (e) {
      if (token !== generation) return
      $("wpQuality").textContent = e instanceof Error ? e.message : "No grasp found."
      computeButton.hidden = false
    } finally {
      if (token === generation) cancelButton.hidden = true
      active = null
      cancelling = false
      const next = queued
      queued = null
      if (next !== null) void compute(next)
    }
  }
  $("wpRetry").onclick = () => compute(++generation)
  return { invalidate, refreshGeometry }
}
