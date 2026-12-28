import { $ } from "./dom"
import type { Goal, Scene, Trial, PlanResult, Selection } from "./types"

// Shared selection for the current window. The server owns deployment and readiness.
export const app = {
  scene: null as Scene | null,
  result: null as PlanResult | null,
  trial: null as Trial | null,
  previewSession: null as Selection | null,
  sign: 1,
  dirty: false,
  busy: false,
  hasLab: false,
  experimentOpen: false,
  custom: false,
  updating: false,
  probing: false,
  stopPending: false,
  fallbackReason: "",
}
export const params = new URLSearchParams(location.search)
export function currentGoal(): Goal {
  return [app.sign, +$("position").value, +$("angle").value]
}
