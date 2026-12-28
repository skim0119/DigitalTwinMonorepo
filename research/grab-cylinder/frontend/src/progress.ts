import { api } from "./api"
import { $ } from "./dom"

function showStage(message: string) {
  if ($("searchStage").textContent === message) return
  $("searchStage").textContent = message
  const meter = $("searchMeter")
  // Only measured counts in the twin's “N of M” messages fill the bar.
  const counts = message.match(/ · (\d+(?:\.\d+)?) of (\d+(?:\.\d+)?)(?: s)?$/)
  if (counts && +counts[2] > 0) {
    meter.max = +counts[2]
    meter.value = +counts[1]
  } else meter.removeAttribute("value")
}
export async function withProgress(path: string, args: Record<string, unknown>) {
  const started = performance.now()
  const probe = path === "twin"
  const endpoint = path === "simulation/refine" ? "simulation/progress" : "progress"
  let finished = false,
    polling = false
  showStage(
    probe ? "Connecting to " + args.server + "…" : $("waiting").textContent || "Preparing simulation…",
  )
  $("waiting").hidden = true
  $("elapsed").textContent = "0 s"
  $("searchProgress").hidden = false
  const timer = setInterval(async () => {
    $("elapsed").textContent = Math.floor((performance.now() - started) / 1000) + " s"
    if (probe || polling) return
    polling = true
    try {
      const { message } = await api(endpoint)
      if (message && !finished) showStage(message)
    } catch {
    } finally {
      // The main request reports errors.
      polling = false
    }
  }, 500)
  try {
    return await api(path, args)
  } finally {
    finished = true
    clearInterval(timer)
    $("searchProgress").hidden = true
  }
}
