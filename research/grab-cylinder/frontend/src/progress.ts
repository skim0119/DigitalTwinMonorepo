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
function showGPUs(readings: Record<string, { gpu: number; total: number; planner?: number }[]>) {
  const box = $("gpuReadings")
  box.replaceChildren()
  box.hidden = !readings || !Object.keys(readings).length
  if (box.hidden) return
  const header = document.createElement("div")
  header.textContent = "GPU utilization · All processes"
  box.append(header)
  for (const host of Object.keys(readings)) {
    const rows = readings[host]
    if (!rows.length) {
      const note = document.createElement("div")
      note.textContent = host + " · Waiting for GPU data"
      box.append(note)
    }
    for (const row of rows) {
      const line = document.createElement("div")
      line.className = "gpuSample"
      const label = document.createElement("span")
      label.textContent = host + " · GPU " + row.gpu
      const bar = document.createElement("meter")
      bar.max = 100
      bar.value = row.total
      bar.setAttribute("aria-label", label.textContent + " utilization")
      const stats = document.createElement("span")
      stats.textContent = row.total + "%"
      line.append(label, bar, stats)
      if (row.planner != null) {
        const detail = document.createElement("small")
        detail.textContent = "Planner SM activity " + row.planner + "%"
        detail.title = "Streaming multiprocessor activity attributed to planner processes"
        line.append(detail)
      }
      box.append(line)
    }
  }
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
  showGPUs(null)
  $("searchProgress").hidden = false
  const timer = setInterval(async () => {
    $("elapsed").textContent = Math.floor((performance.now() - started) / 1000) + " s"
    if (probe || polling) return
    polling = true
    try {
      const { message, gpus } = await api(endpoint)
      if (!finished && path === "plan") showGPUs(gpus)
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
