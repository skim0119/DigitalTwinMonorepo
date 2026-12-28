import { api, pool } from "./api"
import { $ } from "./dom"
import { app } from "./session"
import { stopReplay, showPreview } from "./visualization/search"

function showStage(message: string) {
  if ($("searchStage").textContent === message) return
  $("searchStage").textContent = message
  const meter = $("searchMeter")
  // Only measured counts in the twin's “N of M” messages fill the bar.
  const counts = message.match(/ · (\d+(?:\.\d+)?) of (\d+(?:\.\d+)?)(?: s| · \d+ simulations)?$/)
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
  stopReplay()
  const started = performance.now()
  const probe = path === "twin"
  const endpoint = path === "simulation/refine" ? "simulation/progress" : "progress"
  const searchable = ["plan", "refine", "simulation/refine", "mpc"].includes(path)
  const searchId = searchable && !app.scene?.live ? crypto.randomUUID() : null
  const cancel = $("cancelSearch") as HTMLButtonElement
  cancel.hidden = !searchId
  cancel.disabled = false
  let cancelling = false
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
      const { message, gpus, preview } = await api(endpoint)
      if (!finished && path === "plan") {
        if (args.algorithm === "guided_cem") showPreview(preview)
        else showGPUs(gpus)
      }
      if (message && !finished && !cancelling) showStage(message)
    } catch {
    } finally {
      // The main request reports errors.
      polling = false
    }
  }, 500)
  try {
    if (searchId && pool.discovery) {
      showStage("Checking machines…")
      const stop = new Promise<void>((resolve) => {
        cancel.onclick = () => {
          cancelling = true
          resolve()
        }
      })
      await Promise.race([pool.discovery, stop])
      if (cancelling) throw Error("Search cancelled.")
      showStage("Preparing simulation…")
    }
    cancel.onclick = async () => {
      cancelling = cancel.disabled = true
      showStage("Cancelling after the current batch…")
      try {
        await api(path === "simulation/refine" ? "simulation/plan" : "plan", { cancel_search: searchId })
      } catch {
        if (finished) return
        cancelling = cancel.disabled = false
        showStage("Cancellation failed. Try again.")
      }
    }
    const result = await api(path, searchId ? { ...args, search_id: searchId } : args)
    if (result.cancelled) throw Error("Search cancelled.")
    return result
  } finally {
    finished = true
    cancel.onclick = null
    cancel.hidden = true
    clearInterval(timer)
    $("searchPca").hidden = true
    $("searchProgress").hidden = true
  }
}
