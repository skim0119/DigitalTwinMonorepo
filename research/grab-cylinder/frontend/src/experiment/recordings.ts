import type { Recording } from "../types"
import { api, consoleMode } from "../api"
import { $ } from "../dom"
import { params } from "../session"
import { task } from "../tasks"
import { sideName, status } from "../ui"

export function formatBytes(bytes: number) {
  const units = ["B", "kB", "MB", "GB", "TB"]
  let unit = 0
  while (bytes >= 1000 && unit < units.length - 1) {
    bytes /= 1000
    unit++
  }
  return bytes.toLocaleString(undefined, { maximumFractionDigits: 2 }) + " " + units[unit]
}

export function recordingList(openProfile: (action: "reuse" | "manual", parent?: string) => void) {
  let showingTrash = false
  function changeWorkspace(reset: boolean) {
    return task("Selecting recording workspace…", async () => {
      const response = await api("workspace", { reset })
      Object.assign(consoleMode, response)
      showingTrash = false
      listRuns(response.recordings)
      status("historyStatus", response.recordings.length ? "" : "No recordings in this folder.")
    })
  }
  $("chooseWorkspace").onclick = () => changeWorkspace(false)
  $("resetWorkspace").onclick = () => changeWorkspace(true)
  $("trashView").onclick = () => {
    showingTrash = !showingTrash
    listRuns(consoleMode.recordings)
  }
  async function moveRun(row: Recording, label: string, restore: boolean) {
    if (
      !restore &&
      !confirm(
        "Move " + label + " to Trash?\n\nYou can restore it later. The original archive stays intact.",
      )
    )
      return
    await task(restore ? "Restoring recording…" : "Moving recording to Trash…", async () => {
      const response = await api(restore ? "restore-recording" : "delete-recording", { id: row.id })
      consoleMode.trash = response.trash
      listRuns(response.recordings)
      status("historyStatus", restore ? "Restored " + label : "Moved " + label + " to Trash")
    })
    if (!$("trashView").hidden) $("trashView").focus()
    else $("history").querySelector("a")?.focus()
  }
  function listRuns(entries: Recording[], current = "") {
    consoleMode.recordings = entries
    const replay = params.has("recording")
    const deleted = consoleMode.trash || []
    if (current || !deleted.length) showingTrash = false
    const rows = showingTrash ? deleted : entries
    const picker = !!consoleMode.workspace && !replay && !current
    $("past").hidden = !picker && !entries.length && !deleted.length
    $("chooseWorkspace").hidden = $("workspacePath").hidden = !picker
    $("resetWorkspace").hidden = !picker || consoleMode.workspace === consoleMode.defaultWorkspace
    $("workspacePath").textContent = consoleMode.workspace || ""
    $("returnLive").hidden = !current
    $("trashView").hidden = replay || !deleted.length || !!current
    $("trashView").textContent = showingTrash ? "Back to recordings" : "Trash (" + deleted.length + ")"
    if (!replay) $("past").querySelector("h2").textContent = showingTrash ? "Trash" : "Recordings"
    status("historyStatus", rows.length ? "" : "No recordings")
    $("history").setAttribute("aria-label", showingTrash ? "Trash" : "Recordings")
    $("history").replaceChildren(
      ...rows.map((row) => {
        const li = document.createElement("li"),
          time = document.createElement("time")
        const b = showingTrash ? document.createElement("div") : document.createElement("a")
        b.className = "runInfo"
        const date = new Date(row.wall_ms)
        time.dateTime = date.toISOString()
        time.textContent = date.toLocaleString([], {
          month: "short",
          day: "numeric",
          hour: "2-digit",
          minute: "2-digit",
          second: "2-digit",
          hourCycle: "h23",
        })
        const label = sideName(row.side) + " · " + time.textContent
        const outcome = document.createElement("span")
        outcome.textContent = row.status
        outcome.className = row.status === "complete" ? "complete" : "stopped"
        b.append(time, outcome)
        if (b instanceof HTMLAnchorElement) {
          b.href = "/?recording=" + encodeURIComponent(row.id)
          b.target = "_blank"
          b.rel = "noopener"
          b.title = "Open recording in a new tab · " + row.id
        }
        const side = document.createElement("span")
        side.textContent = sideName(row.side) + (row.tracking ? " · Tip tracking" : "")
        if (row.bytes) side.textContent += " · " + formatBytes(row.bytes.total)
        b.append(side)
        if (row.id === current) b.setAttribute("aria-current", "true")
        li.append(b)
        if (replay) return li
        const toggle = document.createElement("button")
        li.append(toggle)
        if (showingTrash) {
          toggle.textContent = "Restore"
          toggle.setAttribute("aria-label", "Restore " + label)
          toggle.onclick = () => moveRun(row, label, true)
          return li
        }
        const actions = document.createElement("div")
        actions.className = "runActions"
        actions.hidden = true
        toggle.textContent = "•••"
        toggle.className = "more"
        toggle.title = "Recording actions"
        toggle.setAttribute("aria-label", "Actions for " + label)
        toggle.setAttribute("aria-expanded", "false")
        toggle.onclick = () => {
          actions.hidden = !actions.hidden
          toggle.setAttribute("aria-expanded", String(!actions.hidden))
          if (!actions.hidden) actions.scrollIntoView({ block: "nearest" })
        }
        function action(text: string, fn: () => unknown) {
          const btn = document.createElement("button")
          btn.textContent = text
          btn.onclick = fn
          actions.append(btn)
          return btn
        }
        action("Use profile", () => openProfile("reuse", row.id))
        if (row.managed) action("Delete", () => moveRun(row, label, false)).className = "deleteRun"
        li.append(actions)
        return li
      }),
    )
  }

  return listRuns
}
