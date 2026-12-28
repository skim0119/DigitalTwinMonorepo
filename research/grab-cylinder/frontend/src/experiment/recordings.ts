import type { Recording } from "../types"
import { sideName } from "../ui"
import { consoleMode } from "../api"
import { $ } from "../dom"

export function formatBytes(bytes: number) {
  const units = ["B", "kB", "MB", "GB", "TB"]
  let unit = 0
  while (bytes >= 1000 && unit < units.length - 1) {
    bytes /= 1000
    unit++
  }
  return bytes.toLocaleString(undefined, { maximumFractionDigits: 2 }) + " " + units[unit]
}

export function recordingList(adaptRound: (parent: string) => void) {
  function listRuns(entries: Recording[], current = "") {
    consoleMode.recordings = entries
    $("past").hidden = !entries.length
    $("returnLive").hidden = !current
    $("history").replaceChildren(
      ...entries.map((row) => {
        const li = document.createElement("li"),
          b = document.createElement("a"),
          time = document.createElement("time")
        b.href = "/?recording=" + encodeURIComponent(row.id)
        b.target = "_blank"
        b.rel = "noopener"
        b.textContent = sideName(row.side) + " · " + row.status
        if (row.bytes) b.textContent += " · " + formatBytes(row.bytes.total)
        const date = new Date(row.wall_ms)
        time.dateTime = date.toISOString()
        time.textContent = date.toLocaleString([], {
          month: "short",
          day: "numeric",
          hour: "2-digit",
          minute: "2-digit",
          second: "2-digit",
        })
        b.append(time)
        b.title = "Open recording in a new tab · " + row.id
        if (row.id === current) b.setAttribute("aria-current", "true")
        li.append(b)
        if (row.commands >= 30) {
          const repeat = document.createElement("button")
          repeat.textContent = "Adapt & repeat"
          repeat.onclick = () => adaptRound(row.id)
          li.append(repeat)
        }
        return li
      }),
    )
  }

  return listRuns
}
