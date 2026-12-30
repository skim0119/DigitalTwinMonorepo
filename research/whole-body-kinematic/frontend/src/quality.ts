type Gap = { label: "fixable" | "uncertain" | "lost", first: number, last: number,
  start_s: number, last_s: number }
type Body = { missing: number, percent: number | null, intervals: Gap[] }
type Stream = { frames: number, bodies: Record<string, Body> }
export type PoseQuality = { aligned: Stream, mocap: Stream }

function percentage(body: Body, total: number) {
  const value = document.createElement("span")
  const pct = body.percent
  value.textContent = pct === null ? "—" : pct > 0 && pct < .1 ? "<0.1%" :
    pct < 100 && pct > 99.9 ? ">99.9%" : pct.toFixed(1) + "%"
  value.title = total ? body.missing + " of " + total + " missing" : "No frames received"
  return value
}

function intervals(stream: Stream, name: string, source: string) {
  const group = document.createElement("div")
  const body = stream.bodies[name]
  const heading = document.createElement("strong")
  heading.textContent = source + " · " + body.missing + " of " + stream.frames + " missing"
  group.append(heading)
  for (const gap of body.intervals) {
    const row = document.createElement("div")
    const badge = document.createElement("b")
    badge.className = gap.label
    badge.textContent = gap.label
    const count = gap.last - gap.first + 1
    const range = gap.start_s.toFixed(3) + (count === 1 ? "" : "–" + gap.last_s.toFixed(3))
    row.append(badge, range + " s · " + count + (count === 1 ? " frame" : " frames"))
    group.append(row)
  }
  return group
}

export function qualityPanel({ aligned, mocap }: PoseQuality) {
  const panel = document.createElement("section")
  panel.className = "quality"
  if (!aligned.frames) {
    panel.textContent = "No profile commands recorded."
    return panel
  }
  const header = document.createElement("div")
  header.className = "qualityRow"
  for (const text of ["Missing poses", "Aligned", "Motive"]) {
    const title = document.createElement("strong")
    title.textContent = text
    header.append(title)
  }
  panel.append(header)
  for (const [name, body] of Object.entries(aligned.bodies)) {
    const raw = mocap.bodies[name]
    const hasGaps = body.missing || raw.missing
    const line = document.createElement(hasGaps ? "summary" : "div")
    line.className = "qualityRow"
    const label = document.createElement("span")
    label.textContent = name
    line.append(label, percentage(body, aligned.frames), percentage(raw, mocap.frames))
    if (!hasGaps) {
      panel.append(line)
      continue
    }
    const details = document.createElement("details")
    details.append(line)
    details.ontoggle = () => {
      if (!details.open || details.childElementCount > 1) return
      if (body.missing) details.append(intervals(aligned, name, "Aligned"))
      if (raw.missing) details.append(intervals(mocap, name, "Motive"))
    }
    panel.append(details)
  }
  const note = document.createElement("p")
  note.textContent = aligned.frames + " command times · " + mocap.frames + " received Motive frames"
  panel.append(note)
  return panel
}
