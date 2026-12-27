import { createRoot } from "react-dom/client"
import { flushSync } from "react-dom"
import { create } from "zustand"
import { $ } from "./dom"

interface Trial {
  path_note?: string
  path_ok?: boolean
  goal: number[]
  verified?: boolean
  targets_changed?: boolean
  prediction: {
    turn?: number
    min_turn_deg: number
    winding?: number
    angle_deg?: number
    axial_mm?: number
    side?: string
    min_links: number
    success?: boolean
    wrapped?: boolean
    via_tip?: boolean
    friction_check?: Record<string,string[]>
  }
}

interface Comparison {
  trials: Trial[]
  session: boolean
  selected: number
  select: (index: number) => void
}

export const usePlans = create<Comparison>(() => ({
  trials: [], session: false, selected: -1, select: () => {}
}))

function Plans() {
  const { trials, session, selected, select } = usePlans()
  if (!trials.length) return null
  return <>
    <div className="line head">
      <span>Plan</span>{!session && <span>Side</span>}
      <span>Position</span><span>Angle</span><span>Wrap</span><span>Result</span>
    </div>
    {trials.map(({ prediction: p, goal, verified, targets_changed, path_ok }, i) => {
      const turn = p.turn ?? p.min_turn_deg * goal[0]
      const side = p.angle_deg == null ? 0 : p.winding ?? Math.sign(turn)
      const label = path_ok === false ? "Attempt" : p.angle_deg == null ? (p.min_links === 1 ? "1 link" : "No span")
        : p.success ? "Matched" : p.wrapped ? "Wrap" : "Partial"
      const warning = Object.entries(p.friction_check ?? {})
        .filter(([, issues]) => issues.length)
        .map(([delta, issues]) => "Friction " + delta + " · " + issues.join(", ") + ".").join(" ")
      const tuning = targets_changed == null ? "" : targets_changed ? "Tuned" : "Kept targets"
      const route = [p.via_tip && "Via tip", verified ? "Verified" : tuning].filter(Boolean).join(" · ")
      return <button key={i} className="line" aria-pressed={selected === i} title={warning}
        onClick={() => select(i)}>
        <span><span className="check" aria-hidden="true">{selected === i ? "✓" : ""}</span>{i + 1} · {side < 0 ? "CW" : side > 0 ? "CCW" : "—"}
          {route && <><br/><small>{route}</small></>}</span>
        {!session && <span>{p.side || "—"}</span>}
        <span>{p.axial_mm == null ? "—" : (p.axial_mm > 0 ? "+" : "") + Math.round(p.axial_mm) + " mm"}</span>
        <span>{p.angle_deg == null ? "—" : Math.round(p.angle_deg) + "°"}</span>
        <span>{Math.round(Math.abs(turn))}°</span>
        <span className={p.wrapped && path_ok !== false ? "" : "miss"}>{label}{warning && " ⚠"}</span>
      </button>
    })}
  </>
}

createRoot($("list")).render(<Plans />)

export function renderPlans(trials: Trial[], session: boolean, selected: number, select: Comparison["select"]) {
  flushSync(() => usePlans.setState({ trials, session, selected, select }))
}
