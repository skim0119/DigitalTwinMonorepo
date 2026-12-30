import { tendonColors, tendonGuide } from "../../../../experiment/frontend/tendons"

export type Profile = { ticks: number[], values: number[][], preset?: { kind: string, case?: string } }
export type Draft = { profile: Profile, history: Profile[] }
export type Limits = {
  rate: number, pairs: number[][], pairLimit: number, peak: number,
  preload: number, slew: number, seconds: number, knots: number
}
export const el = <T extends HTMLElement = HTMLElement>(id: string) => document.getElementById(id) as T
export const button = (id: string) => el<HTMLButtonElement>(id)
export const input = (id: string) => el<HTMLInputElement>(id)
export const select = (id: string) => el<HTMLSelectElement>(id)
const ns = "http://www.w3.org/2000/svg"
const graph = document.querySelector<SVGSVGElement>("#graph")!

function svg<K extends keyof SVGElementTagNameMap>(
  parent: SVGElement, name: K, attrs: Record<string, number | string>,
) {
  const item = document.createElementNS(ns, name)
  for (const [key, value] of Object.entries(attrs)) item.setAttribute(key, String(value))
  parent.append(item)
  return item
}

export function plot(parent: SVGElement, p: Profile, peak: number, width: number, height: number,
                     active = -1, left = 0, top = 0) {
  const x = (t: number) => left + width * t / p.ticks.at(-1)!
  const y = (v: number) => top + height * (1 - v / peak)
  const order = tendonColors.map((_, i) => i).filter(i => i !== active)
  if (active >= 0) order.push(active)
  for (const i of order) {
    svg(parent, "polyline", {
      points: p.ticks.map((t, k) => x(t) + "," + y(p.values[k][i])).join(" "),
      fill: "none", stroke: tendonColors[i], "stroke-width": i === active ? 2.6 : 1.5,
      opacity: active < 0 || i === active ? 1 : .53, "stroke-linejoin": "round",
    })
  }
  return { x, y }
}

function targets(p: Profile, tick: number) {
  const k = Math.max(1, p.ticks.findIndex(t => t >= tick))
  const w = (tick - p.ticks[k-1]) / (p.ticks[k] - p.ticks[k-1])
  return p.values[k].map((v, i) => (1-w) * p.values[k-1][i] + w * v)
}

export function editor(limits: Limits, seek: (tick: number) => void, changed: () => void) {
  let draft: Draft, k = 1, motor = 0, tick = 0
  let drag: { y: number, value: number, saved: boolean } | undefined
  let cursor: SVGLineElement, width = 1, height = 1
  const left = 34, top = 13
  const rate = limits.rate
  const last = () => draft.profile.ticks.at(-1)!
  const paired = () => limits.pairs.find(pair => pair.includes(motor))!.find(i => i !== motor)!
  const maximum = () => Math.min(limits.peak, limits.pairLimit - draft.profile.values[k][paired()])
  const guides: ReturnType<typeof tendonGuide>[] = []
  const motors = tendonColors.map((color, i) => {
    const b = document.createElement("button")
    b.style.setProperty("--color", color)
    const icon = document.createElementNS(ns, "svg")
    icon.setAttribute("viewBox", "-17 -17 34 34")
    guides.push(tendonGuide(icon, i))
    b.append(icon, "M" + (i + 1), document.createElement("strong"))
    b.onclick = () => { motor = i; draw(); seek(draft.profile.ticks[k]) }
    el("motors").append(b)
    return b
  })

  function sync(t: number) {
    tick = t
    if (!cursor || !draft) return
    const x = left + width * tick / last()
    cursor.setAttribute("x1", String(x))
    cursor.setAttribute("x2", String(x))
    targets(draft.profile, tick).forEach((v, i) => {
      motors[i].querySelector("strong")!.textContent = v.toFixed(2)
    })
    button("add").disabled = draft.profile.ticks.includes(tick) || draft.profile.ticks.length >= limits.knots
  }

  function retimed() {
    const { values, ticks } = draft.profile
    const next = [0]
    for (let j = 1; j < ticks.length; j++) {
      const delta = Math.max(...values[j].map((v, i) => Math.abs(v - values[j-1][i])))
      const required = Math.max(1, Math.ceil(delta * rate / limits.slew - 1e-8))
      next.push(next[j-1] + Math.max(required, ticks[j] - ticks[j-1]))
    }
    return next
  }

  function draw() {
    if (!draft) return
    const p = draft.profile
    width = Math.max(1, graph.clientWidth - left - 18)
    height = Math.max(1, graph.clientHeight - top - 26)
    graph.replaceChildren()
    for (const v of [0, 1, 2, 3, limits.peak]) {
      const y = top + height * (1 - v / limits.peak)
      svg(graph, "line", { x1: left, x2: left+width, y1: y, y2: y, stroke: "#dae3eb" })
      svg(graph, "text", { x: left-9, y: y+4, "text-anchor": "end" }).textContent = String(v)
    }
    for (let i = 0; i <= 4; i++) {
      const x = left + width * i / 4
      svg(graph, "text", { x, y: top+height+20, "text-anchor": i === 4 ? "end" : "middle" })
        .textContent = (last()*i/4/rate).toFixed(1) + " s"
    }
    const { x, y } = plot(graph, p, limits.peak, width, height, motor, left, top)
    cursor = svg(graph, "line", { y1: 3, y2: height + top + 3, stroke: "#172d46", "stroke-dasharray": "4 3" })
    p.ticks.forEach((t, j) => {
      const locked = !j || j === p.ticks.length - 1
      const value = p.values[j][motor], color = locked ? "#738699" : tendonColors[motor]
      const dot = svg(graph, "circle", { cx: x(t), cy: y(value), r: locked ? 3 : j === k ? 6 : 5,
        stroke: color, "stroke-width": 2, fill: j === k || locked ? color : "white" })
      if (locked) return
      const attrs = { tabindex: 0, role: "slider", "aria-label": "M" + (motor+1) + " at " + (t/rate).toFixed(2) + " s",
        "aria-valuemin": 0, "aria-valuemax": Math.min(limits.peak, limits.pairLimit - p.values[j][paired()]),
        "aria-valuenow": value, "aria-orientation": "vertical" }
      for (const [key, val] of Object.entries(attrs)) dot.setAttribute(key, String(val))
      dot.onpointerdown = e => {
        e.preventDefault()
        e.stopPropagation()
        graph.setPointerCapture(e.pointerId)
        drag = { y: e.clientY, value, saved: false }
        k = j
        draw()
        seek(t)
      }
      dot.onkeydown = e => {
        if (!["ArrowUp", "ArrowDown"].includes(e.key)) return
        e.preventDefault()
        k = j
        setValue(value + (e.key === "ArrowUp" ? .01 : -.01))
        graph.querySelectorAll<SVGCircleElement>("circle")[k].focus()
      }
    })
    motors.forEach((b, i) => b.setAttribute("aria-pressed", String(motor === i)))
    const options = p.ticks.slice(1, -1).map((t, i) => new Option((t/rate).toFixed(2) + " s", String(i+1)))
    select("knot").replaceChildren(...options)
    select("knot").value = String(k)
    input("duration").value = String(+(last()/rate).toFixed(2))
    input("duration").max = String(limits.seconds)
    input("target").max = maximum().toFixed(2)
    input("target").value = p.values[k][motor].toFixed(2)
    el("motor").textContent = "M" + (motor+1)
    const sum = p.values[k][motor] + p.values[k][paired()]
    el("pair").textContent = "M" + (motor+1) + " + M" + (paired()+1) + " · " + sum.toFixed(2) + " / " + limits.pairLimit + " kgf"
    button("undo").disabled = !draft.history.length
    button("remove").disabled = p.ticks.length <= 3
    const length = retimed().at(-1)!
    el("invalid").textContent = length > last() ? "Ramp exceeds " + limits.slew + " kgf/s. Lengthen it or reduce the target." : ""
    button("stretch").hidden = length === last() || length > rate * limits.seconds
    sync(Math.min(last(), tick))
  }

  function save() {
    if (draft.history.length >= 100) draft.history.shift()
    draft.history.push(structuredClone(draft.profile))
  }
  function edited() {
    k = Math.min(k, draft.profile.ticks.length - 2)
    draw()
    changed()
    seek(draft.profile.ticks[k])
  }
  function setValue(value: number) {
    if (!Number.isFinite(value)) { draw(); return }
    if (!drag?.saved) save()
    if (drag) drag.saved = true
    draft.profile.values[k][motor] = Math.max(0, Math.min(maximum(), Math.round(value * 100) / 100))
    edited()
  }
  graph.onpointermove = e => {
    if (drag) setValue(drag.value + (drag.y - e.clientY) * limits.peak / height)
  }
  graph.onlostpointercapture = () => { drag = undefined }
  graph.onpointerdown = e => {
    const t = Math.max(0, Math.min(last(), Math.round((e.clientX - graph.getBoundingClientRect().left - left) / width * last())))
    const j = draft.profile.ticks.indexOf(t)
    if (j > 0 && j < draft.profile.ticks.length - 1) { k = j; draw() }
    seek(t)
  }
  select("knot").onchange = () => { k = +select("knot").value; draw(); seek(draft.profile.ticks[k]) }
  input("target").onchange = () => setValue(input("target").valueAsNumber)
  input("duration").onchange = () => {
    const p = draft.profile
    const end = Math.round(input("duration").valueAsNumber * rate)
    if (!Number.isFinite(end) || end < p.ticks.length - 1 || end > limits.seconds * rate) {
      draw()
      return
    }
    save()
    const before = last()
    p.ticks = p.ticks.map(t => Math.round(t * end / before))
    for (let j = 1; j < p.ticks.length; j++)
      p.ticks[j] = Math.min(end - p.ticks.length + 1 + j, Math.max(p.ticks[j-1]+1, p.ticks[j]))
    edited()
  }
  button("stretch").onclick = () => { save(); draft.profile.ticks = retimed(); edited() }
  button("undo").onclick = () => { draft.profile = draft.history.pop()!; edited() }
  button("add").onclick = () => {
    save()
    const p = draft.profile
    k = p.ticks.findIndex(t => t > tick)
    p.values.splice(k, 0, targets(p, tick))
    p.ticks.splice(k, 0, tick)
    edited()
  }
  button("remove").onclick = () => {
    save()
    draft.profile.values.splice(k, 1)
    draft.profile.ticks.splice(k, 1)
    edited()
  }
  new ResizeObserver(draw).observe(graph)
  return { guides, sync, load(next: Draft) {
    draft = next
    const rows = draft.profile.values
    k = Math.max(1, rows.findIndex(row => row.some(v => v !== limits.preload)))
    motor = rows[k].findIndex(v => v !== limits.preload)
    if (motor < 0) motor = 0
    draw()
  } }
}
