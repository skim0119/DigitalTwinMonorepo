import { $ } from "./dom"
import { orientTendons, tendonGuide, tendonColors as colors } from "./tendons"
import type { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js"
import type { Profile } from "./types"

// Graph rows are motors. The profile table is indexed by knot, then motor.
export function profileEditor(
  orbit: OrbitControls,
  {
    pause,
    seek,
    apply,
  }: {
    pause: () => void
    seek: (time: number) => void
    apply: (values: number[][], simulate: boolean, gains: number[]) => void
  },
) {
  const panel = $("forcePanel"),
    graph = $("forceGraph")
  type Draft = { base: number[][]; gains: number[] }
  let p: Profile, values: number[][], draft: Draft, history: Draft[]
  let drag: { i: number; k: number; old: Draft; value: number; start: number } | null = null
  let clock = 0,
    width: number,
    height: number
  let cursor: SVGLineElement, labels: SVGTextElement[], lines: SVGPolylineElement[]
  let dots: { dot: SVGCircleElement; i: number; k: number }[]
  let preload: Set<number>
  const left = 67,
    top = 26
  $("forceGains").style.setProperty("--graph-top", top + "px")
  const inputs = colors.map((_, i) => {
    const input = document.createElement("input")
    input.type = "number"
    input.min = "0"
    input.step = "0.01"
    input.inputMode = "decimal"
    input.setAttribute("aria-label", "Tendon " + (i + 1) + " gain")
    input.setAttribute("aria-describedby", "forceStatus")
    input.title = "Multiply active targets for tendon " + (i + 1)
    let editing = false
    input.oninput = () => {
      pause()
      if (!editing) history.push(structuredClone(draft))
      editing = true
      draft.gains[i] = input.valueAsNumber
      update()
    }
    input.onblur = () => {
      editing = false
      if (input.validity.valid && Number.isFinite(draft.gains[i]))
        input.value = draft.gains[i].toFixed(2)
    }
    input.onkeydown = (e) => {
      if (e.key === "Enter") input.blur()
    }
    $("forceGains").append(input)
    return input
  })
  function restore(saved?: Draft) {
    draft = saved ?? { base: structuredClone(p.values), gains: inputs.map(() => 1) }
    inputs.forEach((input, i) => {
      const gain = draft.gains[i]
      input.value = Number.isFinite(gain) ? String(gain) : ""
      if (input.value && input.validity.valid) input.value = gain.toFixed(2)
    })
  }
  function scaled(v: number, k: number, i: number) {
    if (p.locked.includes(k)) return v
    // Some plans reach preload a few ticks before the protected final dwell.
    if (preload.has(k) && v === p.values[0][i]) return v
    return v * draft.gains[i]
  }
  const X = (t: number) => left + ((width - left - 13) * t) / p.ticks.at(-1)
  const Y = (i: number, v: number) =>
    top + (i + 1) * height - 10 - ((height - 20) * (v - p.floor)) / (p.peak - p.floor)
  function svg<K extends keyof SVGElementTagNameMap>(
    tag: K,
    attrs: Record<string, string | number>,
    text?: string,
    parent: SVGElement = graph,
  ) {
    const el = document.createElementNS("http://www.w3.org/2000/svg", tag)
    Object.entries(attrs).forEach(([k, v]) => el.setAttribute(k, String(v)))
    if (text != null) el.textContent = text
    parent.append(el)
    return el
  }
  const points = (rows: number[][], i: number) =>
    rows.map((r, k) => X(p.ticks[k]) + "," + Y(i, r[i])).join(" ")
  const guides: ReturnType<typeof tendonGuide>[] = []
  function orientGuides() {
    if (panel.hidden) return
    orientTendons(orbit.object.quaternion, guides)
  }
  orbit.addEventListener("change", orientGuides)
  function draw() {
    if (panel.hidden || !p) return
    width = graph.clientWidth
    height = width < 370 ? 53 : Math.max(54, Math.min(77, (innerHeight - 310) / 6))
    graph.style.height = top + 6 * height + 6 + "px"
    graph.replaceChildren()
    lines = []
    dots = []
    labels = []
    guides.length = 0
    for (let j = 0; j <= 4; j++) {
      const tick = (p.ticks.at(-1) * j) / 4,
        x = X(tick)
      svg("line", {
        x1: x,
        x2: x,
        y1: top,
        y2: top + height * 6,
        stroke: "#dbe3eb",
        "stroke-dasharray": "3 3",
      })
      svg(
        "text",
        { x, y: 16, "text-anchor": j === 4 ? "end" : j ? "middle" : "start" },
        (tick / 60).toFixed(1) + "s",
      )
    }
    const a = X(p.ticks[p.release - 1]),
      b = X(p.ticks[p.release])
    svg("rect", { x: a, y: top, width: b - a, height: height * 6, fill: "#e5f4f0" })
    for (let i = 0; i < 6; i++) {
      const y = top + i * height
      svg("line", { x1: 0, x2: width, y1: y, y2: y, stroke: "#e1e8ee" })
      const cx = 25,
        cy = y + height / 2 - 8
      const icon = svg("g", { transform: `translate(${cx} ${cy})`, cursor: "default" })
      guides.push(tendonGuide(icon, i))
      labels.push(svg("text", { x: cx, y: cy + 28, "text-anchor": "middle" }, ""))
      if (p.measured?.length)
        svg("path", {
          d: p.measured
            .map(
              ([t, ...row], j) =>
                (!j || t - p.measured[j - 1][0] > 6 ? "M" : "L") +
                X(t) +
                "," +
                Y(i, Math.max(p.floor, Math.min(p.peak, row[i]))),
            )
            .join(" "),
          stroke: "#8494a4",
          fill: "none",
        })
      svg("polyline", {
        points: points(p.values, i),
        stroke: "#95a6b7",
        "stroke-dasharray": "4 3",
        fill: "none",
        "stroke-width": 2,
      })
      lines.push(svg("polyline", { stroke: colors[i], fill: "none", "stroke-width": 2.2 }))
      p.ticks.forEach((t, k) => {
        const locked = p.locked.includes(k)
        const dot = svg("circle", {
          cx: X(t),
          r: locked ? 2.5 : 5,
          stroke: locked ? "#91a2b5" : colors[i],
          fill: locked ? "#91a2b5" : "white",
          "stroke-width": 2,
        })
        dots.push({ dot, i, k })
        if (locked) return
        dot.setAttribute("tabindex", String(0))
        dot.setAttribute("role", "slider")
        dot.setAttribute("aria-label", "Tendon " + (i + 1) + " at " + (t / 60).toFixed(2) + " seconds")
        dot.setAttribute("aria-valuemin", String(p.floor))
        dot.setAttribute("aria-valuemax", String(p.peak))
        dot.setAttribute("aria-orientation", "vertical")
        dot.onpointerdown = (e) => {
          e.preventDefault()
          e.stopPropagation()
          pause()
          graph.setPointerCapture(e.pointerId)
          drag = { i, k, old: structuredClone(draft), value: values[k][i], start: e.clientY }
          seek(t / 60)
        }
        dot.onkeydown = (e) => {
          if (!["ArrowUp", "ArrowDown"].includes(e.key)) return
          e.preventDefault()
          pause()
          seek(t / 60)
          history.push(structuredClone(draft))
          change(i, k, values[k][i] + (e.key === "ArrowUp" ? 0.01 : -0.01))
        }
      })
    }
    orientGuides()
    cursor = svg("line", {
      y1: top,
      y2: top + height * 6,
      stroke: "#192e45",
      "stroke-width": 1.4,
      "pointer-events": "none",
    })
    update()
  }
  function sync(t: number) {
    clock = t
    if (panel.hidden || !cursor) return
    const tick = Math.min(t * 60, p.ticks.at(-1))
    cursor.setAttribute("x1", String(X(tick)))
    cursor.setAttribute("x2", String(X(tick)))
    const k = Math.max(
      1,
      p.ticks.findIndex((v) => v >= tick),
    )
    const w = (tick - p.ticks[k - 1]) / (p.ticks[k] - p.ticks[k - 1])
    labels.forEach((el, i) => {
      const v = values[k - 1][i] * (1 - w) + values[k][i] * w
      el.textContent = v.toFixed(2)
    })
  }
  function update() {
    let warning = ""
    inputs.forEach((input, i) => {
      const gain = draft.gains[i],
        column = draft.base.map((r, k) => scaled(r[i], k, i))
      const issue =
        !Number.isFinite(gain) || gain < 0 || input.validity.stepMismatch
          ? "Enter a nonnegative gain in steps of 0.01."
          : column.some((v) => v > p.peak || v < p.floor)
            ? "Gain exceeds " + p.peak + " kgf."
            : ""
      input.setAttribute("aria-invalid", String(!!issue))
      input.classList.toggle("changed", gain !== 1)
      if (issue) warning ||= "Tendon " + (i + 1) + " · " + issue
      // Keep invalid drafts out of the graph and the command payload.
      column.forEach((v, k) => (values[k][i] = issue ? p.values[k][i] : v))
    })
    const dirty = !!warning || values.some((row, k) => row.some((v, i) => v !== p.values[k][i]))
    lines.forEach((line, i) => line.setAttribute("points", points(values, i)))
    dots.forEach(({ dot, i, k }) => {
      const v = values[k][i]
      dot.setAttribute("cy", String(Y(i, v)))
      dot.setAttribute("aria-valuenow", v.toFixed(3))
      if (!p.locked.includes(k)) {
        dot.setAttribute("fill", v === p.values[k][i] ? "white" : colors[i])
      }
    })
    $("undoForce").disabled = !history.length
    $("resetForce").disabled = !dirty && draft.gains.every((g) => g === 1)
    $("applyForce").disabled = !dirty || !!warning
    const simulate = $("simulateForce") as HTMLButtonElement
    simulate.disabled = dirty || !!warning
    simulate.title = dirty ? "Apply your changes first" : "Simulate the applied profile"
    $("closeForces").disabled = dirty
    $("forceStatus").classList.toggle("miss", !!warning)
    $("forceStatus").textContent =
      warning ||
      (dirty
        ? "Draft · Twin shows the last simulation."
        : "Gain scales each tendon’s active targets. Preload stays fixed.")
    sync(clock)
  }
  function change(i: number, k: number, v: number) {
    const gain = draft.gains[i]
    if (inputs[i].getAttribute("aria-invalid") === "true") return
    if (!gain) {
      $("forceStatus").textContent = "Increase tendon " + (i + 1) + " gain above zero to edit points."
      return
    }
    const { floor: low, peak: high } = p
    const requested = Math.round(v * 100) / 100
    const val = Math.max(low, Math.min(high, requested))
    draft.base[k][i] = val / gain
    if (k === p.release || k === p.release - 1)
      draft.base[k === p.release ? k - 1 : k + 1][i] = val / gain
    update()
    if (val !== requested)
      $("forceStatus").textContent =
        "Tendon " +
        (i + 1) +
        " limit reached · " +
        low.toFixed(3) +
        "–" +
        high.toFixed(3) +
        " kgf at this point"
  }
  graph.onpointerdown = (e) => {
    if (e.clientX - graph.getBoundingClientRect().left < left) return
    pause()
    const tick = (e.clientX - graph.getBoundingClientRect().left - left) / (width - left - 13)
    seek((Math.min(1, Math.max(0, tick)) * p.ticks.at(-1)) / 60)
  }
  graph.onpointermove = (e) => {
    if (!drag) return
    const { i, k, value, start } = drag
    change(i, k, value + ((start - e.clientY) * (p.peak - p.floor)) / (height - 20))
  }
  graph.onlostpointercapture = () => {
    if (drag) {
      history.push(drag.old)
      drag = null
      update()
    }
  }
  $("undoForce").onclick = () => {
    restore(history.pop())
    update()
  }
  $("resetForce").onclick = () => {
    history.push(draft)
    restore()
    update()
  }
  $("applyForce").onclick = () => apply(values, false, draft.gains)
  $("simulateForce").onclick = () => apply(values, true, draft.gains)
  new ResizeObserver(() => {
    if (!panel.hidden && width !== graph.clientWidth) draw()
  }).observe(graph)
  return {
    sync,
    open(profile: Profile) {
      p = profile
      history = []
      values = structuredClone(p.values)
      drag = null
      const atRest = (k: number) => p.values[k].every((v, i) => v === p.values[0][i])
      preload = new Set()
      for (let k = 0; k < p.release - 1 && atRest(k); k++) preload.add(k)
      for (let k = p.ticks.length - 1; k > p.release && atRest(k); k--) preload.add(k)
      restore()
      $("forceLimit").textContent =
        p.floor +
        "–" +
        p.peak +
        " kgf per tendon · Manual edits keep timing" +
        (p.measured?.length ? " · Gray shows previous forces aligned by phase" : "")
      panel.hidden = false
      draw()
    },
  }
}
