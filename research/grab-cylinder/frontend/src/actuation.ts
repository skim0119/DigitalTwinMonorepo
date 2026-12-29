import { $ } from "./dom"
import { orientTendons, tendonGuide, tendonColors as colors } from "./tendons"
import type { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js"
import type { Profile, ProfileTiming } from "./types"

// Graph rows are motors. The profile table is indexed by knot, then motor.
export function profileEditor(
  orbit: OrbitControls,
  {
    pause,
    seek,
    simulated,
    apply,
  }: {
    pause: () => void
    seek: (time: number) => void
    simulated: () => number[] | undefined
    apply: (values: number[][], simulate: boolean, gains: number[], timing?: ProfileTiming) => void
  },
) {
  const panel = $("forcePanel"),
    graph = $("forceGraph")
  const holdStart = $("holdStart") as HTMLInputElement
  const duration = $("holdDuration") as HTMLInputElement
  const time = $("forceTime") as HTMLInputElement
  const add = $("addPoint") as HTMLButtonElement
  const remove = $("removePoint") as HTMLButtonElement
  const setSimulated = $("setSimulated") as HTMLButtonElement
  const setZero = $("setZero") as HTMLButtonElement
  let grasp: number[] | undefined
  type Draft = ProfileTiming & { base: number[][]; gains: number[] }
  let p: Profile, values: number[][], draft: Draft, history: Draft[]
  let drag: { i: number; k: number; old: Draft; value: number; start: number } | null = null
  let clock = 0,
    width: number,
    height: number
  let cursor: SVGLineElement, labels: SVGTextElement[], lines: SVGPolylineElement[]
  let dots: { dot: SVGCircleElement; i: number; k: number }[]
  let preload: Set<number>, locked: Set<number>
  let first: number
  const seconds = (ticks: number) => String(+(ticks / 60).toFixed(3))
  const timingChanged = () =>
    draft.ticks.length !== p.ticks.length ||
    draft.release !== p.release ||
    draft.ticks.some((t, k) => t !== p.ticks[k])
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
    draft = saved ?? {
      base: structuredClone(p.values),
      gains: inputs.map(() => 1),
      ticks: [...p.ticks],
      release: p.release,
    }
    inputs.forEach((input, i) => {
      const gain = draft.gains[i]
      input.value = Number.isFinite(gain) ? String(gain) : ""
      if (input.value && input.validity.valid) input.value = gain.toFixed(2)
    })
  }
  function layout() {
    const { ticks, release, base } = draft
    const last = ticks.length - 1
    locked = new Set([...p.locked.slice(0, -2), last - 1, last])
    const atRest = (k: number) => base[k].every((v, i) => v === p.values[0][i])
    preload = new Set()
    for (let k = 0; k < release - 1 && atRest(k); k++) preload.add(k)
    for (let k = last; k > release && atRest(k); k--) preload.add(k)
    holdStart.value = seconds(ticks[release - 1])
    duration.value = seconds(ticks[release] - ticks[release - 1])
    time.max = seconds(ticks[last])
    values = structuredClone(base)
    draw()
  }
  function pointActions(tick: number) {
    const { ticks, release } = draft
    const k = ticks.indexOf(tick)
    const valid =
      inputs.every((input) => input.getAttribute("aria-invalid") !== "true") &&
      Number.isFinite(tick) &&
      tick > ticks[first] &&
      tick < ticks.at(-2)
    add.disabled = !valid || k >= 0 || (tick > ticks[release - 1] && tick < ticks[release])
    remove.disabled = !valid || k < 0 || locked.has(k) || k === release || k === release - 1
    const hold = tick >= ticks[release - 1] && tick <= ticks[release]
    const action = hold ? "Update the entire hold" : k < 0 ? "Insert a point here" : "Update this point"
    const unavailable = !grasp
      ? "This profile has no simulated grasp."
      : grasp.some((v, i) => v > 0 && !draft.gains[i])
        ? "Increase zero gains for active grasp tendons."
        : grasp.some((v) => v < p.floor || v > p.peak)
          ? "Simulated grasp exceeds the profile limits."
          : ""
    setSimulated.disabled = !valid || !!unavailable
    setSimulated.title = unavailable || action + " with the simulated grasp targets"
    setZero.disabled = !valid
    setZero.title = action + " with all six targets at 0 kgf"
  }
  function selectTick(tick: number) {
    pause()
    seek(tick / 60)
    // The draft can be longer than the last simulated timeline.
    sync(tick / 60)
  }
  function editHold() {
    const { ticks, release } = draft
    const start = Math.round(holdStart.valueAsNumber * 60)
    const length = Math.round(duration.valueAsNumber * 60)
    if (
      !Number.isFinite(start + length) ||
      start <= ticks[release - 2] ||
      start > p.ticks[p.release - 2] + 1800 ||
      length < 60 ||
      length > 1800
    ) {
      layout()
      $("forceStatus").textContent =
        "Start after the preceding point, within a 30 s ramp. Hold for 1–30 s."
      return
    }
    const shift = start + length - ticks[release]
    if (!shift && start === ticks[release - 1]) return
    history.push(structuredClone(draft))
    ticks[release - 1] = start
    for (let k = release; k < ticks.length; k++) ticks[k] += shift
    layout()
    selectTick(start)
  }
  holdStart.onchange = duration.onchange = editHold
  time.oninput = () => pointActions(Math.round(time.valueAsNumber * 60))
  time.onchange = () =>
    selectTick(
      Number.isFinite(time.valueAsNumber)
        ? Math.max(0, Math.min(draft.ticks.at(-1), Math.round(time.valueAsNumber * 60)))
        : 0,
    )
  function editPoint(action: "add" | "remove" | "simulated" | "zero") {
    const { ticks, base } = draft
    const tick = Math.round(clock * 60)
    const k = ticks.findIndex((t) => t >= tick)
    const button = { add, remove, simulated: setSimulated, zero: setZero }[action]
    if (k <= first || button.disabled) return
    history.push(structuredClone(draft))
    if (action === "remove") {
      base.splice(k, 1)
      ticks.splice(k, 1)
      if (k < draft.release) draft.release--
    } else {
      const w = (tick - ticks[k - 1]) / (ticks[k] - ticks[k - 1])
      const row = values[k].map((v, i) => {
        const gain = draft.gains[i]
        if (action === "zero") return 0
        if (action === "simulated") return gain ? grasp[i] / gain : 0
        return gain
          ? (values[k - 1][i] * (1 - w) + v * w) / gain
          : base[k - 1][i] * (1 - w) + base[k][i] * w
      })
      if (tick >= ticks[draft.release - 1] && tick <= ticks[draft.release]) {
        base[draft.release - 1] = row
        base[draft.release] = [...row]
      } else if (ticks[k] === tick) {
        base[k] = row
      } else {
        base.splice(k, 0, row)
        ticks.splice(k, 0, tick)
        if (k < draft.release) draft.release++
      }
    }
    layout()
    selectTick(tick)
  }
  add.onclick = () => editPoint("add")
  remove.onclick = () => editPoint("remove")
  setSimulated.onclick = () => editPoint("simulated")
  setZero.onclick = () => editPoint("zero")
  function scaled(v: number, k: number, i: number) {
    if (locked.has(k)) return v
    // Some plans reach preload a few ticks before the protected final dwell.
    if (preload.has(k) && v === p.values[0][i]) return v
    return v * draft.gains[i]
  }
  const X = (t: number) => left + ((width - left - 13) * t) / draft.ticks.at(-1)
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
  const points = (rows: number[][], i: number, ticks = draft.ticks) =>
    rows.map((r, k) => X(ticks[k]) + "," + Y(i, r[i])).join(" ")
  const guides: ReturnType<typeof tendonGuide>[] = []
  function orientGuides() {
    if (panel.hidden) return
    orientTendons(orbit.object.quaternion, guides)
  }
  orbit.addEventListener("change", orientGuides)
  function draw() {
    if (panel.hidden || !p) return
    width = graph.clientWidth
    height = width < 370 ? 53 : Math.max(54, Math.min(77, (innerHeight - 396) / 6))
    graph.style.height = top + 6 * height + 6 + "px"
    graph.replaceChildren()
    lines = []
    dots = []
    labels = []
    guides.length = 0
    for (let j = 0; j <= 4; j++) {
      const tick = (draft.ticks.at(-1) * j) / 4,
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
    const a = X(draft.ticks[draft.release - 1]),
      b = X(draft.ticks[draft.release])
    svg("rect", { x: a, y: top, width: b - a, height: height * 6, fill: "#e5f4f0" })
    for (let i = 0; i < 6; i++) {
      const y = top + i * height
      svg("line", { x1: 0, x2: width, y1: y, y2: y, stroke: "#e1e8ee" })
      const cx = 25,
        cy = y + height / 2 - 8
      const icon = svg("g", { transform: `translate(${cx} ${cy})`, cursor: "default" })
      guides.push(tendonGuide(icon, i))
      labels.push(svg("text", { x: cx, y: cy + 28, "text-anchor": "middle" }, ""))
      if (p.measured?.length && !timingChanged())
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
        points: points(p.values, i, p.ticks),
        stroke: "#95a6b7",
        "stroke-dasharray": "4 3",
        fill: "none",
        "stroke-width": 2,
      })
      lines.push(svg("polyline", { stroke: colors[i], fill: "none", "stroke-width": 2.2 }))
      draft.ticks.forEach((t, k) => {
        const fixed = locked.has(k)
        const dot = svg("circle", {
          cx: X(t),
          r: fixed ? 2.5 : 5,
          stroke: fixed ? "#91a2b5" : colors[i],
          fill: fixed ? "#91a2b5" : "white",
          "stroke-width": 2,
        })
        dots.push({ dot, i, k })
        if (fixed) return
        dot.setAttribute("tabindex", String(0))
        dot.setAttribute("role", "slider")
        dot.setAttribute(
          "aria-label",
          "Tendon " + (i + 1) + " at " + (t / 60).toFixed(2) + " seconds",
        )
        dot.setAttribute("aria-valuemin", String(p.floor))
        dot.setAttribute("aria-valuemax", String(p.peak))
        dot.setAttribute("aria-orientation", "vertical")
        dot.onpointerdown = (e) => {
          e.preventDefault()
          e.stopPropagation()
          pause()
          graph.setPointerCapture(e.pointerId)
          drag = { i, k, old: structuredClone(draft), value: values[k][i], start: e.clientY }
          selectTick(t)
        }
        dot.onkeydown = (e) => {
          if (!["ArrowUp", "ArrowDown"].includes(e.key)) return
          e.preventDefault()
          pause()
          selectTick(t)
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
    const ticks = draft.ticks
    const tick = Math.min(t * 60, ticks.at(-1))
    time.value = seconds(Math.round(tick))
    pointActions(Math.round(tick))
    cursor.setAttribute("x1", String(X(tick)))
    cursor.setAttribute("x2", String(X(tick)))
    const k = Math.max(
      1,
      ticks.findIndex((v) => v >= tick),
    )
    const w = (tick - ticks[k - 1]) / (ticks[k] - ticks[k - 1])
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
      column.forEach((v, k) => (values[k][i] = issue ? Math.min(p.peak, draft.base[k][i]) : v))
    })
    const dirty =
      !!warning ||
      timingChanged() ||
      values.some((row, k) => row.some((v, i) => v !== p.values[k][i]))
    lines.forEach((line, i) => line.setAttribute("points", points(values, i)))
    dots.forEach(({ dot, i, k }) => {
      const v = values[k][i]
      dot.setAttribute("cy", String(Y(i, v)))
      dot.setAttribute("aria-valuenow", v.toFixed(3))
      if (!locked.has(k)) {
        dot.setAttribute(
          "fill",
          v === p.values[p.ticks.indexOf(draft.ticks[k])]?.[i] ? "white" : colors[i],
        )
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
      $("forceStatus").textContent =
        "Increase tendon " + (i + 1) + " gain above zero to edit points."
      return
    }
    const { floor: low, peak: high } = p
    const requested = Math.round(v * 100) / 100
    const val = Math.max(low, Math.min(high, requested))
    draft.base[k][i] = val / gain
    if (k === draft.release || k === draft.release - 1)
      draft.base[k === draft.release ? k - 1 : k + 1][i] = val / gain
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
    selectTick(Math.round(Math.min(1, Math.max(0, tick)) * draft.ticks.at(-1)))
  }
  graph.onpointermove = (e) => {
    if (!drag) return
    const { i, k, value, start } = drag
    change(i, k, value + ((start - e.clientY) * (p.peak - p.floor)) / (height - 20))
  }
  graph.onlostpointercapture = () => {
    if (drag) {
      if (draft.base[drag.k][drag.i] !== drag.old.base[drag.k][drag.i]) history.push(drag.old)
      drag = null
      update()
    }
  }
  $("undoForce").onclick = () => {
    restore(history.pop())
    layout()
  }
  $("resetForce").onclick = () => {
    history.push(draft)
    restore()
    layout()
  }
  $("applyForce").onclick = () =>
    apply(
      values,
      false,
      draft.gains,
      timingChanged() ? { ticks: draft.ticks, release: draft.release } : undefined,
    )
  $("simulateForce").onclick = () => apply(values, true, draft.gains)
  new ResizeObserver(() => {
    if (!panel.hidden && width !== graph.clientWidth) draw()
  }).observe(graph)
  return {
    sync,
    open(profile: Profile) {
      p = profile
      grasp = simulated()
      history = []
      drag = null
      first = Math.max(...p.locked.slice(0, -2))
      restore()
      $("forceLimit").textContent =
        p.floor +
        "–" +
        p.peak +
        " kgf per tendon · 60 Hz" +
        (p.measured?.length ? " · Gray shows previous forces aligned by phase" : "")
      panel.hidden = false
      layout()
    },
  }
}
