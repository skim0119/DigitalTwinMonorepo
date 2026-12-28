import * as T from "three"
import type { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js"
import { $ } from "./dom"
import { orientTendons, tendonColors, tendonGuide } from "./tendons"
import "./waypoints.css"

import { backgroundGrasp } from "./simulation/grasp"
import type { Geometry, Limits, Pose, PlanResult, Trial } from "./types"
import { searchPlot, showTiming, type Graph } from "./visualization/search"

const waypointColors = ["#ce4556", "#078caa", "#aa418a", "#b18a00", "#5361ce"]
const button = (label: string, action: () => void) => {
  const b = document.createElement("button")
  b.textContent = label
  b.onclick = action
  return b
}

export function waypointEditor(
  limits: Limits,
  callbacks: {
    scene: T.Scene
    orbit: OrbitControls
    draw: () => void
    ready: () => boolean
    geometry: () => Promise<Geometry>
    rest: () => number[][]
    endpoints: (id: string) => Promise<{ start: number[][]; goal: Pose; cancelled?: boolean }>
    cancelGrasp: (id: string) => Promise<unknown>
    preview: (
      points: Pose[],
      final: boolean,
    ) => Promise<{ xyz: number[][]; clear: boolean; turn: number; elapsed: number }>
    display: (xyz: number[][]) => void
    changed: () => void
  },
) {
  let poses: Pose[] = [],
    selected = -1,
    revision = "",
    capture: number[][] = null
  let start: number[][],
    goalKey = ""
  let ideal: number[][]
  const guides = new T.Group()
  callbacks.scene.add(guides)
  // Keep visibility out of planner payloads. Waypoint keys follow drag-and-drop.
  const hiddenLines = new WeakSet<Pose | HTMLElement>()
  function bindLineToggle(control: HTMLElement, key: Pose | HTMLElement = control) {
    function updateLabel() {
      const hidden = hiddenLines.has(key)
      control.classList.toggle("lineHidden", hidden)
      control.title = hidden ? "Middle-click to show line" : "Middle-click to hide line"
      control.setAttribute("aria-description", control.title)
    }
    control.onmousedown = (event) => {
      if (event.button === 1) event.preventDefault()
    }
    control.onauxclick = (event) => {
      if (event.button !== 1) return
      event.preventDefault()
      if (!hiddenLines.delete(key)) hiddenLines.add(key)
      updateLabel()
      drawReferences()
    }
    updateLabel()
  }
  function outline(
    points: number[][],
    color: T.ColorRepresentation,
    radius = 2,
    opacity = 0.84,
    order = 10,
  ) {
    let base = new T.Vector3()
    for (const xyz of points) {
      const tip = new T.Vector3(...xyz),
        delta = tip.clone().sub(base)
      const link = new T.Mesh(
        new T.CylinderGeometry(radius, radius, delta.length(), 10),
        new T.MeshBasicMaterial({
          color,
          transparent: true,
          opacity,
          depthTest: false,
          depthWrite: false,
        }),
      )
      link.position.lerpVectors(base, tip, 0.5)
      link.quaternion.setFromUnitVectors(new T.Vector3(0, 1, 0), delta.normalize())
      link.renderOrder = order
      guides.add(link)
      base = tip
    }
  }
  function clearGuides() {
    guides.traverse((o) => {
      if (o instanceof T.Mesh) {
        o.geometry.dispose()
        o.material.dispose()
      }
    })
    guides.clear()
  }
  const panel = document.createElement("section")
  panel.id = "waypointEditor"
  panel.hidden = true
  panel.innerHTML = `
    <div id="wpEndpoints"><button id="wpStart">Start</button><button id="wpIdeal">Geometry</button><button id="wpGoal" disabled>Simulated</button></div>
    <div id="wpFit" role="status"></div>
    <div id="wpQuality" role="status"></div>
    <button type="button" id="wpCancel" hidden>Cancel grasp</button>
    <button id="wpRetry" hidden>Retry grasp</button>
    <div id="wpQueue" aria-label="Planning order"></div>
    <small id="wpReturn"></small>
    <div id="wpOrderStatus" role="status"></div>
    <div class="row"><b id="wpTitle">Intermediate pose</b><small>Motor targets · kgf</small></div>
    <div id="wpInputs"></div>
    <div class="wpActions"><button id="wpPreview">Preview shape</button><button id="wpAdd">Add waypoint</button></div>
    <div id="wpStatus" role="status"></div>`
  $("algorithmRow").after(panel)
  const guides2D: ReturnType<typeof tendonGuide>[] = []
  const orient = () => orientTendons(callbacks.orbit.object.quaternion, guides2D)
  callbacks.orbit.addEventListener("change", orient)
  const inputs = tendonColors.map((color, i) => {
    const label = document.createElement("label")
    const icon = document.createElementNS("http://www.w3.org/2000/svg", "svg")
    icon.setAttribute("viewBox", "-16 -16 32 32")
    guides2D.push(tendonGuide(icon, i))
    const range = document.createElement("input"),
      value = document.createElement("input")
    range.type = "range"
    range.style.accentColor = color
    value.type = "number"
    for (const input of [range, value]) {
      input.min = "0"
      input.max = String(limits.peak)
      input.step = ".001"
      input.value = String(limits.preload)
      input.setAttribute("aria-label", "Motor " + (i + 1) + " target in kgf")
      input.oninput = () => {
        if (input === range) value.value = range.value
        else range.value = value.value
        capture = null
        status("")
      }
    }
    label.append(icon, range, value)
    $("wpInputs").append(label)
    return { range, value }
  })
  orient()
  const status = (message: string) => {
    $("wpStatus").textContent = message
  }
  function fill(motor: number[]) {
    inputs.forEach(({ range, value }, i) => {
      range.value = value.value = String(+motor[i].toFixed(3))
    })
  }
  function reset() {
    selected = -1
    capture = null
    $("wpOrderStatus").textContent = ""
    render()
  }
  function move(from: number, to: number) {
    if (from === to || !poses[to] || poses[to].final || poses[from]?.final) return
    const editing = poses[selected]
    const [point] = poses.splice(from, 1)
    poses.splice(to, 0, point)
    selected = poses.indexOf(editing)
    // Saved shapes are targets. A draft preview depends on the old prefix.
    capture = null
    callbacks.changed()
    callbacks.display((editing ?? point).xyz)
    render()
    $("wpOrderStatus").textContent = "Moved waypoint " + (from + 1) + " to position " + (to + 1) + "."
    status("")
    $("wpQueue").querySelectorAll<HTMLButtonElement>(".wpSelect")[to].focus({ preventScroll: true })
  }
  function draggable(row: HTMLElement, choose: HTMLButtonElement, index: number) {
    choose.onpointerdown = (e) => {
      if (!e.isPrimary || e.button !== 0) return
      const rows = Array.from($("wpQueue").querySelectorAll<HTMLElement>(".wpItem"))
      if (rows.length < 2) return
      const centers = rows.map((r) => {
        const b = r.getBoundingClientRect()
        return b.top + b.height / 2
      })
      const origin = e.clientY
      let target = index,
        dragging = false
      choose.setPointerCapture(e.pointerId)
      choose.onpointermove = (p) => {
        if (p.pointerId !== e.pointerId) return
        const dy = p.clientY - origin
        if (!dragging && Math.abs(dy) < 5) return
        dragging = true
        row.classList.add("moving")
        row.style.transform = "translateY(" + dy + "px)"
        const y = centers[index] + dy
        target = centers.reduce(
          (best, c, i) => (Math.abs(y - c) < Math.abs(y - centers[best]) ? i : best),
          index,
        )
        rows.forEach((r, i) => {
          if (i === index) return
          const shift = i > index && i <= target ? -1 : i < index && i >= target ? 1 : 0
          r.style.transform = "translateY(" + (centers[i + shift] - centers[i]) + "px)"
        })
      }
      choose.onlostpointercapture = () => {
        choose.onpointermove = null
        rows.forEach((r) => {
          r.classList.remove("moving")
          r.style.transform = ""
        })
      }
      choose.onpointerup = (p) => {
        if (!dragging || p.pointerId !== e.pointerId) return
        choose.releasePointerCapture(e.pointerId)
        const b = $("wpQueue").getBoundingClientRect()
        if (p.clientX >= b.left && p.clientX <= b.right) move(index, target)
      }
    }
  }
  function render() {
    drawReferences()
    const queue = $("wpQueue")
    queue.replaceChildren()
    const count = poses.filter((p) => !p.final).length
    $("wpReturn").textContent =
      "Release · " +
      [...Array(count)].map((_, i) => "W" + (count - i) + " → ").join("") +
      limits.preload.toFixed(2) +
      " kgf"
    if (count) queue.append("Start")
    poses.forEach((point, i) => {
      const row = document.createElement("div")
      if (point.final) return
      const label = "Waypoint " + (i + 1)
      row.className = "wpItem"
      const choose = button(label, () => {
        selected = i
        capture = point.xyz
        fill(point.motor)
        callbacks.display(point.xyz)
        render()
        status("")
      })
      choose.className = "wpSelect"
      bindLineToggle(choose, point)
      choose.style.borderLeft = "5px solid " + waypointColors[i]
      choose.setAttribute("aria-label", label)
      const bars = document.createElement("span")
      bars.className = "wpBars"
      bars.setAttribute("aria-hidden", "true")
      point.motor.forEach((force, j) => {
        const bar = document.createElement("i")
        bar.style.background = tendonColors[j]
        bar.style.height = Math.max(2, (22 * force) / limits.peak) + "px"
        bars.append(bar)
      })
      choose.append(bars)
      draggable(row, choose, i)
      choose.setAttribute("aria-pressed", String(selected === i))
      const remove = button("×", () => {
        poses.splice(i, 1)
        callbacks.changed()
        callbacks.display(start ?? callbacks.rest())
        reset()
        status("Removed " + label.toLowerCase() + ".")
      })
      remove.setAttribute("aria-label", "Remove " + label)
      row.append(choose)
      if (count > 1) {
        for (const delta of [-1, 1]) {
          const arrow = button(delta < 0 ? "↑" : "↓", () => move(i, i + delta))
          arrow.disabled = i + delta < 0 || i + delta >= count
          arrow.title = "Move " + label + (delta < 0 ? " up" : " down")
          arrow.setAttribute("aria-label", arrow.title)
          row.append(arrow)
        }
      }
      row.append(remove)
      queue.append(row)
    })
    if (count) queue.append("Simulated")
    if (selected >= 0)
      queue.append(
        button("+ New pose", () => {
          reset()
          status("")
        }),
      )
    $("wpTitle").textContent = selected < 0 ? "Intermediate pose" : "Edit waypoint " + (selected + 1)
    $("wpAdd").textContent = selected < 0 ? "Add waypoint" : "Update waypoint"
    ;($("wpAdd") as HTMLButtonElement).disabled =
      selected < 0 && poses.filter((p) => !p.final).length >= limits.count - 1
  }
  async function save(previewOnly: boolean) {
    const motor = inputs.map(({ value }) => value.valueAsNumber)
    if (!motor.every((x) => x >= 0 && x <= limits.peak)) {
      status("Check the six motor targets.")
      return
    }
    const last = poses.length - (poses.at(-1)?.final ? 1 : 0)
    const index = selected < 0 ? last : selected
    const point = { motor, xyz: capture, final: false }
    let message = ""
    if (!point.xyz) {
      status("Simulating from preload…")
      try {
        const preview = await callbacks.preview([...poses.slice(0, index), point], false)
        point.xyz = preview.xyz
        message = preview.clear ? "" : " Direct approach blocked."
      } catch (e) {
        status(e instanceof Error ? e.message : "Preview failed.")
        return
      }
    }
    if (previewOnly) {
      capture = point.xyz
      callbacks.display(capture)
      status("Preview only." + message)
      return
    }
    if (selected >= 0 && hiddenLines.has(poses[index])) hiddenLines.add(point)
    poses.splice(index, selected >= 0 ? 1 : 0, point)
    callbacks.changed()
    callbacks.display(point.xyz)
    reset()
    status("Waypoint " + (index + 1) + " saved." + message)
  }
  $("wpAdd").onclick = () => save(false)
  $("wpPreview").onclick = () => save(true)
  $("wpStart").onclick = () => {
    if (start) callbacks.display(start)
  }
  $("wpIdeal").onclick = () => {
    if (ideal) callbacks.display(ideal)
  }
  $("wpGoal").onclick = () => {
    if (poses.at(-1)?.final) callbacks.display(poses.at(-1).xyz)
  }
  for (const id of ["wpStart", "wpIdeal", "wpGoal"]) bindLineToggle($(id))
  const computeButton = $("wpRetry") as HTMLButtonElement
  function drawReferences() {
    clearGuides()
    if (start && !hiddenLines.has($("wpStart"))) outline(start, 0x2072b4)
    if (ideal && !hiddenLines.has($("wpIdeal"))) outline(ideal, 0x00965f)
    const goal = poses.at(-1)
    if (goal?.final && !hiddenLines.has($("wpGoal"))) outline(goal.xyz, 0x8952be)
    poses.forEach((point, i) => {
      if (point.final || hiddenLines.has(point)) return
      const active = i === selected
      const opacity = active ? 1 : selected < 0 ? 0.78 : 0.45
      outline(point.xyz, waypointColors[i], active ? 2.6 : 1.6, opacity, active ? 12 : 11)
    })
    ;($("wpGoal") as HTMLButtonElement).disabled = !goal?.final
    ;($("wpIdeal") as HTMLButtonElement).disabled = !ideal
    callbacks.draw()
  }
  function previewGeometry() {
    ideal = null
    computeButton.hidden = true
    $("wpFit").textContent = "Fitting geometry…"
    $("wpQuality").textContent = ""
    start ??= callbacks.rest()
    drawReferences()
    callbacks.display(start)
    void refreshGeometry()
  }
  function references(goal: Pose) {
    ideal = goal.ideal
    const [z, a] = goal.measured ?? []
    const contact = z != null && a != null ? " · " + z.toFixed(1) + " mm · " + a.toFixed(1) + "°" : ""
    $("wpQuality").textContent =
      (goal.held === false
        ? "Provisional · Hold check failed"
        : goal.matched === false
          ? "Provisional · Outside goal tolerance"
          : goal.held
            ? "Grasp passed the hold check"
            : "Saved grasp") +
      contact +
      (goal.rms == null ? "" : " · " + goal.rms.toFixed(1) + " mm RMS from geometry")
    computeButton.hidden = true
  }
  const { invalidate, refreshGeometry } = backgroundGrasp(
    panel,
    callbacks,
    (points) => {
      ideal = points
      drawReferences()
    },
    (rest, goal) => {
      start = rest
      // Preserve intermediate poses, current inputs and an active drag.
      poses = poses.filter((p) => !p.final)
      poses.push(goal)
      references(goal)
      drawReferences()
    },
  )
  const plot = searchPlot()
  return {
    invalidate,
    editGoal(key: string) {
      if (goalKey === key) return
      goalKey = key
      invalidate()
      poses = poses.filter((p) => !p.final)
      previewGeometry()
      render()
    },
    mode(visible: boolean, id: string, key: string) {
      panel.hidden = !visible
      guides.visible = visible
      $("editor").classList.toggle("guided", visible)
      if (id !== revision || goalKey !== key) {
        invalidate()
        goalKey = key
        poses = id !== revision ? [] : poses.filter((p) => !p.final)
        revision = id
        start = null
        ideal = null
        fill(Array(6).fill(limits.preload))
        reset()
        status("")
      }
      if (visible && !poses.at(-1)?.final && !ideal) previewGeometry()
    },
    request() {
      if (!poses.at(-1)?.final)
        throw Error(
          computeButton.hidden
            ? "Wait for the simulated grasp before planning."
            : "Retry the simulated grasp before planning.",
        )
      return poses
    },
    blocked(result: PlanResult) {
      const graph: Graph = result.graph
      const end = graph.nodes.length - 1
      plot(graph, end, [], result.blocked)
      showTiming(result.timing)
      ;($("wpPlot") as HTMLDialogElement).showModal()
    },
    show(result: PlanResult, trial: Trial) {
      if (result?.waypoints) {
        invalidate()
        const previous = poses
        poses = structuredClone(result.waypoints)
        poses.forEach((point, i) => {
          if (!point.final && hiddenLines.has(previous[i])) hiddenLines.add(point)
        })
        $("wpFit").textContent = ""
        start = result.graph?.nodes[0].xyz
        references(poses.at(-1))
        fill(poses.at(-2)?.motor ?? Array(6).fill(limits.preload))
        reset()
        status("")
      }
      plot(result?.graph, trial?.waypoint_node, trial?.waypoint_errors_mm)
      showTiming(result?.timing)
      if (trial?.return_errors_mm?.length) {
        $("wpErrors").textContent +=
          " · Release · " +
          trial.return_errors_mm
            .map(
              (e: number, i: number) =>
                "W" +
                (trial.return_errors_mm.length - i) +
                " " +
                e.toFixed(1) +
                " mm at " +
                trial.return_times_s[i].toFixed(2) +
                " s",
            )
            .join(" / ")
      }
    },
  }
}
