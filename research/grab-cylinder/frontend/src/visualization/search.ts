import { $ } from "../dom"
type Node = {
  parent: number
  stage: number
  motor: number[]
  xyz: number[][]
  error: number
  status: string
  seconds?: number
  generation?: number
  release?: number
  cost?: number
}
type Projection = { points: number[][]; variance: number[]; targets?: number[][] }
export type Graph = { nodes: Node[]; views: { xyz: Projection; motor: Projection } }
export type Timing = {
  total_s: number
  forward_evaluations: number
  first_verified_s: number | null
  stages: { stage: string; seconds: number }[]
}
export function showTiming(t?: Timing) {
  const line = $("wpTiming")
  line.textContent = ""
  if (!t) return
  const totals = new Map<string, number>()
  for (const s of t.stages) totals.set(s.stage, (totals.get(s.stage) ?? 0) + s.seconds)
  line.textContent = [
    `Planning ${t.total_s.toFixed(1)} s`,
    `${t.forward_evaluations} approaches`,
    t.first_verified_s == null
      ? "No verified path"
      : `First verified at ${t.first_verified_s.toFixed(1)} s`,
    ...Array.from(totals, ([key, s]) => key.replace(/_/g, " ") + " " + s.toFixed(1) + " s"),
  ].join(" · ")
}

type Frame = {
  title: string
  ids: number[]
  sampling?: boolean
  duration?: number
  summary?: string
}

function route(nodes: Node[], end: number) {
  const path: number[] = []
  for (let i = end; i != null; i = nodes[i].parent) path.push(i)
  return path.reverse()
}

function playbackFrames(nodes: Node[], winner: number, blocked: number) {
  const frames: Frame[] = []
  const indices = nodes.map((_, i) => i)
  const approach = route(nodes, winner)
  const stages = nodes[winner].stage
  const batches = (release: boolean) => {
    const base = release ? approach : [0]
    const candidates = indices.filter(
      (i) =>
        nodes[i].generation != null &&
        (release ? nodes[i].release === winner : nodes[i].release == null),
    )
    for (const generation of new Set(candidates.map((i) => nodes[i].generation))) {
      const group = candidates.filter((i) => nodes[i].generation === generation)
      const ends = group.filter((i) => nodes[i].stage === (release ? 0 : stages))
      const title = generation
        ? (release ? "Release" : "Approach") + " · Round " + generation
        : release
          ? "Direct release"
          : "Demonstrated approach"
      const ids = [...base, ...group]
      if (ends.length > 1)
        frames.push({
          title: title + " · Sampling",
          ids,
          sampling: true,
          duration: 650,
          summary: ends.length + " trajectories",
        })
      const costs = ends.map((i) => nodes[i].cost).filter((x) => x != null)
      const retained = ends.filter((i) => nodes[i].status === "Retained").length
      const failed = ends.filter((i) => rejected(nodes[i])).length
      const summary = [
        retained && retained + " retained",
        failed && failed + " rejected",
        costs.length && "Lowest cost " + Math.min(...costs).toFixed(2),
      ]
        .filter(Boolean)
        .join(" · ")
      frames.push({ title: title + (generation ? " · Evaluation" : ""), ids, summary })
    }
  }
  batches(false)
  if (blocked) {
    frames.at(-1).title = "No clear approach"
    return frames
  }
  const verified = nodes[winner].status === "Verified"
  const errors = (ids: number[]) =>
    ids
      .filter((i) => nodes[i].stage)
      .map((i) => stageName(nodes[i], stages) + " " + nodes[i].error.toFixed(1) + " mm")
      .join(" · ")
  function reveal(path: number[], start: number, title: string) {
    for (let i = start; i < path.length - 1; i++) {
      frames.push({
        title: title + " · " + stageName(nodes[path[i]], stages),
        ids: path.slice(0, i + 1),
        summary: errors(path.slice(start, i + 1)),
        duration: 800,
      })
    }
  }
  reveal(approach, 1, "Selected approach")
  frames.push({ title: "Selected approach · Grasp", ids: approach, summary: errors(approach) })
  const end = indices.find(
    (i) => nodes[i].release === winner && nodes[i].generation == null && !nodes[i].stage,
  )
  if (end != null) {
    if (nodes.some((n) => n.release === winner && n.generation > 0)) batches(true)
    const path = route(nodes, end)
    reveal(path, approach.length, "Selected release")
    frames.push({
      title: verified ? "Verified grasp and release" : "Unverified attempt",
      ids: path,
      summary: "Release · " + (errors(path.slice(approach.length)) || "Return to preload"),
    })
  } else {
    frames.at(-1).title = verified ? "Verified approach" : "Unverified attempt"
  }
  return frames
}

function rejected(node: Node) {
  return node.status === "Blocked" || node.status === "Attempt"
}

function stageName(node: Node, stages: number) {
  if (!node.stage) return node.release == null ? "Start" : "Rest"
  return node.stage === stages ? "Grasp" : "W" + node.stage
}

// Fit once across the entire search so the axes stay still during playback.
function chart(view: Projection, svg: HTMLElement, nodes: Node[], stages: number) {
  const points = [...view.points, ...(view.targets ?? [])]
  const range = [0, 1].map((j) => {
    const values = points.map((p) => p[j])
    return [Math.min(...values), Math.max(...values)]
  })
  const scale = Math.min(...range.map(([a, b], j) => (j ? 276 : 446) / Math.max(b - a, 1e-8)))
  const xy = points.map((p) =>
    p.map((x, j) => (j ? 166 : 285) + (j ? -1 : 1) * scale * (x - (range[j][0] + range[j][1]) / 2)),
  )
  const axes = `<path d="M32 8V326H540" fill="none" stroke="#a9b9c6"/>
    <text x="220" y="350">PC1 · ${view.variance[0]}%</text>
    <text transform="translate(20 220) rotate(-90)">PC2 · ${view.variance[1]}%</text>`
  return (frame: Frame, selected: number) => {
    const color = (i: number) => {
      const n = nodes[i]
      if (!i) return "#17384e"
      if (frame.sampling && n.generation != null) return "#94a7b7"
      if (rejected(n)) return "#c54640"
      if (n.status === "Verified") return "#00775d"
      return n.status === "Retained" ? "#286bc2" : "#94a7b7"
    }
    const ids = [...frame.ids].sort(
      (a, b) => Number(nodes[a].status === "Retained") - Number(nodes[b].status === "Retained"),
    )
    const edges = ids.filter(Boolean).map((i) => {
      const n = nodes[i]
      const [x, y] = xy[n.parent],
        [u, v] = xy[i]
      return `<line x1="${x}" y1="${y}" x2="${u}" y2="${v}" stroke="${color(i)}"
        stroke-width="${n.generation == null ? 3.5 : 1.7}" opacity="${color(i) === "#94a7b7" ? 0.45 : 0.85}"
        ${n.release != null ? 'stroke-dasharray="6 4"' : ""}/>`
    })
    const dots = ids.map((i) => {
      const [x, y] = xy[i]
      return `<circle data-i="${i}" cx="${x}" cy="${y}" r="${nodes[i].generation == null ? 6 : 3.5}"
        fill="${color(i)}" stroke="white"><title>#${i} · ${stageName(nodes[i], stages)}</title></circle>`
    })
    const labels: number[][] = []
    const label = (x: number, y: number, title: string) => {
      for (const [dx, dy] of [
        [0, -14],
        [0, 25],
        [39, 5],
        [-39, 5],
        [0, -34],
        [0, 44],
      ]) {
        const u = x + dx,
          v = y + dy
        if (
          u < 58 ||
          u > 516 ||
          v < 15 ||
          v > 320 ||
          labels.some(([a, b]) => Math.abs(a - u) < 54 && Math.abs(b - v) < 18)
        )
          continue
        labels.push([u, v])
        return `<text class="wpLabel" text-anchor="middle" x="${u}" y="${v}">${title}</text>`
      }
      return ""
    }
    const targets = xy
      .slice(nodes.length)
      .map(
        ([x, y], i) =>
          `<path d="M${x} ${y - 8}l8 8 -8 8 -8 -8Z" fill="none" stroke="#863eb0" stroke-width="2"/>` +
          label(x, y, i + 1 === stages ? "Grasp" : "W" + (i + 1)),
      )
    const [x, y] = xy[selected]
    svg.innerHTML =
      axes +
      edges.join("") +
      dots.join("") +
      `<circle cx="${x}" cy="${y}" r="9" fill="none" stroke="#132e43" stroke-width="2"/>` +
      label(xy[0][0], xy[0][1], "Start") +
      targets.join("")
  }
}

export function searchPlot() {
  const section = document.createElement("section")
  section.hidden = true
  section.id = "wpSearch"
  section.innerHTML = `
    <div class="row"><b>Waypoints</b><button id="wpOpen">Replay search</button></div>
    <p id="wpErrors"></p>
    <p id="wpTiming"></p>
    <dialog id="wpPlot" aria-labelledby="wpHeading">
      <div class="row"><h2 id="wpHeading">Trajectory search · PCA</h2><button id="wpClose">Close</button></div>
      <div class="row"><b id="wpStage"></b><span id="wpStats"></span></div>
      <div class="wpCharts">
        <div><b>Posture</b> · Arm centerline<svg id="wpGraph" viewBox="0 0 550 360" aria-label="Posture PCA"></svg></div>
        <div><b>Actuation</b> · Six tendon commands<svg id="wpMotor" viewBox="0 0 550 360" aria-label="Actuation PCA"></svg></div>
      </div>
      <div id="wpLegend">
        <span id="wpTargets" style="color:#863eb0">◇ Editor reference</span>
        <span style="color:#637989">━ Sample</span><span style="color:#c54640">━ Rejected</span>
        <span style="color:#286bc2">━ Retained</span><span style="color:#00775d">━ Verified</span>
        <span>┄ Release</span>
      </div>
      <div class="row"><button id="wpPlay">Play</button>
        <input type="range" min="0" id="wpSlider" aria-label="Search playback">
        <span id="wpStep"></span></div>
      <div class="row"><select id="wpNode" aria-label="Search node"></select><b id="wpError"></b></div>
      <p id="wpLoads"></p>
    </dialog>`
  $("list").after(section)
  const dialog = $("wpPlot") as HTMLDialogElement
  document.body.append(dialog)
  const list = $("wpNode") as HTMLSelectElement
  const slider = $("wpSlider") as HTMLInputElement
  const play = $("wpPlay")
  let timer: number
  function pause() {
    window.clearTimeout(timer)
    timer = undefined
    play.textContent = slider.value === slider.max ? "Replay" : "Play"
  }
  $("wpClose").onclick = () => dialog.close()
  dialog.onclose = pause
  return (graph: Graph, winner: number, errors: number[], blocked = 0) => {
    pause()
    section.hidden = !graph || winner == null
    if (section.hidden) return
    const nodes = graph.nodes
    const frames = playbackFrames(nodes, winner, blocked)
    const stages = nodes[winner].stage
    const posture = chart(graph.views.xyz, $("wpGraph"), nodes, stages)
    const actuation = chart(graph.views.motor, $("wpMotor"), nodes, stages)
    const passes = route(nodes, winner).slice(1)
    $("wpErrors").textContent = blocked
      ? "No clear route found."
      : "Shape error · " +
        errors
          .map((x, i) => {
            const node = nodes[passes[i]]
            return (
              (i === errors.length - 1 ? "Grasp" : "W" + (i + 1)) +
              " " +
              x.toFixed(1) +
              " mm" +
              (node?.seconds != null ? " at " + node.seconds.toFixed(2) + " s" : "")
            )
          })
          .join(" / ")
    $("wpTargets").hidden = !graph.views.xyz.targets
    slider.max = String(frames.length - 1)
    function inspect(i: number) {
      const frame = frames[+slider.value]
      list.value = String(i)
      const node = nodes[i]
      $("wpError").textContent = [
        i ? "From #" + node.parent : "Start",
        i && node.error != null ? node.error.toFixed(2) + " mm RMS" : "",
        node.seconds != null ? node.seconds.toFixed(2) + " s" : "",
      ]
        .filter(Boolean)
        .join(" · ")
      $("wpLoads").textContent =
        "M1–M6 · " + node.motor.map((x) => x.toFixed(2)).join(" / ") + " kgf"
      posture(frame, i)
      actuation(frame, i)
    }
    function draw(index: number) {
      slider.value = String(index)
      const frame = frames[index]
      $("wpStage").textContent = frame.title
      $("wpStats").textContent = frame.summary ?? ""
      $("wpStep").textContent = index + 1 + " / " + frames.length
      list.replaceChildren(
        ...frame.ids.map(
          (i) =>
            new Option(
              "#" +
                i +
                " · " +
                stageName(nodes[i], stages) +
                " · " +
                (frame.sampling && nodes[i].generation != null ? "Sample" : nodes[i].status),
              String(i),
            ),
        ),
      )
      const focus = [...frame.ids]
        .reverse()
        .find((i) => nodes[i].status === "Retained" && !frame.sampling)
      inspect(focus ?? frame.ids.at(-1))
    }
    function advance(index: number) {
      draw(index)
      if (index === frames.length - 1) return pause()
      play.textContent = "Pause"
      timer = window.setTimeout(() => advance(index + 1), frames[index].duration ?? 1450)
    }
    for (const svg of [$("wpGraph"), $("wpMotor")]) {
      svg.onclick = (e) => {
        const id = (e.target as SVGElement).dataset.i
        if (id == null) return
        pause()
        inspect(+id)
      }
    }
    list.onchange = () => {
      pause()
      inspect(+list.value)
    }
    slider.oninput = () => {
      pause()
      draw(+slider.value)
    }
    play.onclick = () => {
      if (timer != null) pause()
      else advance(slider.value === slider.max ? 0 : +slider.value)
    }
    $("wpOpen").onclick = () => {
      pause()
      dialog.showModal()
      advance(0)
    }
    if (blocked) $("wpOpen").click()
  }
}
