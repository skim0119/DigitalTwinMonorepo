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
type Projection = { points: number[][]; targets?: number[][] }
export type Graph = { nodes: Node[]; views: { xyz: Projection; motor: Projection } }
export type TreeGraph = Omit<Preview, "label"> & { frames: Frame[] }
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
          duration: 350,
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
        duration: 500,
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

function rejected(node: Pick<Node, "status">) {
  return node.status === "Blocked" || node.status === "Attempt"
}

function stageName(node: Node, stages: number) {
  if (!node.stage) return node.release == null ? "Start" : "Rest"
  return node.stage === stages ? "Grasp" : "W" + node.stage
}

type Preview = {
  nodes: Pick<Node, "parent" | "status" | "release">[]
  views: Graph["views"]
  label: string
}

function drawChart(svg: HTMLElement, view: Projection, nodes: Preview["nodes"], frame: Frame) {
  const points = [...view.points, ...(view.targets ?? [])]
  const ranges = [0, 1].map((j) => {
    const values = points.map((p) => p[j])
    return [Math.min(...values), Math.max(...values)]
  })
  const scale = Math.min(...ranges.map(([a, b], j) => (j ? 102 : 154) / Math.max(b - a, 1e-8)))
  const xy = points.map((p) =>
    p.map((x, j) => (j ? 59 : 85) + (j ? -1 : 1) * scale * (x - (ranges[j][0] + ranges[j][1]) / 2)),
  )
  const ids = [...frame.ids].sort(
    (a, b) => Number(nodes[a].status === "Retained") - Number(nodes[b].status === "Retained"),
  )
  const paths = ids.filter(Boolean).map((i) => {
    const node = nodes[i]
    const [x, y] = xy[node.parent],
      [u, v] = xy[i]
    const color = frame.sampling
      ? "#9daebb"
      : rejected(node)
        ? "#bb4039"
        : node.status === "Verified"
          ? "#00775d"
          : node.status === "Retained"
            ? "#286bc2"
            : "#9daebb"
    return `<g stroke="${color}" opacity="${color === "#9daebb" ? 0.55 : 0.94}">
      <line x1="${x}" y1="${y}" x2="${u}" y2="${v}" stroke-width="${node.status === "Verified" ? 2.5 : 1.2}"
        ${node.release != null ? 'stroke-dasharray="4 2"' : ""}/>
      <circle cx="${u}" cy="${v}" r="1.6" fill="${color}"/></g>`
  })
  const targets = xy
    .slice(nodes.length)
    .map(
      ([x, y]) =>
        `<path d="M${x} ${y - 4}l4 4 -4 4 -4 -4Z" fill="none" stroke="#863eb0" stroke-width="1.5"/>`,
    )
  svg.innerHTML =
    paths.join("") +
    targets.join("") +
    `<circle cx="${xy[0][0]}" cy="${xy[0][1]}" r="3" fill="#17384e"/>`
}

function drawPair(graph: Pick<Preview, "views" | "nodes">, frame: Frame) {
  $("searchPca").hidden = false
  drawChart($("wpGraph"), graph.views.xyz, graph.nodes, frame)
  drawChart($("wpMotor"), graph.views.motor, graph.nodes, frame)
  $("wpStats").textContent = frame.summary ?? ""
}

export function showPreview(preview?: Preview) {
  if (!preview) return
  drawPair(preview, {
    title: preview.label,
    ids: preview.nodes.map((_, i) => i),
    summary: preview.label + " · evaluated",
  })
}

let timer: number
export function stopReplay() {
  window.clearTimeout(timer)
  if ($("wpClose").hidden) return
  $("wpClose").hidden = true
  $("searchPca").hidden = true
  $("searchProgress").hidden = true
  $("elapsed").hidden = false
  $("searchStage").textContent = ""
}

function replay(graph: Graph | TreeGraph, frames: Frame[]) {
  stopReplay()
  $("gpuReadings").hidden = true
  $("elapsed").hidden = true
  $("wpClose").hidden = false
  $("searchProgress").hidden = false
  const meter = $("searchMeter")
  meter.max = frames.length
  function advance(index: number) {
    const frame = frames[index]
    $("searchStage").textContent = frame.title
    meter.value = index + 1
    drawPair(graph, frame)
    timer =
      index === frames.length - 1
        ? window.setTimeout(stopReplay, 2400)
        : window.setTimeout(() => advance(index + 1), frame.duration ?? 850)
  }
  advance(0)
}

export function searchPlot() {
  const section = document.createElement("section")
  section.hidden = true
  section.id = "wpSearch"
  section.innerHTML = `
    <div class="row"><b id="wpSearchTitle"></b><button id="wpOpen">Replay search</button></div>
    <p id="wpErrors"></p>
    <p id="wpTiming"></p>`
  $("list").after(section)
  $("wpClose").onclick = stopReplay
  return (graph: Graph | TreeGraph, winner: number, errors: number[], blocked = 0) => {
    stopReplay()
    section.hidden = !graph || (!("frames" in graph) && winner == null)
    if (section.hidden) return
    $("wpSearchTitle").textContent = "frames" in graph ? "RRT + CEM" : "Waypoints"
    if ("frames" in graph) {
      $("wpErrors").textContent = ""
      $("wpOpen").onclick = () => replay(graph, graph.frames)
      return
    }
    const nodes = graph.nodes
    const frames = playbackFrames(nodes, winner, blocked)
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

    $("wpOpen").onclick = () => replay(graph, frames)
    if (blocked) replay(graph, frames)
  }
}
