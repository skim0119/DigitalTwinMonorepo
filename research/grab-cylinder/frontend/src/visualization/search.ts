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
}
type Projection = { points: number[][]; variance: number[] }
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

export function searchPlot() {
  const section = document.createElement("section")
  section.hidden = true
  section.id = "wpSearch"
  section.innerHTML = `
    <div class="row"><b>Waypoints</b><button id="wpOpen">Explore search</button></div>
    <p id="wpErrors"></p>
    <p id="wpTiming"></p>
    <dialog id="wpPlot">
      <div class="row"><h2>Approach paths · PCA</h2><button id="wpClose">Close</button></div>
      <div class="row"><select id="wpMode" aria-label="PCA projection">
        <option value="xyz">Arm shape</option><option value="motor">Motor commands</option>
      </select><span id="wpVariance"></span></div>
      <svg id="wpGraph" viewBox="0 0 640 330" aria-label="PCA of simulated candidates"></svg>
      <div id="wpLegend">Green · selected path &nbsp; Blue · retained &nbsp; Gray · alternative &nbsp; Red · blocked or missed</div>
      <label class="row"><span id="wpStage"></span><input type="range" min="0" id="wpSlider" aria-label="Waypoint stage"></label>
      <div class="row"><select id="wpNode" aria-label="Search node"></select><b id="wpError"></b></div>
      <p id="wpLoads"></p>
    </dialog>`
  $("list").after(section)
  const dialog = $("wpPlot") as HTMLDialogElement
  // The goal editor hides the results panel. A blocked search still opens
  // this modal, so it must stay outside the panel's hidden subtree.
  document.body.append(dialog)
  $("wpOpen").onclick = () => dialog.showModal()
  $("wpClose").onclick = () => dialog.close()
  const mode = $("wpMode") as HTMLSelectElement,
    list = $("wpNode") as HTMLSelectElement
  const slider = $("wpSlider") as HTMLInputElement
  const svg = document.getElementById("wpGraph")
  return (graph: Graph, winner: number, errors: number[], blocked = 0) => {
    section.hidden = !graph || winner == null
    if (section.hidden) return
    const route = new Set<number>(),
      nodes = graph.nodes
    for (let i = winner; i != null; i = nodes[i].parent) route.add(i)
    const passes = [...route]
      .reverse()
      .slice(1)
      .map((i) => nodes[i])
    $("wpErrors").textContent = blocked
      ? "No clear route found."
      : "Shape error · " +
        errors
          .map(
            (x, i) =>
              (i === errors.length - 1 ? "Grasp" : "W" + (i + 1)) +
              " " +
              x.toFixed(1) +
              " mm" +
              (passes[i]?.seconds != null ? " at " + passes[i].seconds.toFixed(2) + " s" : ""),
          )
          .join("  /  ")
    slider.max = String(blocked || errors.length)
    slider.value = slider.max
    let selected = winner
    function draw() {
      const { points, variance } = graph.views[mode.value === "motor" ? "motor" : "xyz"]
      const stage = +slider.value
      const visible = nodes.map((_, i) => i).filter((i) => nodes[i].stage <= stage)
      list.replaceChildren(
        ...visible.map(
          (i) =>
            new Option(
              "#" +
                i +
                " · " +
                (nodes[i].generation ? "Round " + nodes[i].generation + " · " : "") +
                nodes[i].status,
              String(i),
            ),
        ),
      )
      list.value = String(selected)
      const node = nodes[selected]
      $("wpStage").textContent =
        stage === 0
          ? "Preload"
          : stage === blocked
            ? "Blocked at " + stage
            : stage === errors.length
              ? "Grasp"
              : "Waypoint " + stage
      $("wpError").textContent = selected
        ? "From #" +
          node.parent +
          " · " +
          node.error.toFixed(2) +
          " mm RMS" +
          (node.seconds != null ? " · " + node.seconds.toFixed(2) + " s" : "")
        : "Start"
      $("wpLoads").textContent = "M1–M6 · " + node.motor.map((x) => x.toFixed(2)).join(" / ") + " kgf"
      $("wpVariance").textContent = "PC1 " + variance[0] + "% · PC2 " + variance[1] + "%"
      const range = [0, 1].map((j) => {
        const a = points.map((p) => p[j])
        return [Math.min(...a), Math.max(...a)]
      })
      const scale = Math.min(...range.map(([a, b], j) => (j ? 224 : 488) / Math.max(b - a, 1e-8)))
      const xy = points.map((p) =>
        p.map((x, j) => (j ? 151 : 330) + (j ? -1 : 1) * scale * (x - (range[j][0] + range[j][1]) / 2)),
      )
      svg.innerHTML =
        '<path d="M32 12V300H625" fill="none" stroke="#a9b9c6"/><text x="305" y="324">PC1</text><text transform="translate(20 166) rotate(-90)">PC2</text>'
      const color = (i: number) =>
        ["Blocked", "Attempt"].includes(nodes[i].status)
          ? "#bb423c"
          : route.has(i)
            ? "#00765e"
            : nodes[i].status === "Alternative"
              ? "#a9b8c4"
              : "#3978bb"
      visible.sort((a, b) => Number(route.has(a)) - Number(route.has(b)))
      for (const i of visible) {
        if (!i) continue
        const [x, y] = xy[nodes[i].parent],
          [u, v] = xy[i]
        svg.insertAdjacentHTML(
          "beforeend",
          `<line x1="${x}" y1="${y}" x2="${u}" y2="${v}" stroke="${color(i)}" stroke-width="${route.has(i) ? 3 : 1.5}" opacity=".72"/>`,
        )
      }
      for (const i of visible) {
        const [x, y] = xy[i]
        svg.insertAdjacentHTML(
          "beforeend",
          `<circle data-i="${i}" cx="${x}" cy="${y}" r="${i === selected ? 9 : 6}" fill="${color(i)}" stroke="${i === selected ? "#132e43" : "white"}" stroke-width="2"><title>#${i} · ${nodes[i].status}</title></circle>`,
        )
      }
      const labels: number[][] = []
      for (const i of route) {
        if (!visible.includes(i)) continue
        const [x, y] = xy[i],
          k = nodes[i].stage
        const title = !k ? "Start" : blocked === k ? "Blocked" : k === errors.length ? "Grasp" : "W" + k
        const options = [
          [0, -15],
          [0, 24],
          [44, 5],
          [-44, 5],
          [0, -35],
          [0, 43],
        ]
        const shift = options.find(
          ([dx, dy]) =>
            x + dx > 61 &&
            x + dx < 600 &&
            y + dy > 14 &&
            y + dy < 295 &&
            !labels.some(([a, b]) => Math.abs(a - x - dx) < 55 && Math.abs(b - y - dy) < 18),
        )
        if (!shift) continue
        labels.push([x + shift[0], y + shift[1]])
        svg.insertAdjacentHTML(
          "beforeend",
          `<text class="wpLabel" text-anchor="middle" x="${x + shift[0]}" y="${y + shift[1]}">${title}</text>`,
        )
      }
    }
    svg.onclick = (e) => {
      const i = (e.target as SVGElement).dataset.i
      if (i != null) {
        selected = +i
        draw()
      }
    }
    mode.onchange = draw
    list.onchange = () => {
      selected = +list.value
      draw()
    }
    slider.oninput = () => {
      selected = [...route].find((i) => nodes[i].stage === +slider.value)
      draw()
    }
    draw()
  }
}
