import * as T from "three"
import { armScene, poseArm, V } from "../../../../experiment/frontend/arm"
import { orientTendons, tendonGuide } from "../../../../experiment/frontend/tendons"

export type Frames = number[][][]
export type Geometry = { lengths: number[], radii: number[], links: Record<string, number> }

export function viewer(geometry: Geometry, guides: ReturnType<typeof tendonGuide>[]) {
  const container = document.getElementById("scene")!
  const view = document.getElementById("view") as HTMLSelectElement
  const trails = document.getElementById("trails") as HTMLInputElement
  const renderer = new T.WebGLRenderer({ antialias: true, alpha: true })
  const { camera, orbit, model, draw, buildArm, mesh } = armScene(container, renderer)
  const links = buildArm(geometry.radii)
  let z = 0
  const reference = geometry.lengths.map(length => [0, 0, z -= length])
  const colors = ["#057a70", "#9a5511", "#8452b7", "#c82661"]
  const stations = Object.entries(geometry.links).map(([name, index], i) => {
    const label = document.createElement("span")
    label.style.setProperty("--color", colors[i])
    label.textContent = name.replace("arm_", "").replace("tip", "Tip")
    document.getElementById("stations")!.append(label)
    const dot = mesh(new T.SphereGeometry(4.2, 20, 14), colors[i], model, true)
    dot.material.depthTest = false
    dot.renderOrder = 2
    const line = new T.Line(new T.BufferGeometry(),
      new T.LineBasicMaterial({ color: colors[i], transparent: true, opacity: .75 }))
    model.add(line)
    return { dot, line, index }
  })
  orbit.addEventListener("change", () => orientTendons(camera.quaternion, guides))
  function resize() {
    const w = container.clientWidth, h = container.clientHeight
    if (!w || !h) return
    const half = Math.max(183, 240 * h / w)
    Object.assign(camera, { top: half, bottom: -half, left: -half*w/h, right: half*w/h })
    camera.updateProjectionMatrix()
    renderer.setSize(w, h, false)
    draw()
  }
  function reset() {
    const direction = [V(-1, .48, .29), V(-1, 0, 0), V(0, -1, 0), V(0, -.001, 1)][view.selectedIndex]
    orbit.target.set(0, 0, -120)
    camera.position.copy(orbit.target).addScaledVector(direction.normalize(), 900)
    camera.zoom = 1
    orbit.update()
    resize()
  }
  let frames: Frames | undefined
  function seek(tick: number) {
    const points = frames?.[tick] ?? reference
    poseArm(links, points)
    for (const { index, dot } of stations) dot.position.fromArray(points[index])
    draw()
  }
  function load(next?: Frames) {
    frames = next
    for (const { line, index } of stations) {
      line.geometry.dispose()
      line.geometry = new T.BufferGeometry().setFromPoints(next?.map(frame => V(...frame[index])) ?? [])
      line.visible = trails.checked && !!next
    }
  }
  trails.onchange = () => {
    for (const { line } of stations) line.visible = trails.checked && !!frames
    draw()
  }
  view.onchange = reset
  document.getElementById("reset")!.onclick = () => { view.selectedIndex = 0; reset() }
  new ResizeObserver(resize).observe(container)
  reset()
  seek(0)
  return { load, seek }
}
