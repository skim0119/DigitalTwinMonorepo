import * as T from "three"
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js"
import { $ } from "../dom"
import { app, currentGoal } from "../session"
import { guideDirections, tendonColors } from "../tendons"
import { buttons, signed, status } from "../ui"

export const V = (...coords: number[]) => new T.Vector3(...coords)
let renderer: T.WebGLRenderer
try {
  renderer = new T.WebGLRenderer({ antialias: true, alpha: true })
} catch {
  status("waiting", "3D view unavailable. Enable WebGL and reload.")
  throw Error("WebGL unavailable")
}
export const scene = new T.Scene(),
  camera = new T.OrthographicCamera(-200, 200, 200, -200, 1, 3000)
camera.up.set(0, 0, 1)
renderer.setPixelRatio(Math.min(2, devicePixelRatio))
$("scene").append(renderer.domElement)
export const orbit = new OrbitControls(camera, renderer.domElement)
orbit.minZoom = 0.4
orbit.maxZoom = 6
export const draw = () => renderer.render(scene, camera)
orbit.addEventListener("change", draw)
scene.add(new T.HemisphereLight(0xffffff, 0xc6d9ef, 1.8))
const light = new T.DirectionalLight(0xfff8ea, 2.1)
light.position.set(5, -2, 7)
scene.add(light)
const grid = new T.GridHelper(640, 32, 0xb3c5d3, 0xd2dee7)
grid.rotation.x = Math.PI / 2
grid.position.z = -283
grid.material.transparent = true
grid.material.opacity = 0.58
scene.add(grid)
export const model = new T.Group()
export let links: T.Group[], axis: T.Vector3, center: T.Vector3, goal: T.Group
let cylinder: T.Group
scene.add(model)
export function mesh(
  geometry: T.BufferGeometry,
  color: T.ColorRepresentation,
  parent = model,
  flat = false,
) {
  const material = flat
    ? new T.MeshBasicMaterial({ color })
    : new T.MeshStandardMaterial({ color, roughness: 0.58 })
  const part = new T.Mesh(geometry, material)
  parent.add(part)
  return part
}
function rod(r1: number, r2: number, h: number, color: T.ColorRepresentation, parent = model) {
  return mesh(new T.CylinderGeometry(r2, r1, h, 48), color, parent)
}
const up = V(0, 1, 0)
const ghost = new T.Group()
const ghostToggle = $("ghostControl").querySelector("input")
ghostToggle.onchange = () => {
  ghost.visible = ghostToggle.checked
  draw()
}
export function targetPosture(points?: number[][]) {
  $("ghostControl").hidden = !points
  $("ghostError").textContent = ""
  ghost.traverse((o) => {
    if (o instanceof T.Mesh) {
      o.geometry.dispose()
      o.material.dispose()
    }
  })
  ghost.clear()
  if (points) {
    let base = V()
    points.forEach((xyz, i) => {
      const tip = V(...xyz),
        delta = tip.clone().sub(base)
      const link = rod(
        app.scene.radii[Math.max(0, i - 1)],
        app.scene.radii[i],
        delta.length(),
        0x8655cc,
        ghost,
      )
      link.position.lerpVectors(base, tip, 0.5)
      link.quaternion.setFromUnitVectors(up, delta.normalize())
      Object.assign(link.material, { transparent: true, opacity: 0.36, depthWrite: false })
      base = tip
    })
    ghost.visible = ghostToggle.checked
    model.add(ghost)
  }
  draw()
}
export function build(keepView = false) {
  model.traverse((o) => {
    if (o instanceof T.Mesh || o instanceof T.Line) {
      o.geometry.dispose()
      o.material.dispose()
    }
  })
  model.clear()
  ghost.clear()
  $("ghostControl").hidden = true
  center = V(...app.scene.geom.center_mm)
  axis = V(...app.scene.geom.axis)
  cylinder = new T.Group()
  model.add(cylinder)
  cylinder.position.copy(center)
  cylinder.quaternion.setFromUnitVectors(up, axis)
  const h = app.scene.length / 2,
    r = app.scene.radius
  rod(r, r, app.scene.length, 0xf1842e, cylinder)
  function band(start: number, end: number) {
    rod(r + 0.18, r + 0.18, end - start + 0.25, 0x9b402a, cylinder).position.y = (end + start) / 2
  }
  if (app.scene.side != null) band(h - 10, h)
  $("avoid").hidden = app.scene.side == null
  for (const point of app.scene.markers || []) {
    mesh(new T.SphereGeometry(6, 24, 16), 0x667482).position.fromArray(point)
  }
  const mount = rod(24, 24, 6, 0x334961)
  mount.rotation.x = Math.PI / 2
  mount.position.z = 3
  guideDirections.forEach((direction, i) => {
    const { x, y } = direction.clone().multiplyScalar(21)
    mesh(new T.RingGeometry(1.75, 2.3, 32), 0xffffff, model, true).position.set(x, y, 6.02)
    mesh(new T.SphereGeometry(1.8), tendonColors[i], model, true).position.set(x, y, 6)
  })
  links = app.scene.radii.map((r, i) => {
    const link = new T.Group()
    model.add(link)
    rod(app.scene.radii[Math.max(i - 1, 0)], r, 1, 0x2d5884, link)
    rod(r + 0.2, r + 0.2, 0.13, 0x142f4c, link).position.y = 0.43
    return link
  })
  goal = new T.Group()
  cylinder.add(goal)
  setPose()
  if (!keepView || (!app.previewSession && [1, 2].includes($("view").selectedIndex))) reset()
  else resize()
}
export function setPose(frame?: number[][]) {
  const reference = !frame
  if (reference) {
    let z = 0
    frame = app.scene.rest ?? app.scene.lengths.map((length) => [0, 0, (z -= length)])
  }
  let prev = V()
  let squared = 0
  frame.forEach((xyz, i) => {
    const point = V(...xyz),
      d = point.clone().sub(prev),
      link = links[i]
    if (!reference && ghost.children.length)
      squared += point.distanceToSquared(V(...app.trial.terminal_mm[i]))
    link.position.lerpVectors(prev, point, 0.5)
    link.scale.y = d.length()
    link.quaternion.setFromUnitVectors(up, d.normalize())
    prev = point
  })
  if (ghost.children.length)
    $("ghostError").textContent = reference
      ? ""
      : Math.sqrt(squared / frame.length).toFixed(1) + " mm RMS"
  draw()
}
function reset() {
  if (!app.scene) return
  const direction = [V(-1, 0.22, 0.43), axis, V(axis.y, -axis.x, 0.001), V(0, -0.001, 1)][
    $("view").selectedIndex
  ]
  orbit.target.copy(center).multiplyScalar(0.5)
  orbit.target.z = app.scene.custom ? (center.z - 129) / 2 : -128
  camera.position.copy(orbit.target).addScaledVector(direction.normalize(), 900)
  camera.zoom = 1
  orbit.update()
  resize()
}
export function resize() {
  const { clientWidth: w, clientHeight: h } = $("scene")
  if (!w || !h) return
  let half = Math.max(172, (155 * h) / w)
  if (app.scene?.custom) {
    const extent = Math.max(
      orbit.target.length(),
      orbit.target.distanceTo(V(0, 0, -258)),
      orbit.target.distanceTo(center) +
        Math.hypot(app.scene.length / 2 + app.scene.tip, app.scene.radius + 7),
    )
    half = Math.max(half, (extent + 26) * Math.max(1, h / w))
  }
  // Leave room for the view controls above short canvases.
  if (h < 400) half = Math.max(half, (145 * h) / Math.max(80, h - 100))
  Object.assign(camera, { top: half, bottom: -half, left: (-half * w) / h, right: (half * w) / h })
  camera.updateProjectionMatrix()
  renderer.setSize(w, h, false)
  draw()
}
new ResizeObserver(resize).observe($("scene"))
$("view").onchange = reset
$("reset").onclick = () => {
  $("view").selectedIndex = 0
  reset()
}

export function updateGoal() {
  if (!goal) return
  const [d, z, angle] = currentGoal()
  $("diagram").hidden = false
  goal.visible = !$("diagram").hidden
  const x = 80 + (142 * z) / app.scene.length
  $("point").setAttribute("cx", String(x))
  $("targetLabel").textContent = signed(z) + " mm · " + angle + "°"
  const tilt = (angle * Math.PI) / 180,
    cos = Math.cos(tilt),
    sin = Math.sin(tilt)
  const scale = Math.min(22, x - 3, 157 - x)
  const dx = cos * scale,
    dy = d * sin * scale
  $("tangent").setAttribute("d", `M${x - dx} ${42 + dy}L${x + dx} ${42 - dy}`)
  const tipEdge = 151 - 1420 / app.scene.length
  $("ends").setAttribute("d", app.scene.side == null ? "" : `M${tipEdge} 26H151V58H${tipEdge}Z`)
  $("pos").textContent = signed(z) + " mm"
  $("deg").textContent = angle + "°"
  buttons("directions").forEach((b) => b.setAttribute("aria-pressed", String(+b.dataset.sign === d)))
  goal.traverse((o) => {
    if (o instanceof T.Mesh || o instanceof T.Line) {
      o.geometry.dispose()
      o.material.dispose()
    }
  })
  goal.clear()
  goal.position.y = z
  const radius = app.scene.radius + 3
  // Limit both axial distance and sweep without reversing the winding at 90°.
  const reach = Math.min(35, app.scene.length / 2 - Math.abs(z))
  const halfLength = 1 / Math.max(Math.abs(cos) / reach, sin / (2.7 * radius))
  const span = (halfLength * sin) / radius
  const along = halfLength * cos
  const points = Array.from({ length: 65 }, (_, i) => {
    const t = i / 32 - 1,
      a = span * t * d
    return V(Math.sin(a) * radius, t * along, Math.cos(a) * radius)
  })
  const curve = new T.CatmullRomCurve3(points)
  mesh(new T.TubeGeometry(curve, 70, 1.8, 10, false), 0x008778, goal, true)
  const arrow = mesh(new T.ConeGeometry(5.2, 11, 24), 0x008778, goal, true)
  arrow.position.copy(curve.getPoint(1))
  arrow.quaternion.setFromUnitVectors(up, curve.getTangent(1))
  const front = camera.position.clone().sub(center).applyQuaternion(cylinder.quaternion.clone().invert())
  goal.rotation.y = Math.atan2(front.x, front.z) - d * span * 0.8
  draw()
}
