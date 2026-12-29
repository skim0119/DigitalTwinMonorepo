import * as T from "three"
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js"
import { guideDirections, tendonColors } from "./tendons"

export const V = (...coords: number[]) => new T.Vector3(...coords)
const up = V(0, 1, 0)

export function armScene(element: HTMLElement, renderer: T.WebGLRenderer) {
  const scene = new T.Scene(),
    camera = new T.OrthographicCamera(-200, 200, 200, -200, 1, 3000)
  camera.up.set(0, 0, 1)
  renderer.setPixelRatio(Math.min(2, devicePixelRatio))
  element.append(renderer.domElement)
  const orbit = new OrbitControls(camera, renderer.domElement)
  orbit.minZoom = 0.4
  orbit.maxZoom = 6
  const draw = () => renderer.render(scene, camera)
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
  const model = new T.Group()
  scene.add(model)
  function mesh(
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

  function buildArm(radii: number[]) {
    const mount = rod(24, 24, 6, 0x334961)
    mount.rotation.x = Math.PI / 2
    mount.position.z = 3
    guideDirections.forEach((direction, i) => {
      const { x, y } = direction.clone().multiplyScalar(21)
      mesh(new T.RingGeometry(1.75, 2.3, 32), 0xffffff, model, true).position.set(x, y, 6.02)
      mesh(new T.SphereGeometry(1.8), tendonColors[i], model, true).position.set(x, y, 6)
    })
    return radii.map((r, i) => {
      const link = new T.Group()
      model.add(link)
      rod(radii[Math.max(i - 1, 0)], r, 1, 0x2d5884, link)
      rod(r + 0.2, r + 0.2, 0.13, 0x142f4c, link).position.y = 0.43
      return link
    })
  }
  return { scene, camera, orbit, draw, model, mesh, rod, buildArm }
}

export function poseArm(links: T.Group[], frame: number[][], target?: number[][]) {
  let prev = V()
  let squared = 0
  frame.forEach((xyz, i) => {
    const point = V(...xyz),
      d = point.clone().sub(prev),
      link = links[i]
    if (target)
      squared += point.distanceToSquared(V(...target[i]))
    link.position.lerpVectors(prev, point, 0.5)
    link.scale.y = d.length()
    link.quaternion.setFromUnitVectors(up, d.normalize())
    prev = point
  })
  return Math.sqrt(squared / frame.length)
}
