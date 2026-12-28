import { Vector3 } from "three"
import type { Quaternion } from "three"

// VFP guides in motor order, measured from local +X toward +Y.
export const tendonColors=["#175a9d","#087c72","#ab5120","#7253ac","#b43861","#347044"]
export const guideDegrees=[0,60,-60,120,-120,180]
export const guideDirections=guideDegrees.map(degrees=>{
  const angle=degrees*Math.PI/180
  return new Vector3(Math.cos(angle),Math.sin(angle),0)
})

// Both editors project each tendon onto the mount as seen in the 3D viewer.
export function tendonGuide(icon:SVGElement,i:number){
  const ns="http://www.w3.org/2000/svg"
  const title=document.createElementNS(ns,"title")
  title.textContent="Tendon "+(i+1)+" · "+guideDegrees[i]+"° from local +X"
  icon.setAttribute("role","img")
  icon.setAttribute("aria-label",title.textContent)
  const rim=document.createElementNS(ns,"ellipse")
  rim.setAttribute("rx","14")
  rim.setAttribute("fill","transparent")
  rim.setAttribute("stroke","#8798aa")
  rim.setAttribute("stroke-width","1.5")
  const dot=document.createElementNS(ns,"circle")
  dot.setAttribute("r","4")
  dot.setAttribute("fill",tendonColors[i])
  icon.append(title,rim,dot)
  return (toView:Quaternion,tilt:number)=>{
    const {x,y}=guideDirections[i].clone().applyQuaternion(toView)
    rim.setAttribute("ry",String(Math.max(1,14*tilt)))
    dot.setAttribute("cx",String(8.5*x))
    dot.setAttribute("cy",String(-8.5*y))
  }
}

export function orientTendons(camera:Quaternion,guides:ReturnType<typeof tendonGuide>[]){
  const toView=camera.clone().invert()
  const tilt=Math.abs(new Vector3(0,0,1).applyQuaternion(toView).z)
  guides.forEach(update=>update(toView,tilt))
}
