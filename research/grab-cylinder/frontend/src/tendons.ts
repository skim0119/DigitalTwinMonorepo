import { Vector3 } from "three"

// VFP guides in motor order, measured from local +X toward +Y.
export const tendonColors=["#175a9d","#087c72","#ab5120","#7253ac","#b43861","#347044"]
export const guideDegrees=[0,60,-60,120,-120,180]
export const guideDirections=guideDegrees.map(degrees=>{
  const angle=degrees*Math.PI/180
  return new Vector3(Math.cos(angle),Math.sin(angle),0)
})
