type Envelope = {ticks:number[], release:number, floor:number, peak:number, slew:number}

export function adjustmentRange(p:Envelope, values:number[][], i:number, k:number){
  // Both ends of the hold move together. Only the two outer ramps constrain it.
  const first=k===p.release?k-1:k
  const last=k===p.release-1?k+1:k
  const before=values[first-1][i], after=values[last+1][i]
  const rise=(p.ticks[first]-p.ticks[first-1])*p.slew/60
  const fall=(p.ticks[last+1]-p.ticks[last])*p.slew/60
  const low=Math.max(p.floor,before-rise,after-fall)
  const high=Math.min(p.peak,before+rise,after+fall)
  // Preserve an existing sub-cent target when a short ramp leaves no grid point.
  return [Math.min(values[k][i],Math.max(p.floor,Math.ceil(low*100-1e-9)/100)),
          Math.max(values[k][i],Math.floor(high*100+1e-9)/100)]
}
