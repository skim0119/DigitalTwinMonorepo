type ElementFor<K> =
  K extends "adjustPlan" | "prepareTracking" ? HTMLButtonElement :
  K extends "controlLaw" ? HTMLSelectElement :
  K extends "tipGain" | "tipLimit" | "tipWrap" ? HTMLInputElement :
  K extends "searchMeter" ? HTMLProgressElement :
  K extends "localTwin" | "time" | "seed" | "position" | "angle" | "rounds" ? HTMLInputElement :
  K extends "view" | "sensors" | "pointSpeed" | "speed" | "group" ? HTMLSelectElement :
  K extends "twin" | "addTwin" | "custom" | "refresh" | "release" | "stop" | "reset" | "play" | "adjust" | "compare" | "cylinderTab" | "experiment" | "optimize" | "deploy" | "simulateMpc" | "videoSwitch" | "editForces" | "startRig" | "cancelRig" | "acceptRig" | "returnLive" | "closeForces" | "undoForce" | "resetForce" | "applyForce" | "restore" | "nextGoal" | "add" | "plan" | "align" | "check" | "run" ? HTMLButtonElement :
  K extends "machineRow" ? HTMLTemplateElement :
  K extends "clock" | "pos" | "deg" ? HTMLOutputElement :
  K extends "markerControls" | "setup" ? HTMLDetailsElement :
  K extends "forceGraph" ? SVGSVGElement :
  HTMLElement

export function $<K extends string>(id: K): ElementFor<K> {
  const element = document.getElementById(id)
  if (!element) throw new Error("Missing planner element " + id)
  return element as ElementFor<K>
}
