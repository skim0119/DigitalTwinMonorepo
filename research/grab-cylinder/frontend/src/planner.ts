import * as T from "three"
import {OrbitControls} from "three/examples/jsm/controls/OrbitControls.js"

import { $ } from "./dom"
import { guideDirections, tendonColors } from "./tendons"
import { renderPlans, usePlans } from "./Plans"
import { waypointEditor } from "./waypoints"
const V = (...coords) => new T.Vector3(...coords)
const buttons = id => [...$(id).querySelectorAll("button")]
const signed = n => (n > 0 ? "+" : "") + Math.round(n)
const errorMessage = (err:unknown) => err instanceof Error ? err.message : String(err)
const status = (id:string, msg:string) => {
  $(id).textContent = msg
  $(id).hidden = !msg
}
let state, result, trial, sign = 1, goals = [], playing = false, dirty = false, busy = false
let hasLab=false,experimentOpen=false,previewSession=null
let renderer
try {
  renderer = new T.WebGLRenderer({antialias:true, alpha:true})
} catch {
  status("waiting","3D view unavailable. Enable WebGL and reload.")
  throw Error("WebGL unavailable")
}
const scene = new T.Scene(), camera = new T.OrthographicCamera(-200,200,200,-200,1,3000)
camera.up.set(0,0,1)
renderer.setPixelRatio(Math.min(2,devicePixelRatio))
$("scene").append(renderer.domElement)
const orbit = new OrbitControls(camera,renderer.domElement)
orbit.minZoom = .4
orbit.maxZoom = 6
const draw = () => renderer.render(scene,camera)
orbit.addEventListener("change",draw)
scene.add(new T.HemisphereLight(0xffffff,0xc6d9ef,1.8))
const light = new T.DirectionalLight(0xfff8ea,2.1)
light.position.set(5,-2,7)
scene.add(light)
const grid = new T.GridHelper(640,32,0xb3c5d3,0xd2dee7)
grid.rotation.x = Math.PI/2
grid.position.z = -283
grid.material.transparent = true
grid.material.opacity = .58
scene.add(grid)
let model = new T.Group(), links, axis, center, goal, cylinder
scene.add(model)
function mesh(geometry,color,parent=model,flat=false) {
  const material = flat ? new T.MeshBasicMaterial({color}) : new T.MeshStandardMaterial({color,roughness:.58})
  const part = new T.Mesh(geometry,material)
  parent.add(part)
  return part
}
function rod(r1,r2,h,color,parent=model){
  return mesh(new T.CylinderGeometry(r2,r1,h,48),color,parent)
}
const up=V(0,1,0)
function build(keepView=false){
  model.traverse(o=>{if(o instanceof T.Mesh || o instanceof T.Line){o.geometry.dispose(); o.material.dispose()}})
  model.clear()
  center = V(...state.geom.center_mm)
  axis = V(...state.geom.axis)
  cylinder = new T.Group()
  model.add(cylinder)
  cylinder.position.copy(center)
  cylinder.quaternion.setFromUnitVectors(up,axis)
  const h=state.length/2,r=state.radius
  rod(r,r,state.length,0xf1842e,cylinder)
  function band(start,end){
    rod(r+.18,r+.18,end-start+.25,0x9b402a,cylinder).position.y=(end+start)/2
  }
  if(state.side != null){band(-h,state.side+20);band(h-10,h)}
  $("avoid").hidden=state.side==null
  for (const point of state.markers || []) {
    mesh(new T.SphereGeometry(6,24,16),0x667482).position.fromArray(point)
  }
  const mount=rod(24,24,6,0x334961)
  mount.rotation.x=Math.PI/2
  mount.position.z=3
  guideDirections.forEach((direction,i)=>{
    const {x,y}=direction.clone().multiplyScalar(21)
    mesh(new T.RingGeometry(1.75,2.3,32),0xffffff,model,true).position.set(x,y,6.02)
    mesh(new T.SphereGeometry(1.8),tendonColors[i],model,true).position.set(x,y,6)
  })
  links=state.radii.map((r,i)=>{
    const link=new T.Group()
    model.add(link)
    rod(state.radii[Math.max(i-1,0)],r,1,0x2d5884,link)
    rod(r+.2,r+.2,.13,0x142f4c,link).position.y=.43
    return link
  })
  goal = new T.Group()
  cylinder.add(goal)
  setPose(state.lengths.map((_,i)=>[0,0,-state.lengths.slice(0,i+1).reduce((a,b)=>a+b)]))
  if(!keepView || [1,2].includes($("view").selectedIndex))reset()
  else resize()
}
function setPose(frame){
  let prev=V()
  frame.forEach((xyz,i)=>{
    const point=V(...xyz), d=point.clone().sub(prev), link=links[i]
    link.position.lerpVectors(prev,point,.5)
    link.scale.y=d.length()
    link.quaternion.setFromUnitVectors(up,d.normalize())
    prev=point
  })
  draw()
}
function reset(){
  if(!state)return
  const direction=[V(-1,.22,.43),axis,V(axis.y,-axis.x,.001),V(0,-.001,1)][$("view").selectedIndex]
  orbit.target.copy(center).multiplyScalar(.5)
  orbit.target.z=state.custom?(center.z-129)/2:-128
  camera.position.copy(orbit.target).addScaledVector(direction.normalize(),900)
  camera.zoom=1
  orbit.update()
  resize()
}
function resize(){
  const {clientWidth:w,clientHeight:h}=$("scene")
  if(!w||!h)return
  let half=Math.max(172,155*h/w)
  if(state?.custom){
    const extent=Math.max(orbit.target.length(),orbit.target.distanceTo(V(0,0,-258)),
      orbit.target.distanceTo(center)+Math.hypot(state.length/2+state.tip,state.radius+7))
    half=Math.max(half,(extent+26)*Math.max(1,h/w))
  }
  // Leave room for the view controls above short canvases.
  if(h<400)half=Math.max(half,145*h/Math.max(80,h-100))
  Object.assign(camera,{top:half,bottom:-half,left:-half*w/h,right:half*w/h})
  camera.updateProjectionMatrix()
  renderer.setSize(w,h,false)
  draw()
}
new ResizeObserver(resize).observe($("scene"))
$("view").onchange=reset
$("reset").onclick=()=>{$("view").selectedIndex=0;reset()}

function updateGoal(){
  if(!goal)return
  const [d,z,angle]=currentGoal()
  $("diagram").hidden=false
  goal.visible=!$("diagram").hidden
  const x=80+142*z/state.length
  $("point").setAttribute("cx",String(x))
  $("targetLabel").textContent=signed(z)+" mm · "+angle+"°"
  const tilt=angle*Math.PI/180, cos=Math.cos(tilt), sin=Math.sin(tilt)
  const scale=Math.min(22,x-3,157-x)
  const dx=cos*scale,dy=d*sin*scale
  $("tangent").setAttribute("d",`M${x-dx} ${42+dy}L${x+dx} ${42-dy}`)
  const side=80+142*(state.side+20)/state.length
  const tipEdge=151-1420/state.length
  $("ends").setAttribute("d",state.side==null?"":`M9 26H${side}V58H9ZM${tipEdge} 26H151V58H${tipEdge}Z`)
  $("pos").textContent=signed(z)+" mm"
  $("deg").textContent=angle+"°"
  buttons("directions").forEach(b=>b.setAttribute("aria-pressed",String(+b.dataset.sign===d)))
  goal.traverse(o=>{o.geometry?.dispose();o.material?.dispose()})
  goal.clear()
  goal.position.y=z
  const radius=state.radius+3
  // Limit both axial distance and sweep without reversing the winding at 90°.
  const reach=Math.min(35,state.length/2-Math.abs(z))
  const halfLength=1/Math.max(Math.abs(cos)/reach,sin/(2.7*radius))
  const span=halfLength*sin/radius
  const along=halfLength*cos
  const points=Array.from({length:65},(_,i)=>{
    const t=i/32-1, a=span*t*d
    return V(Math.sin(a)*radius,t*along,Math.cos(a)*radius)
  })
  const curve = new T.CatmullRomCurve3(points)
  mesh(new T.TubeGeometry(curve,70,1.8,10,false),0x008778,goal,true)
  const arrow=mesh(new T.ConeGeometry(5.2,11,24),0x008778,goal,true)
  arrow.position.copy(curve.getPoint(1))
  arrow.quaternion.setFromUnitVectors(up,curve.getTangent(1))
  const front=camera.position.clone().sub(center).applyQuaternion(cylinder.quaternion.clone().invert())
  goal.rotation.y=Math.atan2(front.x,front.z)-d*span*.8
  draw()
}

let restart = false, replay = "nominal"
function setPhases(){
  $("outdated").hidden=true
  const prep=trial.prepare_ticks||0
  const bounds=[trial.start,trial.hold,trial.release,trial.stop]
  const labels=["Approach","Hold","Release"]
  if(prep){
    bounds.splice(1,0,trial.start+prep)
    labels.unshift("Prepare")
  }
  $("segments").replaceChildren(...labels.map((_,j)=>{
    const segment=document.createElement("span")
    segment.style.flex=String(bounds[j+1]-bounds[j])
    return segment
  }))
  $("phases").replaceChildren(...labels.map((label,j)=>{
    const b=document.createElement("button")
    b.textContent=label
    b.title=label+" · "+((bounds[j]-trial.start)/60).toFixed(2)+" s"
    b.onclick=()=>{pause();seek((bounds[j]-trial.start)/60)}
    return b
  }))
}
function seek(t){
  restart=false
  if(!trial)return
  const length=(trial.stop-trial.start)/60
  t=Math.min(t,length)
  $("time").value=t
  $("clock").textContent=t.toFixed(1)+" / "+length.toFixed(1)+" s"
  const active = t<(trial.hold-trial.start)/60 ? 0 : t<(trial.release-trial.start)/60 ? 1 : 2
  const phase=trial.prepare_ticks&&t>=trial.prepare_ticks/60?active+1:active
  buttons("phases").forEach((b,i)=>{
    b.classList.toggle("current",i===phase)
    b.setAttribute("aria-current",i===phase?"step":"false")
    $("segments").children[i].classList.toggle("current",i===phase)
  })
  const frames=trial.comparison?.[replay]?.frames||trial.frames
  const i=Math.min(frames.length-1,Math.floor(t*20))
  trial.showTip?.(i)
  forces?.sync(t)
  setPose(frames[i])
}
function pause(){
  playing=false
  $("glyph").setAttribute("d","M6 4v16l13-8Z")
  $("play").ariaLabel="Play motion"
}
$("play").onclick=()=>{
  if(playing)return pause()
  playing=true
  $("glyph").setAttribute("d","M6 4h4v16H6zM14 4h4v16h-4z")
  $("play").ariaLabel="Pause motion"
  const end=trial.playUntil??+$("time").max
  const start=performance.now()-1000*(restart || +$("time").value>=end ? 0 : +$("time").value)
  function tick(now){
    if(!playing)return
    const t=(now-start)/1000
    seek(Math.min(t,end))
    if(t>=end)pause()
    else requestAnimationFrame(tick)
  }
  requestAnimationFrame(tick)
}
$("time").oninput=()=>{pause();seek(+$("time").value)}
function currentGoal(){return [sign,+$("position").value,+$("angle").value]}
type Panel = "cylinder" | "goal" | "plans"

function tab(panel:Panel | "experiment"){
  document.body.classList.toggle("adjust",panel==="goal")
  document.body.classList.toggle("cylinderEdit",panel==="cylinder")
  $("cylinderTab").ariaPressed=String(panel==="cylinder")
  $("adjust").ariaPressed=String(panel==="goal")
  $("compare").ariaPressed=String(panel==="plans")
}
function navigateTo(panel:Panel){
  if(experimentOpen)return restoreWorkspace(panel)
  pause()
  tab(panel)
  if(matchMedia("(min-width:891px)").matches){
    const target=panel==="cylinder"?"cylinderPanel":panel==="goal"?"goalPanel":"planTools"
    $(target).scrollIntoView({block:"nearest"})
    const control=panel==="cylinder"?controls.x.number:panel==="goal"?$("position"):
      $("list").querySelector<HTMLButtonElement>('button[aria-pressed="true"]')
    control?.focus({preventScroll:true})
    control?.scrollIntoView({block:"nearest"})
  }else $("tabs").scrollIntoView({block:"nearest"})
}
$("cylinderTab").onclick=()=>navigateTo("cylinder")
$("adjust").onclick=$("nextGoal").onclick=()=>navigateTo("goal")
$("compare").onclick=()=>navigateTo("plans")
function setGoal([d,z,a]){
  sign=d
  $("position").value=z
  $("angle").value=a
  updateGoal()
}
function modelComparison(p:{winding:number, model_check?:Record<string,{
  error?:string, clear:boolean, admissible:boolean, ready:boolean, winding:number,
  gap_max_mm?:number, turn:number, wrapped:boolean
}>}){
  return Object.entries(p.model_check||{}).map(([fit,x])=>{
    const name=state.fits[fit]
    if(x.error)return name+" · "+x.error
    const status=[]
    if(!x.clear)status.push("marker conflict")
    if(!x.admissible)status.push("overlap")
    if(!x.ready)status.push("release failed")
    if(x.winding&&x.winding!==p.winding)status.push("reverse winding")
    const gap=x.gap_max_mm==null?"":" · "+x.gap_max_mm.toFixed(1)+" mm gap"
    return name+" "+Math.round(x.turn)+"° · "+(status.join(", ")||(x.wrapped?"wrap":"partial"))+gap
  }).join("  /  ")
}
const recentRun=$("recentRun") as HTMLSelectElement
const algorithm=$("algorithm") as HTMLSelectElement
const isGuided=(value:string)=>value==="waypoints"||value==="guided_cem"
const freeWinding=$("freeWinding") as HTMLSelectElement
freeWinding.onchange=()=>{
  if(+freeWinding.value)sign=+freeWinding.value
  edit()
  updateGraspMode()
}
function updateGraspMode(){
  const guided=!state.live&&isGuided(algorithm.value)
  const free=!state.live&&algorithm.value==="rrt_free"
  if(free&&!+freeWinding.value)freeWinding.value=String(sign===-1?-1:1)
  waypoints.mode(guided,state.revision,currentGoal().join(","))
  $("wpCemNote").hidden=!guided||algorithm.value!=="guided_cem"
  if(goal)goal.visible=true
  $("diagram").hidden=false
  for(const control of [$("position"),$("angle")])control.disabled=free
  $("directions").hidden=free
  freeWinding.hidden=!free
  $("plan").textContent=state.live?"Plan batch":guided?"Plan through poses":free?"Find grasps":"Plan this goal"
}
algorithm.onchange=()=>{updateGraspMode();draw()}
function listRecentPlans(runs:{id:string,time:number,goal:number[],speed:number,algorithm:string,free_winding?:number}[]=[]){
  $("recentRuns").hidden=false
  recentRun.replaceChildren(new Option(runs.length?"Open in simulation…":"No cached plans for this setup",""))
  for(const {id,time,goal,speed,algorithm,free_winding} of runs){
    const stamp=new Date(time*1000).toLocaleTimeString()
    const target=free_winding!=null?(free_winding===-1?"CW only":free_winding===1?"CCW only":"Either direction"):
      goal?(goal[0]<0?"CW":"CCW")+" · "+signed(goal[1])+" mm · "+goal[2]+"°":"Auto"
    const name=algorithms[algorithm]
    recentRun.add(new Option([stamp,name,target,Math.round(speed*100)+"%"].filter(Boolean).join(" · "),id))
  }
}
recentRun.onchange=()=>{
  const recall=recentRun.value
  recentRun.value=""
  if(!recall||busy||updating)return
  if(experimentOpen)return restoreWorkspace("goal",recall)
  task("Opening saved run…",()=>openSavedRun(recall))
}
async function openSavedRun(recall:string){
  pause()
  const data=await api("plan",{recall})
  clearPlans()
  showPlans(data)
}
function showPlans(data,index=0){
  if(data.blocked){
    waypoints.blocked(data)
    if(data.algorithm==="guided_cem")throw Error("No clear trajectory found. Adjust the approach or grasp.")
    throw Error("All routes blocked at pose "+data.blocked+". Adjust the pose or its approach.")
  }
  if(data.recent){
    state.recent=data.recent
    listRecentPlans(data.recent)
  }
  $("compare").disabled=false
  tab("plans")
  result=data
  $("list").classList.toggle("alternatives",!data.session)
  renderPlans(data.trials,!!data.session,index,select)
  $("timeline").hidden=false
  $("hardware").hidden=!data.session
  $("run").disabled=true
  if(data.session){
    $("summary").textContent=data.duration.toFixed(1)+" s plus settling · "+data.peak.toFixed(2)+" kgf peak · "+Math.round(data.speed*100)+"% speed"
    $("clips").hidden=!state.clips
  }
  select(index)
}
function select(i){
  pause()
  trial=result.trials[i]
  replay="nominal"
  $("feedback").hidden=!!trial.path_kgf||!result.plan_id||state.live||!!trial.verified
  $("deploy").hidden=!hasLab||custom||!result.plan_id
  $("deploy").disabled=busy||!!state.moved||!!trial.nominal&&!trial.verified
  $("tracking").hidden=!trial.comparison
  if(trial.comparison)showReplay("nominal")
  const p=trial.prediction
  const transfer=modelComparison(p)
  const gap=p.gap_max_mm==null?"":"Max gap "+p.gap_max_mm.toFixed(1)+" mm"
  const spacing=p.marker_spacing_mm==null?"":"Closest markers "+p.marker_spacing_mm.toFixed(1)+" mm"
  const change=trial.nominal?.side&&trial.nominal.side!==p.side&&p.side
    ?trial.nominal.side+" → "+p.side:""
  const readiness=hasLab&&!custom?(trial.verified
    ?"VFP motion verified · "+Math.round(trial.speed*100)+"% speed"+(!p.min_links?" · No sustained hold":!p.winding?" · No sustained winding":"")
    :result.speed<.25?"Simulation only · Choose at least 25% speed":trial.nominal?"Verification expired · Optimize again":"Deploy checks this motion at the current rest"):""
  status("transfer",[trial.path_note,readiness,change,gap,spacing,transfer&&"Same targets with "+transfer].filter(Boolean).join(" · "))
  usePlans.setState({selected:i})
  $("time").max=String((trial.stop-trial.start)/60)
  setPhases()
  const g=trial.goal||[p.winding,p.axial_mm??0,p.angle_deg??90]
  setGoal(g)
  dirty=false
  if(result.session){
    const indices=goals.flatMap((g,k)=>!+$("group").value||g[0]===+$("group").value?[k]:[])
    editing=indices[i%indices.length];renderQueue()
  }
  else if(state.live){goals[editing]=currentGoal();renderQueue()}
  $("optimize").disabled=busy||!result.plan_id
  $("plans").textContent=result.session?"Batch prediction":result.trials.length+(result.trials.length===1?" simulated plan":" simulated plans")+(result.elapsed_s?" · "+Math.round(result.elapsed_s)+" s":"")
  if(result.algorithm){
    algorithm.value=result.algorithm
    if(result.free_winding!=null)freeWinding.value=String(result.free_winding)
    updateGraspMode()
    $("plans").textContent=algorithms[result.algorithm]+" · "+$("plans").textContent
  }
  waypoints.show(result,trial)
  $("ringKey").textContent=trial.goal?"Goal":"Suggested goal"
  if(!result.session)$("speed").value=[...$("speed").options].find(o=>+o.value===(trial.speed??result.speed))?.value||"1"
  seek((trial.hold-trial.start)/60+Math.min(.5,(trial.release-trial.hold)/120))
  restart=true
}
function showReplay(run){
  const c=trial?.comparison
  if(!c?.fixed||!c?.mpc){
    replay="nominal"
    $("tracking").hidden=true
    return
  }
  replay=run
  $("tracking").hidden=false
  const {fixed,mpc}=c
  const labels={nominal:"Planned",fixed:"Fixed targets",mpc:"MPC"}
  const tested=c[run]
  buttons("replays").forEach(button=>{
    const key=button.dataset.run
    const p=(c[key]||trial).prediction
    const status=c[key]?.feasible===false?" · Failed":p.wrapped?" · Wrap":" · Partial"
    button.textContent=labels[key]+" · "+Math.round(p.turn)+"°"+status
    button.setAttribute("aria-pressed",String(key===run))
  })
  $("metrics").textContent="Tracking error · Fixed "+fixed.rms_mm.toFixed(2)+" mm → MPC "+mpc.rms_mm.toFixed(2)+" mm RMS"
  const failed=mpc.decisions.filter(d=>d.no_feasible_forecast).length
  const late=mpc.decisions.filter(d=>d.solve_ms>1000*c.interval_ticks/60).length
  const notes=[]
  if(failed)notes.push(failed+(failed===1?" forecast failed":" forecasts failed")+", prior targets retained")
  if(late)notes.push(late+(late===1?" solve exceeded ":" solves exceeded ")+Math.round(1000*c.interval_ticks/60)+" ms")
  if(tested){
    const p=tested.prediction
    if(p.clearance_error)notes.push(p.clearance_error)
    if(!p.admissible)notes.push("Overlap limit exceeded")
    if(!p.rest.ready)notes.push("Release or settling failed")
    if(trial.goal&&!p.success)notes.push("Goal missed")
  }
  $("trackingNote").textContent=notes.join(" · ")
  $("trackingNote").classList.toggle("miss",!!failed||tested?.feasible===false)
}
buttons("replays").forEach(b=>b.onclick=()=>{
  pause()
  showReplay(b.dataset.run)
  seek(+$("time").value)
})
async function refineRow(data,index,revision,speed){
  const row=data.trials[index]
  const physical=hasLab&&!custom&&data.speed>=.25
  if(physical&&!consoleMode.physical_optimize)throw Error("Restart the planner to verify physical plans.")
  try{
    const path=experimentOpen?"simulation/refine":"refine"
    const updated=await withProgress(path,{plan_id:data.plan_id,index,revision,speed})
    if(physical&&!updated.trial.verified)throw Error("Physical verification unavailable.")
    data.plan_id=updated.plan_id
    data.trials[index]=updated.trial
    delete data.distances
  }catch(err){
    delete row.verified
    throw err
  }
}
$("optimize").onclick=()=>{
  if(!result?.plan_id||dirty)return
  const index=result.trials.indexOf(trial)
  task("Optimizing plan "+(index+1)+"…",async()=>{
    pause()
    try{await refineRow(result,index,state.revision,+$("speed").value)}
    finally{showPlans(result,index)}
    restart=true
    buttons("list")[index].scrollIntoView({block:"nearest"})
  })
}
$("simulateMpc").onclick=()=>{
  if(!result?.plan_id||dirty||!$("seed").reportValidity())return
  task("Simulating MPC…",async()=>{
    pause()
    trial.comparison=await withProgress("mpc",{plan_id:result.plan_id,index:result.trials.indexOf(trial),
      seed:+$("seed").value,markers:$("sensors").value})
    showReplay("mpc")
    seek(trial.hold/60+.5)
    restart=true
  })
}
let editing=0
function renderQueue(){
  $("queue").replaceChildren()
  goals.forEach(([d,z,a],i)=>{
    const row=document.createElement("div")
    row.className="row"
    const button=document.createElement("button")
    button.textContent=(i===editing?"Editing ":"Goal ")+(i+1)+" · "+(d<0?"CW":"CCW")+" · "+signed(z)+" mm · "+a+"°"
    button.onclick=()=>{editing=i;setGoal(goals[i]);renderQueue()}
    const remove=document.createElement("button")
    remove.textContent="Remove"
    remove.disabled=goals.length===1
    remove.onclick=()=>{goals.splice(i,1);editing=0;setGoal(goals[0]);edit()}
    row.append(button,remove)
    $("queue").append(row)
  })
}
function edit(){
  if(!state)return
  pause()
  if(!experimentOpen)tab("goal")
  $("outdated").hidden=!trial
  $("deploy").disabled=true
  dirty=true
  updateGoal()
  if(!state.live&&isGuided(algorithm.value))waypoints.editGoal(currentGoal().join(","))
  $("ringKey").textContent="New goal"
  $("optimize").disabled=true
  $("hardware").hidden=true
  $("feedback").hidden=true
  replay="nominal"
  if(trial)seek(+$("time").value)
  if(state.live){
    goals[editing]=currentGoal()
    renderQueue()
  }
  if(result) {
    $("plans").textContent="Previous prediction"
    if(result.session)clearPlans()
  }
}
$("add").onclick=()=>{goals.push(currentGoal());editing=goals.length-1;edit()}
for (const id of ["position","angle","rounds","speed","group"])$(id).oninput=edit
buttons("directions").forEach(b=>b.onclick=()=>{sign=+b.dataset.sign;edit()})
function clearPlans(){
  $("compare").disabled=!experimentOpen
  $("outdated").hidden=true
  $("deploy").hidden=true
  pause()
  trial=result=null
  $("timeline").hidden=$("hardware").hidden=true
  $("feedback").hidden=true
  renderPlans([],false,-1,select)
  waypoints.show(null,null)
  status("transfer","")
  $("optimize").disabled=true
  $("plans").textContent=state?.live?"Batch prediction":"Simulated alternatives"
}
async function api(path,fields={}){
  const simulate=hasLab&&!experimentOpen&&["plan","refresh","custom","refine","mpc","progress"].includes(path)
  const response=await fetch((simulate?"/simulation/":"/")+path,{method:"POST",headers:{"Content-Type":"application/json"},
    body:JSON.stringify({revision:state?.revision,session:result?.session,
      server:["plan","refine","simulation/refine"].includes(path)?searchServers():path==="mpc"?twinServer:undefined,...fields})})
  const body=await response.json()
  if(!response.ok)throw Error(body.error)
  return body
}
let twinServer=null, probing=false
const machines=[]
const maxMachines=8
const local=$("localTwin")
function searchServers(){
  const selected=machines.filter(m=>m.toggle.checked).map(m=>m.host)
  if(local.checked)selected.push(null)
  return selected.length>1?selected:twinServer
}
function updateSearchPool(){
  const active=machines.filter(m=>m.toggle.checked)
  if(!active.length)local.checked=true
  twinServer=active[0]?.host||null
  const count=active.length+Number(local.checked), name=twinServer||"Local"
  local.disabled=!active.length||(!local.checked&&count>=maxMachines)
  for(const m of machines)m.toggle.disabled=!m.host||(!m.toggle.checked&&count>=maxMachines)
  $("twin").title="Digital twin · "+name+(count>1?" + "+(count-1):"")
  $("twinName").textContent=name+(count>1?" + "+(count-1):"")
  $("twin").setAttribute("aria-label",$("twin").title)
  const gpus=active.reduce((total,m)=>total+m.gpus,0)
  const devices=gpus?" · "+gpus+(gpus===1?" GPU":" GPUs"):""
  $("searchSummary").textContent=(count===1?"1 machine":count+" machines")+devices+" · One machine per direction"
}
function saveHosts(){
  try{
    localStorage.setItem("grasp.hosts",JSON.stringify(machines.map(m=>m.saved).filter(Boolean)))
  }catch{}
}
function addMachine(value=""){
  const row=$("machineRow").content.firstElementChild.cloneNode(true) as HTMLFormElement
  const [toggle,address]=row.querySelectorAll("input")
  const lamp=row.querySelector<HTMLElement>(".lamp"), note=row.querySelector("small")
  const m={toggle,address,host:null,gpus:0,saved:value,test:null as (initial?:boolean)=>Promise<void>}
  machines.push(m)
  function light(state,label,error=""){
    lamp.dataset.state=state
    lamp.title=label
    lamp.setAttribute("aria-label",label)
    toggle.setAttribute("aria-label","Use "+(address.value||"machine"))
    note.textContent=error
    note.hidden=!error
  }
  address.value=value
  light("idle","Untested")
  toggle.onchange=updateSearchPool
  address.oninput=()=>{
    m.host=null
    toggle.checked=false
    light("idle","Untested")
    updateSearchPool()
  }
  row.querySelector<HTMLButtonElement>("button[type=button]").onclick=()=>{
    machines.splice(machines.indexOf(m),1)
    row.remove()
    saveHosts()
    updateSearchPool()
  }
  m.test=async(initial=false)=>{
    if(probing||(!initial&&(busy||updating)))return
    const host=address.value.trim().toLowerCase()
    if(machines.some(other=>other!==m&&other.address.value.trim().toLowerCase()===host)){
      light("failed","Duplicate","This machine already has a row.")
      return
    }
    probing=true
    if(!initial)lock(true)
    $("machineList").inert=true
    light("testing","Testing")
    const button=row.querySelector("button")
    button.textContent="Testing…"
    try{
      const probe=await withProgress("twin",{server:host})
      m.gpus=probe.gpus??0
      m.host=m.saved=host
      saveHosts()
      light("ready",m.gpus?"Ready · "+m.gpus+(m.gpus===1?" GPU":" GPUs"):"Ready")
      if(initial&&machines.filter(other=>other.toggle.checked).length<maxMachines){
        toggle.checked=true
        local.checked=false
      }
    }catch(err){
      m.host=null
      toggle.checked=false
      light("failed","Test failed",errorMessage(err))
    }finally{
      button.textContent="Test"
      probing=false
      $("machineList").inert=false
      updateSearchPool()
      if(!initial)lock(false)
    }
  }
  row.onsubmit=e=>{e.preventDefault();m.test()}
  $("searchHosts").append(row)
  return m
}
local.onchange=updateSearchPool
$("addTwin").onclick=()=>addMachine().address.focus()
function setupMachines(){
  addMachine("kole")
  try{
    for(const host of new Set(JSON.parse(localStorage.getItem("grasp.hosts")||"[]"))){
      if(typeof host==="string"&&host.toLowerCase()!=="kole")addMachine(host)
    }
  }catch{}
  updateSearchPool()
}
async function testInitialMachines(){
  for(const machine of machines)await machine.test(true)
}
function lock(on){
  busy=on
  recentRun.disabled=on||updating||recentRun.options.length<2||!(experimentOpen?previewSession?.scene:state)
  $("deploy").disabled=on||dirty||!result?.plan_id||!trial||(!!trial.nominal&&!trial.verified)||!!state?.moved||experimentOpen
  $("pointPanel").inert=$("forcePanel").inert=on
  $("twin").disabled=(on&&!probing)||updating
  if(on&&!probing)$("twinPanel").hidePopover()
  $("refresh").disabled=on||updating
  $("custom").disabled=on||updating||experimentOpen
  $("tabs").inert=on||updating
  $("material").disabled=on||updating||!state
  $("cylinderPanel").inert=on
  $("feedback").inert=on
  $("editor").inert=$("list").inert=$("hardware").inert=on||!state
  $("auto").disabled=$("plan").disabled=$("customSearch").disabled=on||!state||updating
  $("optimize").disabled=on||dirty||!result?.plan_id||updating
  $("optimize").hidden=!!trial?.path_kgf||!!state?.live||(hasLab&&!custom&&!consoleMode.physical_optimize)
}
async function task(message,fn){
  if(busy)return
  lock(true)
  status("error","")
  status("waiting",message)
  try{await fn()}
  catch(err){status("error",errorMessage(err))}
  finally{lock(false);status("waiting","")}
}
function describe(s,keepView=false){
  listRecentPlans(s.recent)
  const previous=keepView?currentGoal():null
  const fit=$("material").value
  $("material").replaceChildren(...Object.entries(s.fits).map(([id,label])=>new Option(String(label),id)))
  $("material").hidden=s.live||Object.keys(s.fits).length<2
  if(!s.live && s.fits[fit])$("material").value=fit
  $("fitWarning").hidden=$("material").value!=="profile"
  $("editor").hidden=$("setup").hidden=false
  document.body.classList.toggle("live",s.live)
  $("mode").textContent=s.live?"Physical rig":fallbackReason?"Mocap unavailable":"Simulation"
  $("name").textContent=s.cylinder
  $("dimensions").textContent="Ø"+s.radius*2+" × "+s.length+" mm"
  $("facts").replaceChildren()
  const facts=[
    ...(s.custom?["Custom placement · No mocap",fallbackReason]:["Snapshot at "+new Date().toLocaleTimeString(),
    "Tracking · "+s.tracked.join(", ")]),
    "Center XYZ · "+s.geom.center_mm.map(v=>v.toFixed(1)).join(", ")+" mm",
    s.live?"Measured start required":"Nominal rest · 0.1 kgf preload",
    s.tip!=null?(s.assumed?"Assumed":"Configured")+" tip offset · "+s.tip+" mm":"",
    hasLab?"Video is controlled in Experiment.":"XRKineScope · Not connected to planner"
  ]
  if(s.missing.length)facts.push("Missing for physical planning · "+s.missing.join(", "))
  if(s.side!=null)facts.push("End passes · Single-marker tip only. The two-marker mount is blocked.")
  for(const fact of facts.filter(Boolean)){
    const p=document.createElement("p");p.textContent=fact;$("facts").append(p)
  }
  $("position").min=String(s.side==null?Math.floor(-s.length/2)+1:Math.floor(s.side+20)+1)
  $("position").max=String(Math.ceil(s.length/2-(s.side==null?0:10))-1)
  $("rounds").value=s.rounds
  if(![...$("speed").options].some(o=>+o.value===s.speed))$("speed").add(new Option(Math.round(s.speed*100)+"%",s.speed))
  $("speed").value=[...$("speed").options].find(o=>+o.value===s.speed).value
  $("batch").hidden=!s.live
  $("algorithmRow").hidden=s.live||!algorithm.length
  $("groupRow").hidden=!s.clips
  $("group").value="0"
  $("report").textContent=s.live?"Physical mode · Check the rig before starting.":""
  goals=s.goals.map(g=>[...g])
  editing=0
  build(keepView)
  setGoal(previous || (s.live?goals[0]:[1,0,90]))
  updateGraspMode()
  if(s.live)renderQueue()
  $("roi").replaceChildren()
  $("setup").inert=false
  for(const cam of s.cameras||[]){
    const label=document.createElement("label")
    label.textContent=cam.name+" · ROI (x y width height, full or saved)"
    const box=document.createElement("input")
    box.value=cam.roi_px?.join(" ")??(cam.roi_px===null?"full":"saved")
    box.onchange=edit
    label.append(box)
    $("roi").append(label)
  }
}
function showStage(message:string){
  if($("searchStage").textContent===message)return
  $("searchStage").textContent=message
  const meter=$("searchMeter")
  // Only measured counts in the twin's “N of M” messages fill the bar.
  const counts=message.match(/ · (\d+(?:\.\d+)?) of (\d+(?:\.\d+)?)(?: s)?$/)
  if(counts&&+counts[2]>0){
    meter.max=+counts[2]
    meter.value=+counts[1]
  }else meter.removeAttribute("value")
}
async function withProgress(path:string,args){
  if(path==="plan"&&(args.algorithm==="rrt_free"||isGuided(args.algorithm))){
    if(isGuided(args.algorithm)){
      args.goals=[currentGoal()]
      args.speed=1
      if(!args.preview_waypoint&&!args.waypoint_goal)args.waypoints=waypoints.request()
    }else{
      args.goals=[]
      args.free_winding=+freeWinding.value
    }
  }
  const started=performance.now()
  const probe=path==="twin"
  const endpoint=path==="simulation/refine"?"simulation/progress":"progress"
  let finished=false, polling=false
  showStage(probe?"Connecting to "+args.server+"…":$("waiting").textContent||"Preparing simulation…")
  $("waiting").hidden=true
  $("elapsed").textContent="0 s"
  $("searchProgress").hidden=false
  const timer=setInterval(async()=>{
    $("elapsed").textContent=Math.floor((performance.now()-started)/1000)+" s"
    if(probe||polling)return
    polling=true
    try{
      const {message}=await api(endpoint)
      if(message&&!finished)showStage(message)
    }catch{} // The main request reports errors.
    finally{polling=false}
  },500)
  try{return await api(path,args)}
  finally{
    finished=true
    clearInterval(timer)
    $("searchProgress").hidden=true
  }
}
async function plan(auto){
  pause()
  if(!state.live&&isGuided(algorithm.value))waypoints.request()
  $("hardware").hidden=true
  clearPlans()
  status("waiting",auto?"Searching both sides…":"Simulating motion…")
  const data=await withProgress("plan",{planner:"pathway",auto,fit:$("material").value,goals:auto?[]:state.live?goals:[currentGoal()],
    algorithm:state.live?undefined:algorithm.value||undefined,
    group:+$("group").value,roi:[...$("roi").querySelectorAll("input")].map(el=>el.value.trim()),
    rounds:state.live?+$("rounds").value:1,speed:+$("speed").value})
  showPlans(data)
}
function refresh(){
  if(custom)switchSource(false)
  task("Reading mocap…",async()=>{
    clearPlans()
    state=null
    model.visible=false
    $("diagram").hidden=true
    draw()
    $("mode").textContent="Snapshot"
    $("name").textContent="Cylinder"
    $("dimensions").textContent=""
    $("facts").replaceChildren()
    $("report").textContent=""
    try{
      state=await api("refresh")
    }catch(err){
      // Only a missing preview snapshot can fall back. Never substitute a
      // simulated scene in Experiment, or when a measured plan fails.
      if(experimentOpen)throw err
      switchSource(true,null,errorMessage(err)||"No mocap snapshot")
      return
    }
    // A missing snapshot should never wait on a remote GPU probe.
    if(checkMachinesOnRefresh){
      checkMachinesOnRefresh=false
      status("waiting","Checking machines…")
      await testInitialMachines()
    }
    measured=fromSnapshot(state)
    useMeasured=true
    model.visible=true
    describe(state)
    if(!state.live){
      tab("goal")
    }else tab("plans")
  })
}
$("auto").onclick=$("customSearch").onclick=()=>task("Searching…",()=>plan(true))
$("material").onchange=()=>{
  clearPlans()
  $("fitWarning").hidden=$("material").value!=="profile"
  build(true)
  updateGoal()
  status("error","")
  status("waiting","")
}
$("plan").onclick=()=>task("Planning…",()=>plan(false))
$("refresh").onclick=refresh
async function control(action){
  if(dirty||!result?.session||busy)return
  if(action==="run"&&!confirm("Start physical motion? Confirm the workspace is clear and the local stop is available."))return
  await task("Checking rig…",async()=>{
    $("run").disabled=true
    $("setup").inert=true
    $("running").hidden=false
    $("phase").textContent="Connecting"
    const timer=setInterval(async()=>{
      try{$("phase").textContent=(await api("poll")).phase}catch{}
    },400)
    try{
      const r=await api(action,{confirm:action==="run"})
      $("report").textContent=[r.status,r.error,r.video,r.loads?"Final kgf "+r.loads.map(v=>v[0].toFixed(2)).join(", "):"",r.session].filter(Boolean).join(" · ")
      $("run").disabled=r.status!=="checked"
    }finally{
      clearInterval(timer)
      $("setup").inert=false
      $("running").hidden=true
      if(action==="run"){
        $("hardware").hidden=true
        state=null
        $("report").textContent+=" · Check the arm and refresh before planning again."
      }
    }
  })
}
$("align").onclick=()=>control("clips")
$("check").onclick=()=>control("check")
$("run").onclick=()=>control("run")
let stopPending=false
for(const id of ["stop","release"])$(id).onclick=async()=>{
  if(id==="stop")stopPending=true
  try{await api(id);$("phase").textContent=id+" requested"}
  catch{status("error","Request not confirmed. Use the local stop.")}
}
// Only the cylinder editor persists. Never restore a tracked snapshot or a job.
const defaults={center:[37,-55,-137],yaw:-151.5,elevation:31.3,radius:20,length:180,pair:29.5,tip:8,roll:0}
let custom=false, measured=null, useMeasured=false, updating=false, pending=null, version=0
let beforeExample=null,fallbackReason=""
const storeKey="grasp-planner.custom.v1"
let saved:{on?:boolean,values?:ReturnType<typeof fromSnapshot>}={}
try{saved=JSON.parse(localStorage.getItem(storeKey))||{}}catch{}
function remember(values=saved.values){
  saved={on:custom&&!fallbackReason,values}
  try{localStorage.setItem(storeKey,JSON.stringify(saved))}catch{}
}
function fromSnapshot(s){
  const [x,y,z]=s.geom.axis, yaw=Math.atan2(y,x)
  const tangent=V(-Math.sin(yaw),Math.cos(yaw),0)
  const radial=s.markers?V(...s.markers[1]).sub(V(...s.markers[2])):tangent
  const roll=Math.atan2(radial.dot(V(x,y,z).cross(tangent)),radial.dot(tangent))
  return {center:s.geom.center_mm,yaw:yaw*180/Math.PI,
    elevation:Math.atan2(z,Math.hypot(x,y))*180/Math.PI,roll:roll*180/Math.PI,
    length:s.length,radius:s.radius,pair:s.side==null?30:s.side+s.length/2,tip:s.tip??8}
}
const controls:Record<string,{slider:HTMLInputElement,number:HTMLInputElement}>={}
function addFields(container,fields){
  const group=document.createElement("div")
  group.className="fields"
  for(const [key,name,min,max] of fields){
    const label=document.createElement("label")
    const number=document.createElement("input"),slider=document.createElement("input")
    number.type="number"
    slider.type="range"
    number.id="custom-"+key
    label.htmlFor=number.id
    label.textContent=name
    slider.setAttribute("aria-label",name+" slider")
    for(const el of [number,slider]){
      Object.assign(el,{min,max,step:"0.1"})
      el.oninput=()=>{
        if(el===slider)number.value=slider.value
        else if(number.value && number.validity.valid)slider.value=number.value
        changeScene()
      }
    }
    number.required=true
    const field=document.createElement("div")
    label.append(number)
    field.append(label,slider)
    group.append(field)
    controls[key]={number,slider}
  }
  $(container).append(group)
}
addFields("poseFields",[["x","X · mm",-500,500],["y","Y · mm",-500,500],["z","Z · mm",-500,500]])
addFields("poseFields",[["yaw","Azimuth · °",-180,180],["elevation","Elevation · °",-79,90]])
addFields("poseFields",[["radius","Radius · mm",5,80],["length","Length · mm",60,500]])
addFields("markerFields",[["pair","Pair from mount · mm",0,468],["tip","Tip offset · mm",0,25]])
addFields("markerFields",[["roll","Marker roll · °",-180,180]])

function setControls(values){
  const [x,y,z]=values.center
  for(const [key,{slider,number}] of Object.entries(controls)){
    if(key==="pair")slider.max=number.max="468"
    slider.value=String(Math.round(({...values,x,y,z})[key]*10)/10)
    number.value=slider.value
  }
  changeScene(!!beforeExample)
}
function changeScene(temporary=false){
  tab("cylinder")
  const revision=++version
  pending=null
  clearPlans()
  status("error","")
  const {length,pair}=controls
  if(length.number.validity.valid){
    const max=+(+length.number.value-32).toFixed(1)
    if(max<+pair.number.max && +pair.number.value>max)pair.number.value=String(max)
    pair.slider.max=pair.number.max=String(max)
  }
  const fields:Record<string,number>={}
  for(const [key,{number}] of Object.entries(controls)){
    if(!number.validity.valid){
      state=null
      $("usable").textContent=""
      status("error",number.labels[0].textContent+" · Enter "+number.min+" to "+number.max+".")
      lock(false)
      return
    }
    fields[key]=+number.value
  }
  const {x,y,z,...rest}=fields
  const values={...rest,center:[x,y,z]}
  pending={values,revision,temporary}
  if(!updating)updateScene()
}
async function updateScene(){
  updating=true
  lock(false)
  while(pending){
    const {values,revision,temporary}=pending
    pending=null
    try{
      const snapshot=await api("custom",{values})
      if(revision!==version)continue
      const keepView=!!state?.custom
      state=snapshot
      model.visible=true
      describe(state,keepView)
      $("usable").textContent=+(values.length-values.pair-30).toFixed(1)+" mm usable"
      $("ringKey").textContent="Goal"
      if(!temporary)remember(values)
    }catch(err){
      if(revision===version){state=null;status("error",errorMessage(err))}
    }
  }
  updating=false
  lock(false)
}
function switchSource(on,example=null,reason=""){
  fallbackReason=reason
  const url=new URL(location.href)
  url.searchParams.delete("upright")
  if(on&&!reason)url.searchParams.set("custom","")
  else url.searchParams.delete("custom")
  history.replaceState(null,"",url)
  $("experiment").hidden=!hasLab||on
  custom=on
  $("refresh").title=on?"Retry mocap":"Refresh mocap"
  $("refresh").ariaLabel=$("refresh").title
  beforeExample=null
  clearPlans()
  state=null
  model.visible=false
  draw()
  document.body.classList.remove("live")
  $("custom").setAttribute("aria-checked",on)
  $("custom").title=reason?"Mocap unavailable. Refresh to retry.":on?"Reconnect to mocap":"Use a custom cylinder"
  $("cylinderPanel").hidden=$("cylinderTab").hidden=!on
  $("batch").hidden=$("diagram").hidden=$("setup").hidden=true
  $("material").hidden=$("fitWarning").hidden=true
  $("editor").hidden=!on
  $("facts").replaceChildren()
  $("report").textContent=""
  $("dimensions").textContent=""
  $("name").textContent=on?"Custom cylinder":"Motion capture"
  $("mode").textContent=on?"Simulation":"Mocap"
  $("restore").textContent=measured?"Use last mocap":"Reset"
  tab(on?"cylinder":"plans")
  status("error","")
  status("waiting",on?"":"Refresh to read the cylinder from mocap.")
  lock(false)
  remember()
  if(on){
    const values=useMeasured?measured:saved.values||defaults
    if(example){
      beforeExample=values
      $("restore").textContent="Restore"
    }
    setControls(example||values)
    useMeasured=false
  }
}
$("restore").onclick=()=>{
  const original=beforeExample||measured||defaults
  beforeExample=null
  $("restore").textContent=measured?"Use last mocap":"Reset"
  setControls(original)
}
const consoleMode=await api("info")
const waypoints=waypointEditor(consoleMode.waypoint_limits,{
  changed:edit,
  draw,scene,orbit,
  geometry:()=>api("plan",{planner:"pathway",algorithm:"waypoints",geometric_preview:true,
    goals:[currentGoal()]}),
  rest:()=>{
    let z=0
    return state.rest??state.lengths.map(length=>[0,0,z-=length])
  },
  ready:()=>!busy&&!updating,
  endpoints:async()=>{
    lock(true)
    pause()
    try{
      return await withProgress("plan",{planner:"pathway",algorithm:"waypoints",waypoint_goal:true})
    }finally{lock(false)}
  },
  display:xyz=>{
    pause()
    setPose(xyz)
  },
  frame:()=>{
    if(!trial?.profile||!trial.frames?.length||trial.profile_edited||trial.trackingFrames)return
    const t=+$("time").value
    if(t*60>trial.release)return
    const {ticks,values}=trial.profile
    const j=Math.max(1,ticks.findIndex(x=>x>=t*60))
    const u=(t*60-ticks[j-1])/(ticks[j]-ticks[j-1])
    const motor=values[j].map((x,k)=>values[j-1][k]*(1-u)+x*u)
    return {xyz:trial.frames[Math.floor(t*20)],motor}
  },
  preview:async(points,final)=>{
    if(busy)throw Error("Wait for the current simulation.")
    lock(true)
    pause()
    try{
      return await withProgress("plan",{planner:"pathway",algorithm:"waypoints",preview_waypoint:true,
        waypoints:points,final,rounds:1,speed:+$("speed").value})
    }finally{lock(false)}
  }
})
const algorithms:Record<string,string>=consoleMode.algorithms??{}
for(const [id,label] of Object.entries(algorithms))algorithm.add(new Option(label,id))
hasLab=!!consoleMode.point
document.body.classList.toggle("lab",hasLab)
$("experiment").hidden=!hasLab
let videoIds=consoleMode.cameras
const sideName=s=>({top:"Top",bottom:"Bottom",left:"Left",right:"Right"})[s]||"Attempt"
function restoreWorkspace(panel:Panel,recall?:string){
  task("Restoring the digital twin…",async()=>{
    await api("disarm")
    const prev=previewSession
    pointPanel(false)
    resetRig()
    state=prev.scene
    if(state){
      model.visible=true
      describe(state)
      if(prev.data){
        showPlans(prev.data)
        if(prev.index>0)select(prev.index)
        if(prev.replay!=="nominal"&&trial.comparison)showReplay(prev.replay)
        seek(prev.time)
        restart=prev.restart
      }
      setGoal(prev.goal)
      $("speed").value=prev.speed
      if(prev.dirty)edit()
      if(prev.scene.moved)status("error","Saved simulation · The cylinder moved. Refresh to plan at the measured position.")
    }else{
      model.visible=false
      $("mode").textContent="Simulation"
      $("name").textContent="Refresh to read mocap"
      draw()
    }
    tab(panel)
    previewSession=null
    if(recall)await openSavedRun(recall)
  })
}
$("experiment").onclick=()=>enterExperiment(false)
$("deploy").onclick=()=>enterExperiment(true)
function enterExperiment(deploy){
  if(busy||custom||experimentOpen||!hasLab)return
  if(deploy&&(!trial||dirty||state.moved||(trial.nominal&&!trial.verified)))return
  if(deploy&&+$("speed").value<.25){
    status("error","10% is simulation only. Choose 25% or higher and replan before deploying.")
    return
  }
  previewSession={scene:state,data:result,index:result?.trials.indexOf(trial),goal:currentGoal(),
                  time:+$("time").value,speed:$("speed").value,dirty,restart,replay}
  tab("experiment")
  pointPanel(true)
  $("pointSpeed").value=String(Math.max(.25,+previewSession.speed))
  $("pointSpeed").disabled=!!(deploy&&trial?.path_kgf)
  if(deploy)deploySelected()
  else liveRefresh()
}
function pointPanel(on){
  experimentOpen=on
  $("compare").disabled=!on&&!previewSession?.data
  $("experiment").setAttribute("aria-pressed",on)
  document.body.classList.remove("review")
  document.body.classList.toggle("point",on)
  document.body.classList.toggle("live",on)
  $("pointPanel").hidden=!on
  $("tipSetup").hidden=params.has("recording")||params.has("profile")
  $("ringKey").textContent=on?"Measured tip":"Goal"
  document.querySelector(".legend span").textContent=on?"Twin":"Arm"
  $("ringKey").hidden=false
  $("refresh").onclick=on?liveRefresh:refresh
  $("confirmRig").hidden=true
  $("returnLive").hidden=true
  if(on){
    $("mode").textContent="Physical rig"
    updateVideo()
    listRuns(consoleMode.recordings)
    $("editor").hidden=$("setup").hidden=true
  }
}
const tipSource=$("tipSource") as HTMLSelectElement
function showTip(snapshot){
  const label=snapshot.tip_source==="rigid"?"Rigid body · arm_tip":"Single marker"
  const others=snapshot.tracked.filter(name=>/^arm[-_]/.test(name)&&name!=="arm_tip")
  $("tipReading").textContent=[label,...others].join(" · ")+
    (snapshot.tip_source==="rigid"?" — Align the pivot with the original marker center.":"")
}
function detectTip(){
  $("confirmRig").hidden=true
  if(!result?.session)return liveRefresh()
  return task("Detecting tip…",async()=>{
    $("tipReading").textContent="Checking…"
    try{showTip(await api("tip-source",{tip_source:tipSource.value}))}
    catch(err){$("tipReading").textContent="Tip unavailable · Check markers and retry";throw err}
  })
}
tipSource.onchange=$("detectTip").onclick=detectTip
const streamButtons=$("recordOptions").querySelectorAll<HTMLButtonElement>("[data-stream]")
function recordingOptions(){
  return Object.fromEntries(Array.from(streamButtons,b=>[b.dataset.stream!,b.getAttribute("aria-checked")==="true"]))
}
streamButtons.forEach(button=>{
  button.disabled=!consoleMode.recording_options
  button.onclick=()=>{
    const on=button.getAttribute("aria-checked")!=="true"
    button.setAttribute("aria-checked",String(on))
    button.querySelector("b")!.textContent=on?"On":"Off"
    $("confirmRig").hidden=true
  }
})
if(!consoleMode.recording_options){
  $("recordOptions").querySelector("small")!.textContent="Restart the planner to change sensor recording."
}
function updateVideo(){
  $("videoSwitch").setAttribute("aria-checked",String(videoIds.length>0))
  $("videoState").textContent=videoIds.length?"On":"Off"
  $("devices").textContent=videoIds.join(" · ")
}
$("videoSwitch").onclick=()=>task("Updating video…",async()=>{
  $("startRig").disabled=true
  $("confirmRig").hidden=true
  status("rigStatus","")
  try{videoIds=(await api("video",{enabled:!videoIds.length})).cameras}
  catch(err){videoIds=[];throw err}
  finally{updateVideo();$("startRig").disabled=!result?.session}
})
function listRuns(entries,current=""){
  consoleMode.recordings=entries
  $("past").hidden=!entries.length
  $("returnLive").hidden=!current
  $("history").replaceChildren(...entries.map(row=>{
    const li=document.createElement("li"),b=document.createElement("a"),time=document.createElement("time")
    b.href="/?recording="+encodeURIComponent(row.id)
    b.target="_blank"
    b.rel="noopener"
    b.textContent=sideName(row.side)+" · "+row.status
    if(row.bytes)b.textContent+=" · "+formatBytes(row.bytes.total)
    const date=new Date(row.wall_ms)
    time.dateTime=date.toISOString()
    time.textContent=date.toLocaleString([],{month:"short",day:"numeric",hour:"2-digit",minute:"2-digit",second:"2-digit"})
    b.append(time)
    b.title="Open recording in a new tab · "+row.id
    if(row.id===current)b.setAttribute("aria-current","true")
    li.append(b)
    if(row.commands>=30){
      const repeat=document.createElement("button")
      repeat.textContent="Adapt & repeat"
      repeat.onclick=()=>adaptRound(row.id)
      li.append(repeat)
    }
    return li
  }))
}
function pidReady(){
  if(consoleMode.point_protocol==="grab-cylinder/point-pid-1")return true
  status("error","Restart the planner with the force PID update before deploying.")
  return false
}
function adaptRound(parent){
  if(!pidReady())return
  return task("Reading the current rest for the next round…",async()=>{
    await readLive()
    const view=await withProgress("adapt",{parent})
    showTrial(view)
    $("routes").hidden=true
    $("name").textContent="Round "+trial.repetition+" · Force PID"
    $("editForces").disabled=$("startRig").disabled=false
    openForces()
    $("startRig").textContent="Start round "+trial.repetition
  })
}
function resetRig(){
  if(!params.has("recording"))$("routes").hidden=false
  clearPlans()
  document.body.classList.remove("review")
  $("startRig").textContent="Start motion"
  $("editForces").disabled=$("startRig").disabled=true
  $("comparison").hidden=$("confirmRig").hidden=true
  status("rigStatus","")
  status("routeNote","")
}
function measuredScene(s){
  state=s
  model.visible=true
  $("ringKey").hidden=false
  $("name").textContent=s.cylinder
  $("dimensions").textContent="Ø"+s.radius*2+" × "+s.length+" mm"
  $("diagram").hidden=$("material").hidden=$("fitWarning").hidden=true
  build()
  if(s.rest)setPose(s.rest)
  else links.forEach(link=>link.visible=false)
  mesh(new T.SphereGeometry(4),0xba2367,model,true).position.fromArray(s.geom.markers_mm.arm_tip)
  draw()
}
async function readLive(){
  resetRig()
  state=null
  model.visible=false
  draw()
  document.body.classList.add("live")
  $("mode").textContent="Physical rig"
  $("name").textContent="Live setup"
  $("dimensions").textContent=""
  listRuns(consoleMode.recordings)
  $("tipReading").textContent=""
  const snapshot=await api("refresh",{tip_source:tipSource.value})
  showTip(snapshot)
  measuredScene(snapshot)
  const previous=previewSession.scene
  if(previous){
    const old=previous.geom
    previous.moved=center.distanceTo(V(...old.center_mm))>3||
      axis.angleTo(V(...old.axis))>3*Math.PI/180
  }
  if(state.fit_error)throw Error(state.fit_error)
  if(previous?.moved)status("routeNote","Placement changed. Refresh before using a previous plan.")
}
function liveRefresh(){return task("Reading base, R20 and tip…",readLive)}
$("returnLive").onclick=liveRefresh
function addTrack(path,color){
  const vertices=[]
  for(let i=1;i<path.length;i++)if(path[i]&&path[i-1])vertices.push(V(...path[i-1]),V(...path[i]))
  const line=new T.LineSegments(new T.BufferGeometry().setFromPoints(vertices),
    new T.LineBasicMaterial({color,transparent:true,opacity:.78}))
  model.add(line)
  const dot=mesh(new T.SphereGeometry(4.4),color,model,true)
  return i=>{dot.visible=!!path[i];if(path[i])dot.position.fromArray(path[i])}
}
function showTrial(data){
  result=data
  trial=result.trials[0]
  build(true)
  const planTip=addTrack(trial.planned,0x214c83)
  const actual=trial.measured&&addTrack(trial.measured,0xba2367)
  const stopped=data.recording&&data.recording.status!=="complete"
  const last=trial.measured?.findLastIndex(Boolean)??-1
  // Keep the whole prediction scrubbable, but stop playback at the last paired frame.
  if(stopped&&last>=0)trial.playUntil=last/20
  $("ringKey").hidden=!actual
  trial.showTip=i=>{
    planTip(i)
    actual?.(i)
    if(actual)$("tipDelta").textContent=trial.measured[i]
      ?"Tip error "+V(...trial.measured[i]).distanceTo(V(...trial.planned[i])).toFixed(1)+" mm"
      :i>last?"Prediction only · No further measurements":"Tracking gap"
  }
  const p=trial.prediction,side=sideName(trial.approach)
  $("name").textContent=side+(stopped?" · Interrupted":data.recording?" · Recorded":" · Prediction")
  $("timeline").hidden=false
  $("time").max=String((trial.stop-trial.start)/60)
  setPhases()
  // Raw mocap can end between display frames. Open on a paired tip, never in the gap.
  let frame=Math.max(0,last)
  if(stopped&&last>=0&&data.recording.closest_sample!=null){
    const sample=data.recording.closest_sample
    trial.measured.forEach((point,i)=>{
      if(point&&Math.abs(i*3+.75-sample)<Math.abs(frame*3+.75-sample))frame=i
    })
  }
  seek(stopped?frame/20:(trial.hold-trial.start)/60+.5)
  restart=true
  if(!data.recording){
    status("routeNote","")
    return
  }
  const height=p.first_contact_height_mm
  const fit=p.contact_station_mm==null?"":" · Position "+signed(p.contact_station_mm)+" mm · Entry "+Math.round(p.first_tangent_deg)+"°"
  const gap=p.marker_spacing_mm==null?"":" · Closest markers "+p.marker_spacing_mm.toFixed(1)+" mm"
  const outcome=p.wrapped?"Wrap":p.min_links===0?"No sustained hold":"Partial attempt"
  const entry=p.first_contact_lateral_mm!=null?"First contact from "+trial.approach:
    height==null?"No loaded contact":("First contact "+Math.abs(height).toFixed(1)+" mm "+(height>0?"above":"below")+" axis")
  status("routeNote","VFP prediction · "+entry+
    fit+" · "+outcome+" · "+data.peak.toFixed(2)+" kgf target"+gap)
  if(p.guard_mm?.["tip band"]<=0){
    $("routeNote").textContent+=" · Near free end · "+p.guard_mm["tip marker"].toFixed(1)+" mm predicted clearance to padded marker mount"
  }
}
function formatBytes(bytes:number){
  const units=["B","kB","MB","GB","TB"]
  let unit=0
  while(bytes>=1000&&unit<units.length-1){bytes/=1000;unit++}
  return bytes.toLocaleString(undefined,{maximumFractionDigits:2})+" "+units[unit]
}
async function openRun(id){
  resetRig()
  $("tipReading").textContent="Detect the tip for the next run."
  const data=await api("recording",{id})
  measuredScene(data.scene)
  showTrial(data)
  document.body.classList.add("review")
  listRuns(consoleMode.recordings,id)
  const a=data.recording
  $("comparison").hidden=false
  $("mode").textContent="Replay"
  $("pointStats").textContent=a.rms_mm==null?"No paired samples":
    "Hold mean "+(a.hold_mm==null?"unavailable":a.hold_mm.toFixed(1)+" mm")+" · Motion RMS "+a.rms_mm.toFixed(1)+" mm"
  if(a.peak!=null)$("pointStats").textContent+=" · Peak "+a.peak.toFixed(2)+" kgf"
  if(a.marker_spacing_mm!=null)$("pointStats").textContent+=" · Closest markers "+a.marker_spacing_mm.toFixed(1)+" mm"
  if(!trial.measured)$("tipDelta").textContent=a.status
  const timing=a.command_seconds==null?"":a.command_seconds.toFixed(2)+" s elapsed · "+a.plan_seconds.toFixed(2)+" s into plan"
  const counts=a.matched==null?"":a.matched+" / "+a.commands+" commands paired with mocap"
  const sizes=consoleMode.recordings.find(row=>row.id===id)?.bytes
  const streams=sizes&&[["mocap","Mocap"],["controls","Tendons"],["auxiliary","Auxiliary"]]
    .filter(([key])=>sizes[key]!=null).map(([key,label])=>label+" "+formatBytes(sizes[key])).join(" · ")
  $("runDetails").textContent=[a.status,timing,counts,
    sizes&&"Local folder · "+formatBytes(sizes.total)+(a.cameras.length?" (excludes XRKineScope video)":""),
    streams,a.error&&"Controller log · "+a.error,
    a.record?.mocap===false?"Mocap off":a.valid+" / "+a.frames+" mocap frames",
    a.record?.controls===false&&"Tendon recording off",a.record?.auxiliary===false&&"Auxiliary recording off",
    a.cameras.join(", ")||"No video",a.path].filter(Boolean).join("\n")
}
function deploySelected(retune=false){
  if(!pidReady())return
  return task("Reading the arm and checking the selected motion…",async()=>{
    const {data,index,scene}=previewSession
    const speed=+$("pointSpeed").value
    if(retune&&data.trials[index].verified){
      resetRig()
      status("waiting","Rechecking the selected plan at the new speed…")
      await refineRow(data,index,scene.revision,speed)
      previewSession.speed=String(speed)
    }
    let view
    try{
      await readLive()
      view=await withProgress("deploy",{plan_id:data.plan_id,index,preview_revision:scene.revision,
        direct:!data.trials[index].verified,verified:data.trials[index].verified,speed})
      previewSession.speed=String(speed)
    }catch(err){
      delete data.trials[index].verified
      throw err
    }
    showTrial(view)
    $("name").textContent="Plan "+(index+1)+" · Forward · Force PID"
    $("editForces").disabled=$("startRig").disabled=false
    $("startRig").textContent="Start plan "+(index+1)
  })
}
$("pointSpeed").onchange=()=>{if(result?.session)deploySelected(true)}
const params=new URLSearchParams(location.search)
const profileEditor=(consoleMode.profiles||params.has("profile"))?(await import("./actuation")).profileEditor:null
const forces=profileEditor?.(orbit,{pause,seek,apply:values=>task("Checking revised forces in the twin…",async()=>{
  pause()
  const time=+$("time").value
  const view=await api(params.has("profile")?"edit-demo":"edit-profile",{values})
  view.profile.measured=result.profile.measured
  showTrial(view)
  forces.open(view.profile)
  seek(time)
  $("forceStatus").textContent="Simulation updated · "+view.duration.toFixed(1)+" s"
})})
function openForces(){
  if(!forces||!result?.profile){
    status("error","Restart the planner to enable profile editing.")
    return
  }
  pause()
  $("confirmRig").hidden=true
  $("startRig").disabled=true
  document.body.classList.add("profiling")
  $("mode").textContent=params.has("profile")?"Simulation only":"Twin preview"
  $("closeForces").hidden=params.has("profile")
  forces.open(result.profile)
  resize()
}
$("editForces").onclick=openForces
$("closeForces").onclick=()=>{
  pause()
  document.body.classList.remove("profiling")
  $("mode").textContent="Physical rig"
  $("forcePanel").hidden=true
  $("startRig").disabled=false
  status("error","")
  resize()
}
async function operate(){
  if(!result?.session||busy||!$("forcePanel").hidden||params.has("profile"))return
  await task("",async()=>{
    pause()
    stopPending=false
    $("startRig").disabled=true
    $("confirmRig").hidden=true
    $("running").hidden=false
    $("release").hidden=true
    $("timeline").inert=true
    $("phase").textContent="Checking equipment"
    let moving=false
    const timer=setInterval(async()=>{
      try{
        const progress=await api("poll")
        if($("running").hidden)return
        $("phase").textContent=progress.phase
        if(moving&&progress.elapsed!=null)seek(progress.elapsed)
      }catch{} // The main request reports connection errors.
    },350)
    let report
    try{
      const options={cameras:videoIds,record:recordingOptions()}
      const check=await api("check",{...options,tip_source:tipSource.value})
      if(stopPending||check.status!=="checked"){
        listRuns(check.recordings)
        throw Error(stopPending?"Stopped before motion.":check.error||"Equipment check failed.")
      }
      moving=true
      $("release").hidden=false
      $("phase").textContent="Preflight"
      seek(0)
      $("name").textContent="Twin · Predicted motion"
      report=await api("run",{confirm:true,...options,tip_source:tipSource.value})
    }finally{
      clearInterval(timer)
      $("running").hidden=true
      $("release").hidden=false
      $("timeline").inert=false
      if(moving){
        for(const row of previewSession?.data?.trials||[])delete row.verified
        $("editForces").disabled=true
        result=null
      }else $("startRig").disabled=false
    }
    listRuns(report.recordings)
    if(report.recordings.some(r=>r.id===report.session))await openRun(report.session)
    status("rigStatus",[report.status,report.error,report.video,
      report.loads?"kgf "+report.loads.map(row=>row[0].toFixed(2)).join(", "):""].filter(Boolean).join(" · "))
  })
}
$("startRig").onclick=()=>{$("confirmRig").hidden=false;$("cancelRig").focus()}
$("cancelRig").onclick=()=>{$("confirmRig").hidden=true}
$("acceptRig").onclick=()=>operate()
$("custom").onclick=()=>{
  switchSource(!custom)
  if(!custom)refresh()
}
let checkMachinesOnRefresh=false
if(params.has("profile")){
  pointPanel(true)
  await task("Opening simulated actuation profile…",async()=>{
    const data=await api("profile-demo",{id:params.get("profile")})
    measuredScene(data.scene)
    showTrial(data)
    openForces()
  })
}else if(params.has("recording")){
  const id=params.get("recording")
  pointPanel(true)
  for(const key of ["tabs","custom","refresh","twin","routes","operate","videoSwitch","devices","history"])$(key).hidden=true
  document.querySelector("h1").textContent="Recording"
  $("mode").textContent="Replay"
  $("pointPanel").setAttribute("aria-label","Recording data")
  $("pointPanel").querySelector("h2").textContent="Twin prediction"
  $("past").querySelector("h2").textContent="Measured data"
  await task("Loading recording…",async()=>{
    const row=consoleMode.recordings.find(r=>r.id===id)
    if(!row)throw Error("Recording unavailable.")
    document.title=sideName(row.side)+" · "+new Date(row.wall_ms).toLocaleString()+" · SpiRob"
    await openRun(id)
    $("returnLive").hidden=true
    $("comparison").querySelector("details").open=true
  })
}else{
  $("custom").disabled=$("refresh").disabled=true
  setupMachines()
  if(params.has("guided_cem")&&algorithms.guided_cem)algorithm.value="guided_cem"
  if(params.has("custom")){
    if(params.has("guided")||params.has("guided_cem")){
      if(algorithm.value!=="guided_cem")algorithm.value="waypoints"
      switchSource(true,{...defaults,center:[0,-56,-110],elevation:90})
      tab("goal")
    }else switchSource(true,params.has("upright")?{...defaults,center:[0,90,-140],elevation:90}:null)
  }
  else if(saved.on&&!hasLab)switchSource(true)
  else {
    checkMachinesOnRefresh=true
    refresh()
  }
}
