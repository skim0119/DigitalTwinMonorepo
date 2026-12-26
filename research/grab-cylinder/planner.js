import * as T from "three"
import {OrbitControls} from "/orbit.js"

const $ = id => document.getElementById(id)
const V = (...coords) => new T.Vector3(...coords)
const buttons = id => [...$(id).querySelectorAll("button")]
const signed = n => (n > 0 ? "+" : "") + Math.round(n)
const status = (id, msg) => {
  $(id).textContent = msg
  $(id).hidden = !msg
}
let state, result, trial, sign = 1, goals = [], playing = false, dirty = false, busy = false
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
  model.traverse(o=>{o.geometry?.dispose(); o.material?.dispose()})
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
    mesh(new T.SphereGeometry(6,24,16),0x667482).position.set(...point)
  }
  const mount=rod(24,24,6,0x334961)
  mount.rotation.x=Math.PI/2
  mount.position.z=3
  for(let i=0;i<6;i++){
    const a=i*Math.PI/3
    mesh(new T.SphereGeometry(1.8),0xc6d1de).position.set(21*Math.cos(a),21*Math.sin(a),6)
  }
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
  let half=Math.max(172,155*h/w)
  if(state?.custom){
    const extent=Math.max(orbit.target.length(),orbit.target.distanceTo(V(0,0,-258)),
      orbit.target.distanceTo(center)+Math.hypot(state.length/2+state.tip,state.radius+7))
    half=Math.max(half,(extent+26)*Math.max(1,h/w))
  }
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
  const x=80+142*z/state.length
  $("point").setAttribute("cx",x)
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
  buttons("directions").forEach(b=>b.setAttribute("aria-pressed",+b.dataset.sign===d))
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
function seek(t){
  restart=false
  if(!trial)return
  const length=(trial.stop-trial.start)/60
  t=Math.min(t,length)
  $("time").value=t
  $("clock").textContent=t.toFixed(1)+" / "+length.toFixed(1)+" s"
  const active = t<(trial.hold-trial.start)/60 ? 0 : t<(trial.release-trial.start)/60 ? 1 : 2
  buttons("phases").forEach((b,i)=>b.classList.toggle("current",i===active))
  const frames=trial.comparison?.[replay]?.frames||trial.frames
  setPose(frames[Math.min(frames.length-1,Math.floor(t*20))])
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
  const start=performance.now()-1000*(restart || +$("time").value>=+$("time").max ? 0 : +$("time").value)
  function tick(now){
    if(!playing)return
    const t=(now-start)/1000
    seek(t)
    if(t>=+$("time").max)pause()
    else requestAnimationFrame(tick)
  }
  requestAnimationFrame(tick)
}
$("time").oninput=e=>{pause();seek(+e.target.value)}
function currentGoal(){return [sign,+$("position").value,+$("angle").value]}
function tab(adjust,cylinder=false){
  document.body.classList.toggle("adjust",adjust)
  document.body.classList.toggle("cylinderEdit",cylinder)
  $("cylinderTab").setAttribute("aria-pressed",cylinder)
  $("adjust").setAttribute("aria-pressed",adjust)
  $("compare").setAttribute("aria-pressed",!adjust&&!cylinder)
}
$("cylinderTab").onclick=()=>{pause();tab(false,true)}
$("adjust").onclick=()=>tab(true)
$("compare").onclick=()=>tab(false)
function setGoal([d,z,a]){
  sign=d
  $("position").value=z
  $("angle").value=a
  updateGoal()
}
function line(values,heading=false){
  const el=document.createElement(heading?"div":"button")
  el.className=heading?"line head":"line"
  for(const val of values){
    const span=document.createElement("span")
    span.textContent=val
    el.append(span)
  }
  $("list").append(el)
  return el
}
function sensitivity(p){
  return Object.entries(p.friction_check||{})
    .filter(([,issues])=>issues.length)
    .map(([delta,issues])=>"Friction "+delta+" · "+issues.join(", ")+".").join(" ")
}
function modelComparison(p){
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
function showPlans(data){
  tab(false)
  result=data
  $("list").replaceChildren()
  $("list").classList.toggle("alternatives",!data.session)
  line(["Plan",...(!data.session?["Side"]:[]),"Position","Angle","Wrap","Result"],true)
  data.trials.forEach((t,i)=>{
    const p=t.prediction
    const turn=p.turn??p.min_turn_deg*t.goal[0]
    const side=p.angle_deg==null?0:p.winding??Math.sign(turn)
    const label=p.angle_deg==null?"No span":p.success?"Matched":p.wrapped?"Wrap":"Partial"
    const row=line([(i+1)+" · "+(side<0?"CW":side>0?"CCW":"—"),
      ...(!data.session?[p.side||"—"]:[]),
      p.axial_mm==null?"—":signed(p.axial_mm)+" mm",p.angle_deg==null?"—":Math.round(p.angle_deg)+"°",
      Math.round(Math.abs(turn))+"°",label+(sensitivity(p)?" ⚠":"")])
    if(p.via_tip){
      const route=document.createElement("small")
      route.textContent="Via tip"
      row.firstChild.append(document.createElement("br"),route)
    }
    if(sensitivity(p))row.title=sensitivity(p)
    if(!p.wrapped)row.lastChild.className="miss"
    row.onclick=()=>select(i)
  })
  $("timeline").hidden=false
  $("hardware").hidden=!data.session
  $("run").disabled=true
  $("save").disabled=false
  if(data.session){
    $("summary").textContent=data.duration.toFixed(1)+" s plus settling · "+data.peak.toFixed(2)+" kgf peak · "+Math.round(data.speed*100)+"% speed"
    $("clips").hidden=!state.clips
  }
  select(0)
}
function select(i){
  pause()
  trial=result.trials[i]
  replay="nominal"
  $("feedback").hidden=!result.plan_id||state.live
  $("tracking").hidden=!trial.comparison
  if(trial.comparison)showReplay("nominal")
  const p=trial.prediction
  const transfer=modelComparison(p)
  const gap=p.gap_max_mm==null?"":"Max gap "+p.gap_max_mm.toFixed(1)+" mm"
  status("transfer",transfer?gap+" · Same targets with "+transfer:gap)
  buttons("list").forEach((b,k)=>b.setAttribute("aria-pressed",i===k))
  $("time").max=(trial.stop-trial.start)/60
  const bounds=[trial.start,trial.hold,trial.release,trial.stop]
  buttons("phases").forEach((b,j)=>{
    b.style.width=(bounds[j+1]-bounds[j])/(trial.stop-trial.start)*100+"%"
    b.onclick=()=>{pause();seek((bounds[j]-trial.start)/60)}
  })
  const g=trial.goal||[p.winding,p.axial_mm??0,p.angle_deg??90]
  setGoal(g)
  dirty=false
  if(result.session){
    const indices=goals.flatMap((g,k)=>!+$("group").value||g[0]===+$("group").value?[k]:[])
    editing=indices[i%indices.length];renderQueue()
  }
  else if(state.live){goals[editing]=currentGoal();renderQueue()}
  $("prediction").textContent=p.angle_deg==null?"No loaded span":`Plan ${i+1} · Predicted ${signed(p.axial_mm)} mm at ${Math.round(p.angle_deg)}°`
  $("plans").textContent=result.session?"Batch prediction":result.trials.length+(result.search?" optimized plans":" simulated plans")
  $("ringKey").textContent=trial.goal?"Goal":"Suggested goal"
  if(!result.session)$("speed").value=[...$("speed").options].find(o=>+o.value===result.speed)?.value||"1"
  $("hint").textContent=trial.goal?"The green arrow shows the requested grasp.":"Adjust this suggestion to search for a specific grasp."
  let note=p.via_tip?"Approach past the single-marker tip. ":""
  if(p.active_opening)note+="Active release checked across material fits. "
  note+="Plan "+(i+1)+" held at least "+p.min_links+" loaded links. "
  if(p.side==="Far"||p.side==="Near")note+="The first loaded link from the base held the "+p.side.toLowerCase()+" side. "
  note+=p.wrapped?"Wrap exceeded 180°.":"A wrap needs over 180° and at least 3 loaded links."
  if(trial.goal)note+=" Requested "+(g[0]<0?"CW":"CCW")+", "+signed(g[1])+" mm at "+g[2]+"°."
  if(result.distances && i>0)note+=" Posture differs from plan 1 by "+result.distances[0][i].toFixed(1)+" mm RMS."
  if(p.gap_max_mm!=null)note+=" Max gap measures the largest space between arm and cylinder inside the loaded arc."
  if(p.guard_mm)note+=" Smallest guard margin "+Math.min(...Object.values(p.guard_mm)).toFixed(1)+" mm."
  $("caption").textContent=(sensitivity(p)+" "+note).trim()
  $("source").textContent=result.session?"Planned batch · Tracked rest":(state.custom?"Custom simulation":"Simulation")+" · Nominal rest"+(state.assumed?" · Assumed 8 mm tip offset":"")
  if(result.search)$("source").textContent+=" · "+result.search.global_count+" approaches · "+result.search.candidates+" candidates · "+result.search.elapsed_s.toFixed(1)+" s"
  seek((trial.hold-trial.start)/60+.5)
  restart=true
}
function showReplay(run){
  const c=trial.comparison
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
    button.setAttribute("aria-pressed",key===run)
  })
  $("metrics").textContent="Tracking error · Fixed "+fixed.rms_mm.toFixed(2)+" mm → MPC "+mpc.rms_mm.toFixed(2)+" mm RMS"
  const failed=mpc.decisions.filter(d=>d.no_feasible_forecast).length
  const late=mpc.decisions.filter(d=>d.solve_ms>1000*c.interval_ticks/60).length
  const changes=mpc.decisions.filter(d=>d.changed).length
  const layout=[...$("sensors").options].find(o=>o.value===c.layout)?.textContent
  const notes=["Seed "+c.seed,layout,changes+" of "+mpc.decisions.length+" MPC updates changed targets"]
  if(failed)notes.push(failed+(failed===1?" forecast failed":" forecasts failed")+", prior targets retained")
  if(late)notes.push(late+(late===1?" solve exceeded ":" solves exceeded ")+Math.round(1000*c.interval_ticks/60)+" ms")
  if(tested){
    const p=tested.prediction
    notes.push(p.min_links+" loaded links")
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
$("testMpc").onclick=()=>{
  if(!$("seed").reportValidity())return
  task("Starting tracking test…",async()=>{
    pause()
    const markers=$("sensors").value
    trial.comparison=await withProgress("mpc",{plan_id:result.plan_id,index:result.trials.indexOf(trial),
      seed:+$("seed").value,markers})
    trial.comparison.layout=markers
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
  dirty=true
  updateGoal()
  $("ringKey").textContent="New goal"
  $("hint").textContent="Goal changed. Replan to update the motion."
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
  pause()
  trial=result=null
  $("timeline").hidden=$("hardware").hidden=true
  $("feedback").hidden=true
  $("list").replaceChildren()
  status("transfer","")
  $("caption").textContent=""
  $("source").textContent=""
  $("prediction").textContent=""
  $("save").disabled=true
  $("plans").textContent=state?.live?"Batch prediction":"Simulated alternatives"
}
async function api(path,fields={}){
  const response=await fetch("/"+path,{method:"POST",headers:{"Content-Type":"application/json"},
    body:JSON.stringify({revision:state?.revision,session:result?.session,...fields})})
  const body=await response.json()
  if(!response.ok)throw Error(body.error)
  return body
}
function lock(on){
  busy=on
  $("refresh").disabled=on||custom
  $("custom").disabled=on||updating
  $("material").disabled=on||updating||!state
  $("cylinderPanel").inert=on
  $("feedback").inert=on
  $("save").disabled=on||!result
  $("editor").inert=$("list").inert=$("hardware").inert=on||!state
  $("auto").disabled=$("plan").disabled=$("customSearch").disabled=on||!state||updating
  for(const id of ["customOptimize","optimize","goalOptimize"]){
    $(id).disabled=on||!state||updating
    $(id).hidden=!!state?.live
  }
}
async function task(message,fn){
  if(busy)return
  lock(true)
  status("error","")
  status("waiting",message)
  try{await fn()}
  catch(err){status("error",err.message)}
  finally{lock(false);status("waiting","")}
}
function describe(s,keepView=false){
  const previous=keepView?currentGoal():null
  const fit=$("material").value
  $("material").replaceChildren(...Object.entries(s.fits).map(([id,label])=>new Option(label,id)))
  $("material").hidden=s.live||Object.keys(s.fits).length<2
  if(!s.live && s.fits[fit])$("material").value=fit
  $("fitWarning").hidden=$("material").value!=="profile"
  $("editor").hidden=$("setup").hidden=false
  document.body.classList.toggle("live",s.live)
  $("mode").textContent=s.live?"Physical rig":"Simulation"
  $("name").textContent=s.cylinder
  $("dimensions").textContent="Ø"+s.radius*2+" × "+s.length+" mm"
  $("facts").replaceChildren()
  const facts=[
    ...(s.custom?["Custom placement · No mocap"]:["Snapshot at "+new Date().toLocaleTimeString(),
    "Tracking · "+s.tracked.join(", ")]),
    "Center XYZ · "+s.geom.center_mm.map(v=>v.toFixed(1)).join(", ")+" mm",
    s.live?"Measured start required":"Nominal rest · 0.1 kgf preload",
    s.tip!=null?(s.assumed?"Assumed":"Configured")+" tip offset · "+s.tip+" mm":"",
    "XRKineScope · Not connected to planner"
  ]
  if(s.missing.length)facts.push("Missing for physical planning · "+s.missing.join(", "))
  if(s.side!=null)facts.push("End passes · Single-marker tip only. The two-marker mount is blocked.")
  for(const fact of facts.filter(Boolean)){
    const p=document.createElement("p");p.textContent=fact;$("facts").append(p)
  }
  $("position").min=s.side==null?Math.floor(-s.length/2)+1:Math.floor(s.side+20)+1
  $("position").max=Math.ceil(s.length/2-(s.side==null?0:10))-1
  $("rounds").value=s.rounds
  if(![...$("speed").options].some(o=>+o.value===s.speed))$("speed").add(new Option(Math.round(s.speed*100)+"%",s.speed))
  $("speed").value=[...$("speed").options].find(o=>+o.value===s.speed).value
  $("batch").hidden=!s.live
  $("groupRow").hidden=!s.clips
  $("group").value="0"
  $("plan").textContent=s.live?"Plan batch":"Plan this goal"
  $("report").textContent=s.live?"Physical mode · Check the rig before starting.":simulationNote()
  goals=s.goals.map(g=>[...g])
  editing=0
  build(keepView)
  setGoal(previous || (s.live?goals[0]:[1,0,90]))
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
async function withProgress(path,args){
  let finished=false
  const timer=setInterval(async()=>{
    try{
      const {message}=await api("progress")
      if(message&&!finished)status("waiting",message)
    }catch{} // The main request reports errors.
  },650)
  try{return await api(path,args)}
  finally{finished=true;clearInterval(timer)}
}
async function plan(auto,optimize=false){
  pause()
  $("hardware").hidden=true
  clearPlans()
  status("waiting",auto?"Searching both sides…":"Simulating motion…")
  const data=await (optimize?withProgress:api)("plan",{auto,optimize,fit:$("material").value,goals:auto?[]:state.live?goals:[currentGoal()],
    group:+$("group").value,roi:[...$("roi").querySelectorAll("input")].map(el=>el.value.trim()),
    rounds:state.live?+$("rounds").value:1,speed:+$("speed").value})
  showPlans(data)
}
function refresh(){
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
    state=await api("refresh")
    measured=fromSnapshot(state)
    useMeasured=true
    model.visible=true
    describe(state)
    if(!state.live)await plan(true)
    else status("hint",state.missing.length?"Missing tracking · "+state.missing.join(", "):"Plan the configured batch or find alternatives.")
  })
}
$("auto").onclick=$("customSearch").onclick=()=>task("Searching…",()=>plan(true))
$("optimize").onclick=$("customOptimize").onclick=()=>task("Optimizing…",()=>plan(true,true))
$("goalOptimize").onclick=()=>task("Optimizing…",()=>plan(false,true))
function simulationNote(){
  const warning=$("material").value==="profile"?"L2 fit · Large bends extrapolate beyond calibration. ":""
  return warning+"Nominal rest · "+(state.assumed?"Assumed 8 mm tip offset · ":"")+"Motors disabled"
}
$("material").onchange=()=>{
  clearPlans()
  $("fitWarning").hidden=$("material").value!=="profile"
  build(true)
  updateGoal()
  $("report").textContent=simulationNote()
  $("hint").textContent="Material changed. Search again for this model."
  status("error","")
  status("waiting","")
}
$("plan").onclick=()=>task("Planning…",()=>plan(false))
$("refresh").onclick=refresh
$("save").onclick=()=>{
  const url=URL.createObjectURL(new Blob([JSON.stringify({snapshot:state,plans:result})],{type:"application/json"}))
  const a=document.createElement("a")
  a.href=url;a.download=state.cylinder+"-"+state.revision+".json";a.click()
  setTimeout(()=>URL.revokeObjectURL(url),1000)
}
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
        $("hint").textContent="Check the arm and refresh before planning again."
      }
    }
  })
}
$("align").onclick=()=>control("clips")
$("check").onclick=()=>control("check")
$("run").onclick=()=>control("run")
for(const id of ["stop","release"])$(id).onclick=async()=>{
  try{await api(id);$("phase").textContent=id+" requested"}
  catch{status("error","Request not confirmed. Use the local stop.")}
}
// Only the cylinder editor persists. Never restore a tracked snapshot or a job.
const defaults={center:[37,-55,-137],yaw:-151.5,elevation:31.3,radius:20,length:180,pair:29.5,tip:8,roll:0}
let custom=false, measured=null, useMeasured=false, updating=false, pending=null, version=0
let beforeExample=null
const storeKey="grasp-planner.custom.v1"
let saved={}
try{saved=JSON.parse(localStorage.getItem(storeKey))||{}}catch{}
function remember(values=saved.values){
  saved={on:custom,values}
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
const controls={}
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
    if(key==="pair")slider.max=number.max=468
    slider.value=Math.round(({...values,x,y,z})[key]*10)/10
    number.value=slider.value
  }
  changeScene(!!beforeExample)
}
function changeScene(temporary=false){
  const revision=++version
  pending=null
  clearPlans()
  status("error","")
  const {length,pair}=controls
  if(length.number.validity.valid){
    const max=+(length.number.value-32).toFixed(1)
    if(max<+pair.number.max && +pair.number.value>max)pair.number.value=max
    pair.slider.max=pair.number.max=max
  }
  const fields={}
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
  const {x,y,z,...values}=fields
  values.center=[x,y,z]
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
      $("hint").textContent="Custom placement · Find alternatives or plan this goal."
      $("ringKey").textContent="Goal"
      if(!temporary)remember(values)
    }catch(err){
      if(revision===version){state=null;status("error",err.message)}
    }
  }
  updating=false
  lock(false)
}
function switchSource(on){
  custom=on
  beforeExample=null
  clearPlans()
  state=null
  model.visible=false
  draw()
  document.body.classList.remove("live")
  $("custom").setAttribute("aria-checked",on)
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
  tab(false,on)
  status("error","")
  status("waiting",on?"":"Refresh to read the cylinder from mocap.")
  lock(false)
  remember()
  if(on){
    setControls(useMeasured?measured:saved.values||defaults)
    useMeasured=false
  }
}
$("restore").onclick=()=>{
  const original=beforeExample||measured||defaults
  beforeExample=null
  $("restore").textContent=measured?"Use last mocap":"Reset"
  setControls(original)
}
$("example").onclick=()=>{
  beforeExample??=state?.custom||saved.values||defaults
  $("restore").textContent="Restore"
  setControls({...defaults,center:[63.4,19.5,-72.2],yaw:152,elevation:14})
}
$("custom").onclick=()=>switchSource(!custom)
if(new URLSearchParams(location.search).has("custom")){
  history.replaceState(null,"",location.pathname)
  switchSource(true)
}
else if(saved.on)switchSource(true)
else refresh()
