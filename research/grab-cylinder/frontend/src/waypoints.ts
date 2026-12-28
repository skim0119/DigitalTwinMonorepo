import { $ } from "./dom"
import * as T from "three"
import type { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js"
import { orientTendons, tendonColors, tendonGuide } from "./tendons"
import "./waypoints.css"

type Pose={motor:number[],xyz:number[][],final:boolean,held?:boolean,matched?:boolean,measured?:number[],ideal?:number[][],rms?:number}
type Geometry={xyz:number[][],turn:number,fit:number,overlap:number,outside:number}
type Limits={peak:number,preload:number,count:number}
type Node={parent:number,stage:number,motor:number[],xyz:number[][],error:number,status:string,seconds?:number,generation?:number}
type Projection={points:number[][],variance:number[]}
type Graph={nodes:Node[],views:{xyz:Projection,motor:Projection},continuous?:boolean}
const waypointColors=["#ce4556","#078caa","#aa418a","#b18a00","#5361ce"]
const button=(label:string,action:()=>void)=>{
  const b=document.createElement("button")
  b.textContent=label
  b.onclick=action
  return b
}

export function waypointEditor(limits:Limits, callbacks:{
  scene:T.Scene, orbit:OrbitControls, draw:()=>void, ready:()=>boolean,
  geometry:()=>Promise<Geometry>,rest:()=>number[][],
  endpoints:(id:string)=>Promise<{start:number[][],goal:Pose,cancelled?:boolean}>,
  cancelGrasp:(id:string)=>Promise<unknown>,
  preview:(points:Pose[],final:boolean)=>Promise<{xyz:number[][],clear:boolean,turn:number,elapsed:number}>,
  display:(xyz:number[][])=>void, changed:()=>void,
}){
  let poses:Pose[]=[],selected=-1,revision="",capture:number[][]=null
  let start:number[][], goalKey="", generation=0
  let ideal:number[][], pending=false, fetching=false
  const guides=new T.Group()
  callbacks.scene.add(guides)
  function outline(points:number[][],color:T.ColorRepresentation,radius=2,opacity=.84,order=10){
    let base=new T.Vector3()
    for(const xyz of points){
      const tip=new T.Vector3(...xyz),delta=tip.clone().sub(base)
      const link=new T.Mesh(new T.CylinderGeometry(radius,radius,delta.length(),10),
        new T.MeshBasicMaterial({color,transparent:true,opacity,depthTest:false,depthWrite:false}))
      link.position.lerpVectors(base,tip,.5)
      link.quaternion.setFromUnitVectors(new T.Vector3(0,1,0),delta.normalize())
      link.renderOrder=order
      guides.add(link)
      base=tip
    }
  }
  function clearGuides(){
    guides.traverse(o=>{if(o instanceof T.Mesh){o.geometry.dispose();o.material.dispose()}})
    guides.clear()
  }
  const panel=document.createElement("section")
  panel.id="waypointEditor"
  panel.hidden=true
  panel.innerHTML=`
    <div id="wpEndpoints"><button id="wpStart">Start</button><button id="wpIdeal">Geometry</button><button id="wpGoal" disabled>Simulated</button></div>
    <div id="wpFit" role="status"></div>
    <div id="wpQuality" role="status"></div>
    <button id="wpRetry" hidden>Retry grasp</button>
    <div class="row"><b>Planning order</b><small id="wpHint">Start → Simulated</small></div>
    <small id="wpCemNote" hidden>One continuous motion. The planner chooses when to pass near each shape.</small>
    <div id="wpQueue" aria-label="Intermediate waypoints"></div>
    <small id="wpReturn"></small>
    <div id="wpOrderStatus" role="status"></div>
    <div class="row"><b id="wpTitle">Intermediate pose</b><small>Motor targets · kgf</small></div>
    <div id="wpInputs"></div>
    <div class="wpActions"><button id="wpPreview">Preview shape</button><button id="wpAdd">Add waypoint</button></div>
    <div id="wpStatus" role="status"></div>`
  $("algorithmRow").after(panel)
  const guides2D:ReturnType<typeof tendonGuide>[]=[]
  const orient=()=>orientTendons(callbacks.orbit.object.quaternion,guides2D)
  callbacks.orbit.addEventListener("change",orient)
  const inputs=tendonColors.map((color,i)=>{
    const label=document.createElement("label")
    const icon=document.createElementNS("http://www.w3.org/2000/svg","svg")
    icon.setAttribute("viewBox","-16 -16 32 32")
    guides2D.push(tendonGuide(icon,i))
    const range=document.createElement("input"),value=document.createElement("input")
    range.type="range"
    range.style.accentColor=color
    value.type="number"
    for(const input of [range,value]){
      input.min="0";input.max=String(limits.peak);input.step=".001"
      input.value=String(limits.preload)
      input.setAttribute("aria-label","Motor "+(i+1)+" target in kgf")
      input.oninput=()=>{
        if(input===range)value.value=range.value
        else range.value=value.value
        capture=null
        status("Preview the shape or save it directly.")
      }
    }
    label.append(icon,range,value)
    $("wpInputs").append(label)
    return {range,value}
  })
  orient()
  const status=(message:string)=>{$("wpStatus").textContent=message}
  function fill(motor:number[]){
    inputs.forEach(({range,value},i)=>{range.value=value.value=String(+motor[i].toFixed(3))})
  }
  function reset(){
    selected=-1
    capture=null
    $("wpOrderStatus").textContent=""
    render()
  }
  function move(from:number,to:number){
    if(from===to||!poses[to]||poses[to].final||poses[from]?.final)return
    const editing=poses[selected]
    const [point]=poses.splice(from,1)
    poses.splice(to,0,point)
    selected=poses.indexOf(editing)
    // Saved shapes are targets. A draft preview depends on the old prefix.
    capture=null
    callbacks.changed()
    callbacks.display((editing??point).xyz)
    render()
    $("wpOrderStatus").textContent="Moved waypoint "+(from+1)+" to position "+(to+1)+"."
    status("Plan through poses to test this order.")
    $("wpQueue").querySelectorAll<HTMLButtonElement>(".wpSelect")[to].focus({preventScroll:true})
  }
  function draggable(row:HTMLElement,choose:HTMLButtonElement,index:number){
    choose.onpointerdown=e=>{
      if(!e.isPrimary||e.button!==0)return
      const rows=Array.from($("wpQueue").querySelectorAll<HTMLElement>(".wpItem"))
      if(rows.length<2)return
      const centers=rows.map(r=>{const b=r.getBoundingClientRect();return b.top+b.height/2})
      const origin=e.clientY
      let target=index,dragging=false
      choose.setPointerCapture(e.pointerId)
      choose.onpointermove=p=>{
        if(p.pointerId!==e.pointerId)return
        const dy=p.clientY-origin
        if(!dragging&&Math.abs(dy)<5)return
        dragging=true
        row.classList.add("moving")
        row.style.transform="translateY("+dy+"px)"
        const y=centers[index]+dy
        target=centers.reduce((best,c,i)=>Math.abs(y-c)<Math.abs(y-centers[best])?i:best,index)
        rows.forEach((r,i)=>{
          if(i===index)return
          const shift=i>index&&i<=target?-1:i<index&&i>=target?1:0
          r.style.transform="translateY("+(centers[i+shift]-centers[i])+"px)"
        })
      }
      choose.onlostpointercapture=()=>{
        choose.onpointermove=null
        rows.forEach(r=>{r.classList.remove("moving");r.style.transform=""})
      }
      choose.onpointerup=p=>{
        if(!dragging||p.pointerId!==e.pointerId)return
        choose.releasePointerCapture(e.pointerId)
        const b=$("wpQueue").getBoundingClientRect()
        if(p.clientX>=b.left&&p.clientX<=b.right)move(index,target)
      }
    }
  }
  function render(){
    drawReferences()
    const queue=$("wpQueue")
    queue.replaceChildren()
    const count=poses.filter(p=>!p.final).length
    $("wpHint").textContent=count>1?"Drag to reorder":"Start → Simulated"
    $("wpReturn").textContent="Release · "+[...Array(count)].map((_,i)=>"W"+(count-i)+" → ").join("")+limits.preload.toFixed(2)+" kgf"
    if(count)queue.append("Start")
    poses.forEach((point,i)=>{
      const row=document.createElement("div")
      if(point.final)return
      const label="Waypoint "+(i+1)
      row.className="wpItem"
      const choose=button(label,()=>{
        selected=i
        capture=point.xyz
        fill(point.motor)
        callbacks.display(point.xyz)
        render()
        status("Adjust the shape or choose New pose.")
      })
      choose.className="wpSelect"
      choose.style.borderLeft="5px solid "+waypointColors[i]
      choose.setAttribute("aria-label",label)
      const bars=document.createElement("span")
      bars.className="wpBars"
      bars.setAttribute("aria-hidden","true")
      point.motor.forEach((force,j)=>{
        const bar=document.createElement("i")
        bar.style.background=tendonColors[j]
        bar.style.height=Math.max(2,22*force/limits.peak)+"px"
        bars.append(bar)
      })
      choose.append(bars)
      draggable(row,choose,i)
      choose.setAttribute("aria-pressed",String(selected===i))
      const remove=button("×",()=>{
        poses.splice(i,1)
        callbacks.changed()
        callbacks.display(start??callbacks.rest())
        reset()
        status("Removed "+label.toLowerCase()+".")
      })
      remove.setAttribute("aria-label","Remove "+label)
      row.append(choose)
      if(count>1){
        for(const delta of [-1,1]){
          const arrow=button(delta<0?"↑":"↓",()=>move(i,i+delta))
          arrow.disabled=i+delta<0||i+delta>=count
          arrow.title="Move "+label+(delta<0?" up":" down")
          arrow.setAttribute("aria-label",arrow.title)
          row.append(arrow)
        }
      }
      row.append(remove)
      queue.append(row)
    })
    if(count)queue.append("Simulated")
    if(selected>=0)queue.append(button("+ New pose",()=>{reset();status("Next waypoint goes before the grasp.")}))
    $("wpTitle").textContent=selected<0?"Intermediate pose":"Edit waypoint "+(selected+1)
    $("wpAdd").textContent=selected<0?"Add waypoint":"Update waypoint"
    ;($("wpAdd") as HTMLButtonElement).disabled=selected<0&&poses.filter(p=>!p.final).length>=limits.count-1
  }
  async function save(previewOnly:boolean){
    const motor=inputs.map(({value})=>value.valueAsNumber)
    if(!motor.every(x=>x>=0&&x<=limits.peak)){
      status("Check the six motor targets.")
      return
    }
    const last=poses.length-(poses.at(-1)?.final?1:0)
    const index=selected<0?last:selected
    const point={motor,xyz:capture,final:false}
    let message=""
    if(!point.xyz){
      status("Simulating from preload…")
      try{
        const preview=await callbacks.preview([...poses.slice(0,index),point],false)
        point.xyz=preview.xyz
        message=preview.clear?"":" Direct approach blocked."
      }catch(e){status(e instanceof Error?e.message:"Preview failed.");return}
    }
    if(previewOnly){
      capture=point.xyz
      callbacks.display(capture)
      status("Preview only."+message)
      return
    }
    poses.splice(index,selected>=0?1:0,point)
    callbacks.changed()
    callbacks.display(point.xyz)
    reset()
    status("Waypoint "+(index+1)+" saved."+message)
  }
  $("wpAdd").onclick=()=>save(false)
  $("wpPreview").onclick=()=>save(true)
  $("wpStart").onclick=()=>{if(start)callbacks.display(start)}
  $("wpIdeal").onclick=()=>{if(ideal)callbacks.display(ideal)}
  $("wpGoal").onclick=()=>{if(poses.at(-1)?.final)callbacks.display(poses.at(-1).xyz)}
  const computeButton=$("wpRetry") as HTMLButtonElement
  function drawReferences(){
    clearGuides()
    if(start)outline(start,0x2072b4)
    if(ideal)outline(ideal,0x00965f)
    const goal=poses.at(-1)
    if(goal?.final)outline(goal.xyz,0x8952be)
    poses.forEach((point,i)=>{
      if(point.final)return
      const active=i===selected
      const opacity=active ? 1 : selected<0 ? .78 : .45
      outline(point.xyz,waypointColors[i],active ? 2.6 : 1.6,opacity,active ? 12 : 11)
    })
    ;($("wpGoal") as HTMLButtonElement).disabled=!goal?.final
    ;($("wpIdeal") as HTMLButtonElement).disabled=!ideal
    callbacks.draw()
  }
  async function refreshGeometry(){
    pending=true
    if(fetching)return
    fetching=true
    try{
      while(pending&&!panel.hidden){
        pending=false
        const token=generation
        try{
          const g=await callbacks.geometry()
          if(token!==generation)continue
          ideal=g.xyz
          const warning=g.overlap>.6?" · Possible overlap":g.outside>0?" · Beyond cylinder end":
            g.turn<=180?" · Short of 180° wrap":""
          $("wpFit").textContent="Geometry · "+Math.round(g.turn)+"° arc · "+g.fit.toFixed(1)+" mm fit error"+warning
          drawReferences()
          scheduleGrasp(token)
        }catch(e){
          if(token===generation)$("wpFit").textContent=e instanceof Error?e.message:"Geometry unavailable."
        }
      }
    }finally{fetching=false}
  }
  function previewGeometry(){
    ideal=null
    computeButton.hidden=true
    $("wpFit").textContent="Fitting geometry…"
    $("wpQuality").textContent=""
    start??=callbacks.rest()
    drawReferences()
    callbacks.display(start)
    void refreshGeometry()
  }
  function references(goal:Pose){
    ideal=goal.ideal
    const [z,a]=goal.measured??[]
    const contact=z!=null&&a!=null?" · "+z.toFixed(1)+" mm · "+a.toFixed(1)+"°":""
    $("wpQuality").textContent=(goal.held===false?"Provisional · Hold check failed":
      goal.matched===false?"Provisional · Outside goal tolerance":
      goal.held?"Grasp passed the hold check":"Saved grasp")+contact+
      (goal.rms==null?"":" · "+goal.rms.toFixed(1)+" mm RMS from geometry")
    computeButton.hidden=true
  }
  let timer:number, active:string|null=null, queued:number|null=null
  let cancelling=false
  function invalidate(){
    generation++
    window.clearTimeout(timer)
    queued=null
    if(active&&!cancelling){
      cancelling=true
      void callbacks.cancelGrasp(active).catch(e=>console.warn("Grasp cancellation failed",e))
    }
  }
  function scheduleGrasp(token:number){
    window.clearTimeout(timer)
    if(active){
      queued=token
      $("wpQuality").textContent="Finishing the current batch, then updating the grasp…"
    }else{
      $("wpQuality").textContent="Finding simulated grasp… You can add waypoints now."
      timer=window.setTimeout(()=>compute(token),300)
    }
  }
  async function compute(token:number){
    if(token!==generation)return
    if(panel.hidden){ideal=null;return}
    if(active){queued=token;return}
    if(!callbacks.ready()){timer=window.setTimeout(()=>compute(token),100);return}
    active=crypto.randomUUID()
    computeButton.hidden=true
    $("wpQuality").textContent="Optimizing six tensions… You can add waypoints now."
    try{
      const result=await callbacks.endpoints(active)
      if(token!==generation||result.cancelled)return
      start=result.start
      poses=poses.filter(p=>!p.final)
      poses.push(result.goal)
      references(result.goal)
      // Keep the current preview, motor inputs and any drag in progress.
      drawReferences()
    }catch(e){
      if(token!==generation)return
      $("wpQuality").textContent=e instanceof Error?e.message:"No grasp found."
      computeButton.hidden=false
    }finally{
      active=null
      cancelling=false
      const next=queued
      queued=null
      if(next!==null)void compute(next)
    }
  }
  $("wpRetry").onclick=()=>compute(++generation)
  const plot=searchPlot()
  return {
    invalidate,
    editGoal(key:string){
      if(goalKey===key)return
      goalKey=key
      invalidate()
      poses=poses.filter(p=>!p.final)
      previewGeometry()
      render()
    },
    mode(visible:boolean,id:string,key:string){
      panel.hidden=!visible
      guides.visible=visible
      $("editor").classList.toggle("guided",visible)
      if(id!==revision||goalKey!==key){
        invalidate()
        goalKey=key
        poses=id!==revision?[]:poses.filter(p=>!p.final)
        revision=id
        start=null
        ideal=null
        fill(Array(6).fill(limits.preload))
        reset()
        status("Add optional poses in order. Timing is automatic.")
      }
      if(visible&&!poses.at(-1)?.final&&!ideal)previewGeometry()
    },
    request(){
      if(!poses.at(-1)?.final)throw Error(computeButton.hidden?
        "Wait for the simulated grasp before planning.":"Retry the simulated grasp before planning.")
      return poses
    },
    blocked(result){
      const graph:Graph=result.graph
      const end=graph.nodes.length-1
      plot(graph,end,[],result.blocked)
      showTiming(result.timing)
      ;($("wpPlot") as HTMLDialogElement).showModal()
    },
    show(result,trial){
      if(result?.waypoints){
        invalidate()
        poses=structuredClone(result.waypoints)
        $("wpFit").textContent=""
        start=result.graph?.nodes[0].xyz
        references(poses.at(-1))
        fill(poses.at(-2)?.motor??Array(6).fill(limits.preload))
        reset()
        status("Saved poses loaded. Select one to adjust it.")
      }
      plot(result?.graph,trial?.waypoint_node,trial?.waypoint_errors_mm)
      showTiming(result?.timing)
      if(trial?.return_errors_mm?.length){
        $("wpErrors").textContent+=" · Release · "+trial.return_errors_mm.map((e:number,i:number)=>
          "W"+(trial.return_errors_mm.length-i)+" "+e.toFixed(1)+" mm at "+trial.return_times_s[i].toFixed(2)+" s").join(" / ")
      }
    }
  }
}

function showTiming(t?:{total_s:number,forward_evaluations:number,first_verified_s:number|null,
    stages:{stage:string,seconds:number}[]}) {
  const line=$("wpTiming")
  line.textContent=""
  if(!t) return
  const totals=new Map<string,number>()
  for(const s of t.stages) totals.set(s.stage,(totals.get(s.stage)??0)+s.seconds)
  line.textContent=[`Planning ${t.total_s.toFixed(1)} s`,`${t.forward_evaluations} approaches`,
    t.first_verified_s==null?"No verified path":`First verified at ${t.first_verified_s.toFixed(1)} s`,
    ...Array.from(totals,([key,s])=>key.replace(/_/g," ")+" "+s.toFixed(1)+" s")].join(" · ")
}

function searchPlot(){
  const section=document.createElement("section")
  section.hidden=true
  section.id="wpSearch"
  section.innerHTML=`
    <div class="row"><b>Waypoint search · PCA</b><button id="wpOpen">Explore search</button></div>
    <p id="wpErrors"></p>
    <p id="wpTiming"></p>
    <dialog id="wpPlot">
      <div class="row"><h2>Search branches</h2><button id="wpClose">Close</button></div>
      <div class="row"><select id="wpMode" aria-label="PCA projection">
        <option value="xyz">Arm shape</option><option value="motor">Motor commands</option>
      </select><span id="wpVariance"></span></div>
      <svg id="wpGraph" viewBox="0 0 640 330" aria-label="PCA of simulated candidates"></svg>
      <div id="wpLegend">Green · selected path &nbsp; Blue · retained &nbsp; Gray · alternative &nbsp; Red · blocked or missed</div>
      <label class="row"><span id="wpStage"></span><input type="range" min="0" id="wpSlider" aria-label="Waypoint stage"></label>
      <div class="row"><select id="wpNode" aria-label="Search node"></select><b id="wpError"></b></div>
      <p id="wpLoads"></p>
      <small id="wpExplanation"></small>
    </dialog>`
  $("list").after(section)
  const dialog=$("wpPlot") as HTMLDialogElement
  $("wpOpen").onclick=()=>dialog.showModal()
  $("wpClose").onclick=()=>dialog.close()
  const mode=$("wpMode") as HTMLSelectElement, list=$("wpNode") as HTMLSelectElement
  const slider=$("wpSlider") as HTMLInputElement
  const svg=document.getElementById("wpGraph")
  return (graph:Graph,winner:number,errors:number[],blocked=0)=>{
    section.hidden=!graph||winner==null
    if(section.hidden)return
    const route=new Set<number>(),nodes=graph.nodes
    for(let i=winner;i!=null;i=nodes[i].parent)route.add(i)
    const passes=[...route].reverse().slice(1).map(i=>nodes[i])
    $("wpExplanation").textContent=graph.continuous?
      "Each line connects ordered passes on one continuous motion. The final replay includes the long hold. Release is checked separately.":
      "Each edge extends its parent’s motor history. Overlapping points can represent different paths. The final nodes include the hold. Release is checked separately."
    $("wpErrors").textContent=blocked?"No clear route found.":"Shape error · "+errors.map((x,i)=>
      (i===errors.length-1?"Grasp":"W"+(i+1))+" "+x.toFixed(1)+" mm"+
      (passes[i]?.seconds!=null?" at "+passes[i].seconds.toFixed(2)+" s":"")).join("  /  ")
    slider.max=String(blocked||errors.length)
    slider.value=slider.max
    let selected=winner
    function draw(){
      const {points,variance}=graph.views[mode.value]
      const stage=+slider.value
      const visible=nodes.map((_,i)=>i).filter(i=>nodes[i].stage<=stage)
      list.replaceChildren(...visible.map(i=>new Option("#"+i+" · "+(nodes[i].generation?
        "Round "+nodes[i].generation+" · ":"")+nodes[i].status,String(i))))
      list.value=String(selected)
      const node=nodes[selected]
      $("wpStage").textContent=stage===0?"Preload":stage===blocked?"Blocked at "+stage:stage===errors.length?"Grasp":"Waypoint "+stage
      $("wpError").textContent=selected?"From #"+node.parent+" · "+node.error.toFixed(2)+" mm RMS"+
        (node.seconds!=null?" · "+node.seconds.toFixed(2)+" s":""):"Start"
      $("wpLoads").textContent="M1–M6 · "+node.motor.map(x=>x.toFixed(2)).join(" / ")+" kgf"
      $("wpVariance").textContent="PC1 "+variance[0]+"% · PC2 "+variance[1]+"%"
      const range=[0,1].map(j=>{
        const a=points.map(p=>p[j])
        return [Math.min(...a),Math.max(...a)]
      })
      const scale=Math.min(...range.map(([a,b],j)=>(j?224:488)/Math.max(b-a,1e-8)))
      const xy=points.map(p=>p.map((x,j)=>(j?151:330)+(j?-1:1)*scale*(x-(range[j][0]+range[j][1])/2)))
      svg.innerHTML='<path d="M32 12V300H625" fill="none" stroke="#a9b9c6"/><text x="305" y="324">PC1</text><text transform="translate(20 166) rotate(-90)">PC2</text>'
      const color=(i:number)=>["Blocked","Attempt"].includes(nodes[i].status)?"#bb423c":
        route.has(i)?"#00765e":nodes[i].status==="Alternative"?"#a9b8c4":"#3978bb"
      visible.sort((a,b)=>Number(route.has(a))-Number(route.has(b)))
      for(const i of visible){
        if(!i)continue
        const [x,y]=xy[nodes[i].parent],[u,v]=xy[i]
        svg.insertAdjacentHTML("beforeend",`<line x1="${x}" y1="${y}" x2="${u}" y2="${v}" stroke="${color(i)}" stroke-width="${route.has(i)?3:1.5}" opacity=".72"/>`)
      }
      for(const i of visible){
        const [x,y]=xy[i]
        svg.insertAdjacentHTML("beforeend",`<circle data-i="${i}" cx="${x}" cy="${y}" r="${i===selected?9:6}" fill="${color(i)}" stroke="${i===selected?"#132e43":"white"}" stroke-width="2"><title>#${i} · ${nodes[i].status}</title></circle>`)
      }
      const labels:number[][]=[]
      for(const i of route){
        if(!visible.includes(i))continue
        const [x,y]=xy[i],k=nodes[i].stage
        const title=!k?"Start":blocked===k?"Blocked":k===errors.length?"Grasp":"W"+k
        const options=[[0,-15],[0,24],[44,5],[-44,5],[0,-35],[0,43]]
        const shift=options.find(([dx,dy])=>x+dx>61&&x+dx<600&&y+dy>14&&y+dy<295&&
          !labels.some(([a,b])=>Math.abs(a-x-dx)<55&&Math.abs(b-y-dy)<18))
        if(!shift)continue
        labels.push([x+shift[0],y+shift[1]])
        svg.insertAdjacentHTML("beforeend",`<text class="wpLabel" text-anchor="middle" x="${x+shift[0]}" y="${y+shift[1]}">${title}</text>`)
      }
    }
    svg.onclick=e=>{
      const i=(e.target as SVGElement).dataset.i
      if(i!=null){selected=+i;draw()}
    }
    mode.onchange=draw
    list.onchange=()=>{selected=+list.value;draw()}
    slider.oninput=()=>{selected=[...route].find(i=>nodes[i].stage===+slider.value);draw()}
    draw()
  }
}
