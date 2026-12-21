// Run with Node 20.10+ and the Anatomy skill installed. The HTML works offline.
// A tabletop lab in four stations. Light travels along printed signal traces
// to show the direction of a selected transfer, independent of network timing.
// Parts inventory:
// Bases: four decks, four insulating pads, mounting screws, edge trim.
// Structure: two gantry uprights, two foot blocks, crossbeam, camera mast,
// camera shoe, monitor pedestal, monitor foot, server chassis, laptop hinge.
// Mechanism: six drives, arm mount, tapered links, flexures, marker studs,
// optical head, lens bezel, lens glass, infrared emitter ring.
// Controls: keyboard, trackpad, LCD lid, dashboard screen, activity lights.
// Electronics: Pi board, GPIO header, processor, memory, USB banks, Ethernet,
// radio shield, six driver modules, heat spreaders, disk bays, vents, twin LCD.
import {readFileSync,writeFileSync} from 'node:fs'
import {homedir} from 'node:os'
import {fileURLToPath} from 'node:url'
process.chdir(fileURLToPath(new URL('.',import.meta.url)))
const root=process.env.ANATOMY_HOME||homedir()+'/.agents/skills/anatomy'
const k=await import(root+'/kit/iso-kit.mjs'), A=await import(root+'/kit/audit.mjs')
const repeat=(n,f)=>Array.from({length:n},(_,i)=>f(i)).join('')
const rect=(x,y,w,h,fill='var(--well)',r=1)=>`<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="${r}" fill="${fill}"/>`
const dot=(x,y,r=1,fill='currentColor')=>`<circle cx="${x}" cy="${y}" r="${r}" fill="${fill}"/>`
const ink='var(--ink)', lit='var(--signal)', metal='var(--metal)'
function station(i){
 const P={origin:[150+i*300,234],scale:.94,azimuth:58,elevation:25}
 const R=A.recorder(P)
 const face=(x,y,z,s)=>`<g transform="${k.sideMatrix([x,y],z,P,'left')}">${s}</g>`
 const top=(x,y,z,s)=>`<g transform="${k.topMatrix([x,y],z,P)}">${s}</g>`
 function part(id,x,y,z,w,d,h,r=1,tone='mid',detail=''){
  const p={x,y,w,d,r},name=R.nameFor(id)
  const svg=k.solidSvg(k.slabOf(p,z,h,P,4,Math.min(.7,h/4)),{tone})+detail
  R.put({at:[x+w/2,y+d/2,z+h/2],svg,name,shapes:[R.solid(A.slab(p,z,h,{name,ground:z===0},4))]})
 }
 const screws=(w,d)=>[5,w-5].map(x=>[5,d-5].map(y=>dot(x,y,2,metal)+dot(x,y,.9,ink)).join('')).join('')
 part('pad',-85,-55,0,170,110,5,7,'lo')
 part('deck',-90,-60,5,180,120,8,8,'mid',top(-90,-60,13,screws(180,120))+face(-68,60,11,repeat(6,j=>rect(j*4,0,2,4,j===0?lit:metal))))
 const screen=(x,y,z,w,h,twin)=>face(x,y,z,rect(0,0,w,h,'var(--glass)',3)+
  repeat(3,j=>dot(6+j*4,5,1,j?metal:lit))+
  (twin?repeat(4,j=>`<g transform="translate(${5+j%2*45} ${10+Math.floor(j/2)*35})">${rect(0,0,42,32,'#22313c',2)+rect(12,3,18,2,metal)+repeat(8,m=>rect(17+m*m*(j-1.5)*.13,6+m*3,8-m*.65,2,lit))}</g>`):
  repeat(6,j=>rect(7,14+j*9,24,4,metal)+rect(37,14+j*9,88,4,'#283948')+rect(37,14+j*9,[58,42,69,31,52,47][j],4,lit))+
  repeat(32,j=>rect(7+j*4,81-Math.sin(j*.35)*5,3,3,metal))))
 if(i===0){
  part('keyboard',-74,-44,13,148,94,5,4,'hi',top(-74,-44,18,
   repeat(5,row=>repeat(14,j=>rect(9+j*9.4,10+row*9,8,7,ink)))+rect(49,55,50,6,ink)+rect(51,65,46,25,metal,3)))
  part('hinge',-67,-44,18,134,6,3)
  part('lid',-74,-44,21,148,6,104,2,'hi',screen(-68,-38,120,136,93,false))
 }
 if(i===1){
  part('pcb',-74,-20,13,148,70,4,4,'hi',top(-74,-20,17,screws(148,70)+repeat(14,j=>rect(12+j*5,55,3,6,metal))))
  part('header',-61,-17,17,88,10,6,1,'hi',top(-61,-17,23,repeat(40,j=>rect(2+j%20*4.25,1.5+Math.floor(j/20)*4,2.5,2.5,ink))))
  for(const [x,y,w,d] of [[-40,2,29,29],[-6,5,18,23],[-68,10,20,22]])
   part('chip',x,y,17,w,d,6,2,'hi',top(x,y,23,rect(2,2,w-4,d-4,metal)+repeat(3,j=>rect(5,7+j*3,w-11,1,ink))))
  for(let j=0;j<3;j++)part('io',19+j*17,23,17,16,28,22,1,'hi',face(19+j*17,51,39,repeat(j===2?1:2,m=>rect(2,2+10*m,12,j===2?16:8)+rect(4,4+10*m,8,2,metal))))
  for(let j=0;j<6;j++){
   let x=-72+j*25
   part('driver',x,-51,13,20,24,34,2,'mid',face(x,-27,47,repeat(4,m=>rect(3,4+m*4,14,2,metal))+dot(5,27,1.6,lit)+dot(14,27,1.6)))
   part('sink',x+1,-50,47,18,22,5,1,'hi',top(x+1,-50,52,repeat(5,m=>rect(2+m*3,2,1.5,18,ink))))
  }
 }
 if(i===2){
  for(const x of [-68,38]){
   part('foot',x,-17,13,24,34,7,2,'mid',top(x,-17,20,screws(24,34)))
   part('rail',x+6,-6,20,12,12,144,1,'mid',face(x+6,6,164,rect(4,0,3,144,metal)))
  }
  part('beam',-68,-11,164,130,22,8,2,'hi',top(-68,-11,172,screws(130,22)))
  for(let j=0;j<6;j++)part('motor',-53+17*j,-9,172,15,18,18,1,'mid',face(-53+j*17,9,190,dot(7.5,9,5,metal)+dot(7.5,9,2,ink)))
  part('mount',-25,-10,155,44,20,9,2,'hi')
  for(let j=0;j<14;j++){
   const x=-3+j*j*.14,w=33-j*1.6,z=148-j*9
   part('link',x-w/2,-w*.36,z,w,w*.72,7,3,'hi',face(x-w/2,w*.36,z+7,dot(w/2,3.5,1.8,lit)))
   if(j<13)part('joint',x-w/5,-3,z-2,w*.4,6,2,1,'mid')
  }
  part('mast',-79,32,13,8,10,97)
  part('shoe',-84,29,110,18,16,6)
  part('camera',-89,22,116,30,29,28,2,'hi',face(-89,51,144,dot(15,14,13,ink)+dot(15,14,8,metal)+dot(15,14,6)+dot(13,12,2,lit)+repeat(12,j=>dot(15+10.5*Math.cos(j*Math.PI/6),14+10.5*Math.sin(j*Math.PI/6),1,lit))))
 }
 if(i===3){
  part('tower',18,-49,13,53,80,132,4,'hi',face(18,31,145,
   repeat(4,j=>rect(5,8+j*13,43,10,metal)+rect(9,11+j*13,27,2,ink)+dot(42,13+j*13,1.4,lit))+
   repeat(12,j=>rect(6,69+j*4,41,2,metal))+dot(42,123,3,ink))+top(18,-49,145,repeat(10,j=>rect(8,10+j*5,37,2,metal)))+
   `<g transform="${k.sideMatrix([71,31],145,P,'right')}">${repeat(14,j=>rect(10+j*4,18,2,68,metal))}</g>`)
  part('foot',-62,-2,13,57,48,5,3)
  part('post',-41,12,18,14,10,24)
  part('lcd',-85,12,42,102,10,88,2,'hi',screen(-82,22,127,96,82,true))
 }
 A.settle(R,P)
 A.auditOrExit(R,P)
 return `<g id="s${i}">${R.items.sort((a,b)=>a.key-b.key).map(a=>a.svg).join('')}</g>`
}
const art=Array.from({length:4},(_,i)=>station(i))
const labels=[
 ['Local computer','Submit & review','Browser · GPIO Monitor · Motion Board'],
 ['Raspberry Pi 4','Run & control','Experiment Runner · PID · GPIO'],
 ['Physical rig','Actuate & measure','6 motors · HX711 · OptiTrack'],
 ['Twin workstation','Simulate & fit','Docker · Newton · virtual sensors']
]
const stations=labels.map(([name,role,tools],i)=>`<button class="device" data-node="${i}">
<svg class="iso-svg" aria-hidden="true" viewBox="${300*i} 0 300 296">${art[i]}</svg>
<b>${name}</b><small>${role}</small><span>${tools}</span></button>`).join('')
const read=file=>readFileSync(file,'utf8')
const html=read('template.html').replace('KIT_CSS',read(root+'/kit/iso.css').split('.iso-wire-end')[0])
 .replace('STATIONS',stations).replace('LICENSE',read(root+'/LICENSE'))
writeFileSync('index.html',html)
