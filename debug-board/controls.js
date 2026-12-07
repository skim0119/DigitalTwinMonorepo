const visual = document.querySelector('#visual');
const wheel = document.querySelector('#wheel');
let session, tool, gesture, sliderDrag;

function selectMotor(motor) {
  for(const node of wheel.children){
    const selected=Number(node.dataset.motor)===motor;
    node.classList.toggle('current',selected);
    if(selected)document.querySelector('#selected').textContent='Selected · '+node.firstChild.textContent;
  }
}

async function sendControl(motor, fields, id=session) {
  try {
    const response = await fetch('/control', {
      method:'POST', headers:{'Content-Type':'application/json','X-Debug-Board':'1'},
      body:JSON.stringify({session:id,motor:String(motor),...fields})
    });
    if (!response.ok) throw Error((await response.json()).error || 'Motor command failed');
    return true;
  } catch (error) {
    document.querySelector('#error').textContent = error.message;
    return false;
  }
}

function makeSlider(motor) {
  const slider = document.createElement('input');
  Object.assign(slider, {type:'range', min:0, max:5, step:0.05, value:0.1, disabled:true});
  slider.setAttribute('aria-label','Motor '+motor+' target in kgf');
  slider.onpointerdown=()=>{sliderDrag=slider;selectMotor(motor)};
  slider.oninput=()=>{
    selectMotor(motor);
    slider.nextSibling.textContent=Number(slider.value).toFixed(2)+' kgf target';
  };
  slider.onchange=()=>sendControl(motor,{target:slider.value});
  return slider;
}
window.addEventListener('pointerup',()=>{sliderDrag=null});
window.addEventListener('pointercancel',()=>{sliderDrag=null});

// Each renewal grants one bounded Xbox-sized jog, including when contact is lost.
async function startJog(motor,direction) {
  if(gesture)return;
  selectMotor(motor);
  const press={held:true,session};
  gesture=press;
  let repeated=false;
  do {
    if(!await sendControl(motor,{direction:String(direction)},press.session))break;
    await new Promise(resolve=>setTimeout(resolve,70));
    if(press.held)repeated=true;
  } while(press.held && session===press.session);
  if(repeated && session===press.session)await sendControl(motor,{direction:'0'},press.session);
  if(gesture===press)gesture=null;
}
function releaseJog(){if(gesture)gesture.held=false}
window.addEventListener('pointerup',releaseJog,true);
window.addEventListener('pointercancel',releaseJog,true);
window.addEventListener('touchend',releaseJog,true);
window.addEventListener('touchcancel',releaseJog,true);
window.addEventListener('pagehide',releaseJog);
visual.addEventListener('selectstart',event=>event.preventDefault());
window.addEventListener('blur',releaseJog);
document.addEventListener('visibilitychange',()=>{if(document.hidden)releaseJog()});

function makeJog(motor) {
  const group=document.createElement('div');
  group.className='jog-buttons';
  for(const direction of [-1,1]){
    const button=document.createElement('button');
    button.textContent=direction===1?'+':'−';
    button.setAttribute('aria-label',(direction===1?'Wind':'Unwind')+' motor '+motor);
    button.onpointerdown=event=>{
      if(event.button!==0 || gesture)return;
      event.preventDefault();
      button.setPointerCapture(event.pointerId);startJog(motor,direction);
    };
    button.onpointerup=releaseJog;
    button.onpointercancel=releaseJog;
    button.onlostpointercapture=releaseJog;
    button.onblur=releaseJog;
    button.oncontextmenu=event=>{event.preventDefault();releaseJog()};
    button.onkeydown=event=>{
      if([' ','Enter'].includes(event.key)){event.preventDefault();if(!event.repeat)startJog(motor,direction)}
    };
    button.onkeyup=releaseJog;
    button.onclick=event=>{if(event.detail===0 && !gesture){selectMotor(motor);sendControl(motor,{direction:String(direction)})}};
    group.append(button);
  }
  return group;
}

function makePidLock(motor, id) {
  const button = document.createElement('button');
  button.className = 'pid-lock';
  button.type = 'button';
  button.setAttribute('aria-label', 'Motor ' + motor + ' PID lock');
  button.onclick = async () => {
    const requested = button.getAttribute('aria-pressed') !== 'true';
    button.dataset.pending = String(requested);
    button.disabled = true;
    const ok = await sendControl(motor, {locked:String(requested)}, id);
    if (!ok) delete button.dataset.pending;
    else setTimeout(() => { delete button.dataset.pending }, 1500);
  };
  updatePidLock(button);
  return button;
}

function updatePidLock(button, locked, prefix = '') {
  if (typeof locked === 'boolean' && button.dataset.pending === String(locked)) delete button.dataset.pending;
  button.disabled = Boolean(button.dataset.pending) || typeof locked !== 'boolean';
  button.setAttribute('aria-pressed', String(locked === true));
  button.textContent = prefix + (locked === true ? 'Release PID' : locked === false ? 'Engage PID' : 'Waiting');
}

function renderControls(state) {
  const active=state.running && !state.stopping && ['pid','jog','continuous'].includes(state.tool);
  visual.hidden=!active;
  if(renderContinuous(state,active))return;
  if(!active){releaseJog();session=null;sliderDrag=null;return}
  if(state.session!==session){
    releaseJog();session=state.session;tool=state.tool;sliderDrag=null;
    document.querySelector('#mode').textContent=tool==='pid'?'PID targets':'Manual winding';
    document.querySelector('#guide').textContent=tool==='pid'?'Slide to set the target in kgf. Measured tension appears below the target.':'Tap + to wind or − to unwind. Hold for continuous motion. Counts are commanded steps since launch.';
    wheel.classList.toggle('sliders',tool==='pid');
    wheel.replaceChildren();
    for(const i of state.motors){
      const station=document.createElement('div');
      station.className='station';
      station.dataset.motor=i;
      station.innerHTML='<strong>Motor '+i+'</strong>';
      if(tool==='pid')station.append(makeSlider(i),document.createElement('small'),makePidLock(i,state.session));
      else station.append(makeJog(i));
      station.append(document.createElement('small'));
      wheel.append(station);
    }
    selectMotor(state.motors[0]);
  }
  const data=state.telemetry||{};
  [...wheel.children].forEach(station=>{
    const i=Number(station.dataset.motor);
    const slider=station.querySelector('input');
    if(slider){
      slider.disabled=!data.targets || data.locked?.[i] !== true;
      updatePidLock(station.querySelector('.pid-lock'), data.locked?.[i]);
      if(slider!==sliderDrag && data.targets)slider.value=data.targets[i];
      slider.nextSibling.textContent=data.targets?Number(slider.value).toFixed(2)+' kgf target':'Waiting for PID';
    }
    station.lastChild.textContent=tool==='pid'?(data.loads?data.loads[i].toFixed(2)+' kgf':'— kgf'):(data.steps?data.steps[i]+' steps':'— steps');
  });
}

// Read-only homing plots share the board's existing /status mocap snapshots.
const homingPanel = document.querySelector('#homing');
let homingLive = false, homeSession = null, homeOrigin = 0, homeRows = [], homeBodies = [];
let armAzimuth = -.65, dragX = null;
const axisColors = ['#1f77b4','#ff7f0e','#2ca02c'];

function tipAngles(pose) {
  const q = pose.slice(3);
  const norm = Math.hypot(...q);
  const [x,y,z,w] = q.map(v => v / norm);
  return [Math.atan2(2*(w*x+y*z),1-2*(x*x+y*y)),
          Math.asin(Math.max(-1,Math.min(1,2*(w*y-z*x)))),
          Math.atan2(2*(w*z+x*y),1-2*(y*y+z*z))].map(v => v*180/Math.PI);
}

function homeCanvas(id, height) {
  const canvas = document.getElementById(id), width = Math.max(1,canvas.clientWidth);
  const ratio = window.devicePixelRatio || 1;
  canvas.style.height = height+'px';
  canvas.width = Math.round(width*ratio);
  canvas.height = Math.round(height*ratio);
  const ctx = canvas.getContext('2d');
  ctx.setTransform(ratio,0,0,ratio,0,0);
  ctx.font = '14px "Times New Roman", serif';
  return {ctx,width};
}

function drawHistory(id, offset, labels) {
  const {ctx,width} = homeCanvas(id,175);
  const left=44, right=width-12, top=26, bottom=139;
  let low=0, high=0;
  for (const row of homeRows) {
    for (const v of row.slice(offset,offset+3)) {
      low=Math.min(low,v); high=Math.max(high,v);
    }
  }
  const tick = Math.max(1,10**Math.floor(Math.log10(Math.max(2,high-low)/2)));
  low=Math.floor(low/tick)*tick; high=Math.max(low+tick,Math.ceil(high/tick)*tick);
  const duration=Math.max(5,Math.ceil((homeRows.at(-1)?.[0] || 0)/5)*5);
  const y=v=>bottom-(v-low)/(high-low)*(bottom-top);
  const x=t=>left+t/duration*(right-left);
  ctx.strokeStyle='#aaa';ctx.strokeRect(left,top,right-left,bottom-top);
  ctx.fillStyle='#222';ctx.textAlign='right';
  for(const v of [low,(low+high)/2,high])ctx.fillText(v.toFixed(Number.isInteger(v)?0:1),left-5,y(v)+4);
  ctx.textAlign='center';
  for(const t of [0,duration/2,duration])ctx.fillText(String(t),x(t),bottom+16);
  ctx.fillText('Elapsed observation time (s)',(left+right)/2,172);
  labels.forEach((label,j)=>{
    ctx.fillStyle=ctx.strokeStyle=axisColors[j];ctx.fillText(label,left+22+j*62,16);
    ctx.beginPath();
    homeRows.forEach((row,i)=>{
      const prev=homeRows[i-1];
      // Break lines across tracking gaps and the ±180° Euler wrap.
      if(!prev || row[0]-prev[0]>1.5 || (offset===4 && Math.abs(row[offset+j]-prev[offset+j])>180)){
        ctx.moveTo(x(row[0]),y(row[offset+j]));
      }else ctx.lineTo(x(row[0]),y(row[offset+j]));
    });
    ctx.stroke();
    const last=homeRows.at(-1);
    if(last){ctx.beginPath();ctx.arc(x(last[0]),y(last[offset+j]),2,0,2*Math.PI);ctx.fill()}
  });
}

function drawArm() {
  const {ctx,width}=homeCanvas('arm-view',260);
  if(!homeBodies.length)return;
  const project=([x,y,z])=>{
    const depth=x*Math.sin(armAzimuth)+y*Math.cos(armAzimuth);
    return [x*Math.cos(armAzimuth)-y*Math.sin(armAzimuth),-z*.97-depth*.24];
  };
  const points=homeBodies.map(b=>project(b.pos));
  const xs=points.map(p=>p[0]), ys=points.map(p=>p[1]);
  const minX=Math.min(...xs),maxX=Math.max(...xs),minY=Math.min(...ys),maxY=Math.max(...ys);
  const scale=Math.min((width-100)/Math.max(120,maxX-minX),193/Math.max(230,maxY-minY));
  const screen=([x,y])=>[width/2-16+(x-(minX+maxX)/2)*scale,130+(y-(minY+maxY)/2)*scale];
  ctx.strokeStyle='#333';ctx.lineWidth=2;ctx.beginPath();
  points.forEach((p,i)=>{const [x,y]=screen(p);if(i)ctx.lineTo(x,y);else ctx.moveTo(x,y)});ctx.stroke();
  homeBodies.forEach(({name,pos,q},i)=>{
    const [x,y]=screen(points[i]), [a,b,c,d]=q;
    const dir=[2*(a*c+b*d),2*(b*c-a*d),1-2*(a*a+b*b)];
    const [u,v]=screen(project(pos.map((p,j)=>p+25*dir[j])));
    ctx.strokeStyle='#1f77b4';ctx.beginPath();ctx.moveTo(x,y);ctx.lineTo(u,v);ctx.stroke();
    ctx.fillStyle='#1f77b4';ctx.beginPath();ctx.arc(u,v,2,0,2*Math.PI);ctx.fill();
    ctx.fillStyle='#222';ctx.beginPath();ctx.arc(x,y,3,0,2*Math.PI);ctx.fill();ctx.fillText(name,x+6,y+4);
  });
}

const armCanvas=document.getElementById('arm-view');
armCanvas.onpointerdown=e=>{dragX=e.clientX;armCanvas.setPointerCapture(e.pointerId)};
armCanvas.onpointermove=e=>{if(dragX!==null){armAzimuth+=(e.clientX-dragX)*.012;dragX=e.clientX;drawArm()}};
armCanvas.onpointercancel=armCanvas.onpointerup=()=>{dragX=null};
armCanvas.onkeydown=e=>{if(e.key==='ArrowLeft'||e.key==='ArrowRight'){e.preventDefault();armAzimuth+=e.key==='ArrowLeft'?-.15:.15;drawArm()}};

function showHoming(state) {
  const caption=document.getElementById('home-caption');
  if(state.offline){
    homingLive=false;
    if(!homingPanel.hidden){homeBodies=[];drawArm();caption.textContent='Connection lost.'}
    return;
  }
  if(state.session!==homeSession){
    homeSession=state.session;homeOrigin=performance.now();homeRows=[];homeBodies=[];
  }
  homingLive=state.tool==='homing' && state.running;
  homingPanel.hidden=state.tool!=='homing' || (!homingLive && !homeRows.length);
  if(homingPanel.hidden)return;
  if(homingLive && state.posture){
    const poses=state.posture.poses || {};
    const valid=p=>Array.isArray(p)&&p.length===7&&p.every(Number.isFinite)&&Math.hypot(...p.slice(3))>0;
    const base=poses.arm_base, tip=poses.arm_tip;
    const names=Object.keys(poses).filter(n=>n.startsWith('arm_L')).sort((a,b)=>a.localeCompare(b,undefined,{numeric:true}));
    homeBodies=valid(base)?['arm_base',...names,'arm_tip'].filter(n=>valid(poses[n])).map(name=>{
      const p=poses[name],q=p.slice(3),norm=Math.hypot(...q);
      return {name,pos:p.slice(0,3).map((v,i)=>(v-base[i])*1000),q:q.map(v=>v/norm)};
    }):[];
    if(valid(base)&&valid(tip)){
      homeRows.push([(performance.now()-homeOrigin)/1000,...tip.slice(0,3).map((v,i)=>(v-base[i])*1000),...tipAngles(tip)]);
    }
    caption.textContent=valid(base)&&valid(tip)?'Blue directors show local +Z. Drag or use the arrow keys to rotate.':'Waiting for tracked base and tip.';
  }else if(!homingLive)caption.textContent='Last observed posture during homing.';
  else caption.textContent='Waiting for mocap.';
  drawHistory('home-position',1,['X','Y','Z']);
  drawHistory('home-orientation',4,['Roll','Pitch','Yaw']);
  drawArm();
}
