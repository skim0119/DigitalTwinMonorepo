from score import *
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import base64,hashlib
rows=list(csv.DictReader(open('physical-laps.csv')))
blocks=Path('blocks.txt').read_text().split()
sessions=[]
trace=[]
wt=np.zeros((len(rows),120,6),int)
previous=None
for a in blocks:
 start,folder=a.split(':')
 start=int(start)
 p=next((Path(__file__).resolve().parents[3]/'data/adaptive-compliance/experiments/early'/folder).glob('adaptive*.jsonl'))
 data=[x for x in map(json.loads,p.open()) if x.get('neural') or x['kind']=='phase_checkpoint']
 rec=[x for x in data if x.get('neural')]
 cp=[x for x in data if x['kind']=='phase_checkpoint']
 d=audit(p)
 assert d['complete_and_valid']
 d.update(sha256=hashlib.sha256(p.read_bytes()).hexdigest(),file=p.name,folder=folder,first_lap=start)
 packets=[x for x in map(json.loads,(p.parent/'board.jsonl').open()) if x.get('request')!=None and x['bits']!=None]
 assert len(rec)==len(packets)
 for i,(x,y) in enumerate(zip(rec,packets)):
  assert y['request']==i and y['bits']==x['neural']['sensory'] and y['q']==x['neural']['drive']
 d['logged_chip_matches']=len(rec)
 n=len(d['laps'])
 teacher={q['source']:q for r in rec for q in r['neural']['teacher']}
 for i,r in enumerate(rec):
  q=teacher.get(i,{})
  trace.append([start,i,r['laps']+1,r['t']-rec[0]['t'],np.degrees(r['phase'])%360,r['neural']['event'],q.get('event'),q.get('age_s'),*packets[i]['bits'],*r['neural']['learned_kgf']])
 if cp:
  for r in rec:
   for tick,j,w in r['neural']['commits']:
    lap=tick//2400
    if lap<n:wt[start-1+lap,j]=w
  if previous is not None:
   assert np.array_equal(np.rint(previous),wt[start-1])
   d['previous_weight_match']=True
  previous=np.frombuffer(base64.b64decode(cp[0]['state']),dtype='<f4').reshape(120,6)
  Path('last-checkpoint.json').write_text(json.dumps({'last_lap':start+n-1,'source':p.name,**cp[0]},indent=2))
 sessions.append(d)
Path('checks.json').write_text(json.dumps(sessions,indent=2))
with open('chip.csv','w') as f:
 w=csv.writer(f);w.writerow(['block_start','request','cycle_in_block','time_s','phase_deg','reflex','teaching_event','delay_s',*[f'bit{i}' for i in range(6)],*[f'learned_{i}_kgf' for i in range(6)]]);w.writerows(trace)
with open('synapses.csv','w') as f:
 w=csv.writer(f);w.writerow(['cycle','phase_deg',*[f'w{i}' for i in range(6)]])
 for i,b in enumerate(wt):
  for j,y in enumerate(b): w.writerow([i+1,3*j,*y])
def series(k):return np.array([float(q[k]) for q in rows])
print('Board',sum(s['logged_chip_matches'] for s in sessions),'received',sum(s['matched_teaching_replies'] for s in sessions))
with open('comparison.csv','w') as f:
 w=csv.writer(f);w.writerow(['metric','first_three','last_three','change','change_pct','slope_per_lap','without_lowest_final_lap_pct'])
 for k in ['excess_N_s','lap_s','load_slew_rms_N_s','command_slew_rms_N_s','peak_N','xy_rms_mm','median_radius_mm','summed_tension_integral_N_s']:
  y=series(k)[3:13];l=y[:3].mean();r=y[-3:].mean()
  w.writerow([k,l,r,r-l,100*(r/l-1),np.polyfit(np.arange(10),y,1)[0],100*(np.sort(y[-3:])[1:].mean()/l-1)])
mpl.rcParams.update({'font.family':'Times New Roman','xtick.direction':'in','ytick.direction':'in','xtick.top':True,'ytick.right':True,'font.size':11,'pdf.fonttype':42,'axes.edgecolor':'#42556b','axes.labelcolor':'#132f47','text.color':'#132f47','axes.titleweight':'bold'})
navy='#17364e';orange='#b44916';green='#007566';blue='#406c9b'
fig=plt.figure(figsize=(11.7,8.3))
g=fig.add_gridspec(3,6,height_ratios=[1.2,1,1.15],left=.075,right=.969,bottom=.134,top=.834,hspace=.72,wspace=1.14)
fig.text(.056,.94,'SpiRob   /   Learning over ten adaptive laps',fontsize=21,weight='bold')
fig.text(.056,.89,'Average excess tension fell 7.0% between the first and last three adaptive laps. Lap time and smoothness changed little.',fontsize=12)
def line(ax,k,title,label,ls='o-',start=1):
 y=series(k)
 ax.set_title(title,loc='left',fontsize=12)
 ax.set(xlim=(.65,len(y)+.35),xticks=np.arange(1,len(y)+1),ylabel=label)
 ax.axvspan(.65,3.5,color='#e9eff5')
 for x in [3.5,6.5,9.5,11.5]:ax.axvline(x,color='#b0bfcb',lw=.8,ls=':')
 ax.grid(axis='y',color='#e2e7ec',lw=.55)
 ax.plot([1,2,3],y[:3],ls,c=blue,ms=4)
 ax.plot(np.arange(4,len(y)+1),y[3:],ls,c=green,ms=4)
 ax.margins(y=.14)
a=fig.add_subplot(g[0,:])
line(a,'excess_N_s','A    Positive excess above the phase-matched clear profile','Excess (N s)')
for i in [4,11]:
 avg=series('excess_N_s')[i-1:i+2].mean()
 a.plot([i-.25,i+2.25],[avg]*2,c=orange,lw=1.8)
 a.text(i+1,avg+1.0,f'{avg:.2f} N s',color=orange,ha='center',fontsize=11)
a.text(1.2,14.7,'Clear',color=blue)
a.text(7.5,14.6,'Adaptive',color=green,ha='center')
for i,(k,h,y) in enumerate([('lap_s','B    Tip crossing time','Time (s)'),('load_slew_rms_N_s','C    Load roughness','RMS rate (N/s)'),('command_slew_rms_N_s','D    Command roughness','RMS rate (N/s)')]):
 ax=fig.add_subplot(g[1,i*2:i*2+2])
 line(ax,k,h,y)
 ax.tick_params(axis='x',labelsize=9)
 ax.set_xlabel('Measured lap')
ax=fig.add_subplot(g[2,:4])
ax.set_title('E    Largest active weight at each phase across the six tendons',loc='left',fontsize=12)
cm=LinearSegmentedColormap.from_list('sea',['#f2f6f9','#7cccb6','#00847a','#012e45'])
im=ax.imshow(wt[3:].max(axis=2),aspect='auto',extent=(0,360,13.5,3.5),interpolation='nearest',cmap=cm,vmin=0,vmax=120)
ax.set(xticks=np.arange(0,361,60),yticks=[4,6,8,10,12,13],xlabel='Commanded phase (degrees)',ylabel='CPG cycle')
fig.colorbar(im,ax=ax,shrink=.95,pad=.02,ticks=[0,60,120])
ax=fig.add_subplot(g[2,4:])
ax.set_title('F    Local reflex events',loc='left',fontsize=12)
for start,i,c,t,ph,evt,*_ in trace:
 if evt:ax.scatter(ph,start+c-1,c=blue if start==1 else green,s=21)
ax.set(xlim=(0,360),ylim=(13.5,.5),xticks=[0,90,180,270,360],yticks=[1,3,5,7,9,11,13],ylabel='CPG cycle',xlabel='Commanded phase (degrees)')
ax.axhspan(.5,3.5,color='#e9eff5',zorder=-1)
fig.text(.055,.054,'Dotted lines mark stops at preload. Orange bars show three-lap means. The arm also triggered the reflex detector during all three clear laps.',fontsize=10)
fig.text(.055,.031,'This series measures tendon loading. Contact force was not independently measured. No relocation or removal data were collected.',fontsize=10)
fig.savefig('study.pdf');fig.savefig('study.png',dpi=110)
