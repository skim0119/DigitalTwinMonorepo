import numpy as np,matplotlib.pyplot as plt,csv,json,glob
from pathlib import Path
cases=[('Original','original',[0]),('10 bellows','bellfine',[0,40]),('10 cones','guarded',[0,40]),('14 cones','target',[0,31.131997]),('16 cones','target16',[0,23.445707]),('16 cones','plus',[5,10,15,20,25,30,35,40])]
rows=[]
for title,name,ps in cases:
 for p in ps:
  v=np.load('bend-'+name+str(float(p))+'.npz')
  tip=v['tip'];dx=v['dx'][tip]
  rows.append([title,p,v['Y'][tip,1],dx[0],1/dx[0],dx[1],*np.rad2deg(v['angle'][tip]),int(v['neg'])])
with open('bending.csv','w') as f:
 w=csv.writer(f);w.writerow(['configuration','psi','length_mm','tip_mm_at_1mN','stiffness_N_per_m','tip_mm_at_0.1Nmm','rim_deg_at_1mN','rim_deg_at_0.1Nmm','negative_pivots']);w.writerows(rows)
fig,(a,b)=plt.subplots(1,2,figsize=(12,5),gridspec_kw={'width_ratios':[1,1.4]})
fig.subplots_adjust(left=.105,right=.97,bottom=.21,top=.79,wspace=.31)
fig.text(.04,.91,'SpiRob   /   Bending under a 1 mN lateral tip load',size=18,weight='bold')
v=[r for r in rows if not r[1]]
a.barh([r[0] for r in v],[r[3] for r in v],color=['#445873','#6289b0','#549494','#b96729','#764699'],height=.63)
for i,r in enumerate(v):a.text(r[3]+.06,i,'%.2f'%r[3],va='center')
a.invert_yaxis();a.set(xlabel='Lateral displacement (mm)',xlim=(0,5.15),title='Unpressurized designs')
v=sorted([r for r in rows if r[0]=='16 cones'],key=lambda r:r[1])
b.plot([r[1] for r in v],[r[3] for r in v],'-o',color='#764699')
b.axhline(rows[0][3],ls='--',color='#445873',label='Original at 0 psi')
b.scatter([23.445707],[6.25333],color='#c35712',s=80,zorder=5,label='25% axial extension')
b.legend(loc='lower right');b.set(xlabel='Gauge pressure (psi)',ylabel='Lateral displacement (mm)',title='16 cones at fixed pressure',ylim=(0,8.4))
for ax in (a,b):ax.spines[['right','top']].set_visible(False);ax.grid(alpha=.25);ax.set_axisbelow(True)
fig.text(.04,.055,'Incremental FEM around fixed-pressure equilibria. Lines connect samples and do not resolve snap-through. No tendons or gravity.',fontsize=11)
for ext in ['png','pdf']:fig.savefig('Bend-chart.'+ext,dpi=165)
with open('slices.csv','w') as f:
 w=csv.writer(f);w.writerow(['name','support','time_seconds','grams','layers','warning','near_air_bridge_layers','longest_near_air_bridge_chord_mm','near_air_support_midpoints'])
 for name in ['bellfine','guarded','extra','target16','side','lean','tip']:
  p=Path(name+'-slice');z=json.load(open(p/'result.json'))['sliced_plates'][0]
  with open(p/'plate_1.gcode') as file:head=[next(file) for i in range(8)]
  vals=[]
  if Path(name+'-paths.npz').exists():
   c=np.load(name+'-paths.npz');ok=c['dist']<.45;bridges=ok&(c['p'][:,5]==1)
   vals=[len(np.unique(c['p'][bridges,4])),c['length'][bridges].max(),sum(ok&(c['p'][:,5]==3))]
  w.writerow([name,bool(vals),round(z['main_predication']),head[6].strip().split(':')[-1],head[3].strip().split(':')[-1],z['warning_message'],*vals])
