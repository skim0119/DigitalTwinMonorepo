from pathlib import Path
import csv,sys,pickle,numpy as np
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
sys.path.insert(0,'../folds')
exec('def fields'+Path('viz.py').read_text().split('def fields')[1].split('def colors')[0])
ink='#16354b';muted='#496479';blue='#135fb4';orange='#d04d17'
plt.rcParams.update({'font.size':11,'font.family':'DejaVu Sans','axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#abc0cf','axes.labelcolor':muted,'text.color':ink,'xtick.color':muted,'ytick.color':muted,'pdf.fonttype':42,'axes.axisbelow':True})
def read(folder):
 d=np.genfromtxt(folder+'/states.csv',delimiter=',',names=True,dtype=None,encoding='utf8')
 assert d['valid_section'].all() and d['phase'][-1]=='vented'
 return d
def split(d):
 a=np.where(d['phase']=='inflate')[0][-1];b=np.where(d['phase']=='deflate')[0][0]-1;c=np.where(d['phase']=='deflate')[0][-1]
 return d[:a+1],d[b:c+1],d[c:],b
def interpolate(d,p):
 a,b,c,_=split(d)
 return np.interp(p,a['psi'],a['travel_mm']),np.interp(p,b['psi'][::-1],b['travel_mm'][::-1])
folders=['r5/dyn','ca/Caf','ca/R5s','ca/Cas']
data=list(map(read,folders))
names=['R5','Ca']*2
L=94.77982
p=np.linspace(0,20,2001)
with open('ca/stroke.csv','w') as ff,open('ca/cycles.csv','w') as raw:
 w=csv.writer(ff);w.writerow(['design','rate_psi_s','psi','load_mm','unload_mm','load_pct','unload_pct'])
 z=csv.writer(raw);z.writerow(['design','rate_psi_s',*data[0].dtype.names[:23]])
 for i,d in enumerate(data):
  rate=[40,10][i//2]
  a,b,c,k=split(d);up,dn=interpolate(d,p)
  print(names[i],rate,'at 5 10 15 20',up[500::500],dn[500::500],'25%',np.interp(L/4,up,p),'hold',b[0]['travel_mm'],'vent',c['travel_mm'][[0,-1]],'min',c['travel_mm'].min(),'maxgap',abs(up-dn).max(),'abs area',np.trapezoid(abs(up-dn),p),'peak',d['strain_max_pct'].max(),d['vonMises_MPa'].max(),'hold peak',b[0]['strain_max_pct'],b[0]['vonMises_MPa'])
  w.writerows([names[i],rate,x,y,v,100*y/L,100*v/L] for x,y,v in zip(p,up,dn))
  z.writerows([names[i],rate,*list(row)[:23]] for row in d)
  if i<2:
   du,dd=interpolate(read(['ca/R5','ca/Cam'][i]),p)
   print('mesh diff',max(abs(up-du).max(),abs(dn-dd).max()))
pdf=PdfPages('ca/R5-Ca.pdf')
for rate in [40,10]:
 f,axes=plt.subplots(2,2,figsize=(13,8.5),gridspec_kw={'height_ratios':[1.45,1]})
 f.subplots_adjust(left=.08,right=.966,bottom=.145,top=.81,wspace=.18,hspace=.38)
 f.text(.045,.931,'Five-link SpiRob   /   Pressure versus stroke',size=21,weight='bold')
 f.text(.046,.884,f'Nonlinear axisymmetric FEM    •    {rate} psi/s up and down    •    0.16 s at 20 psi    •    94.78 mm at rest',color=muted)
 f.legend(handles=[Line2D([],[],lw=2.7,c=blue,label='Loading'),Line2D([],[],lw=2.5,c=orange,ls='--',label='Unloading')],loc='upper right',bbox_to_anchor=(.977,.97),ncol=2,frameon=False)
 for j in [0,1]:
  d=data[j+(2 if rate==10 else 0)];a,b,c,k=split(d)
  for row,ax in enumerate(axes[:,j]):
   ax.set_xlim(0,[20,3][row]);ax.set_ylim(-1,[90,45][row])
   ax.set_xticks(np.arange(0,20.1,2) if not row else np.arange(0,3.1,.5))
   ax.set_yticks(np.arange(0,91,10) if not row else np.arange(0,46,5))
   ax.grid(color='#e3ebef')
   ax.axhline(L*.25,ls=':',lw=1.6,color='#537469')
   ax.fill_between(p,*interpolate(d,p),color='#e8d7b3',alpha=.62)
   ax.plot(a['psi'],a['travel_mm'],color=blue,lw=2.8)
   ax.plot(b['psi'],b['travel_mm'],color=orange,lw=2.1,ls=(0,(4,2.6)))
   if not j:ax.set_ylabel('Axial stroke (mm)')
   if row:
    ax.set_title('Low-pressure detail',loc='left',fontsize=11,color=muted,pad=7)
    ax.set_xlabel('Gauge pressure (psi)')
   else:
    ax.set_title(['R5    /    One diaphragm per link','Ca    /    Four diaphragms per link'][j],loc='left',weight='bold',pad=10)
    s=b['travel_mm'][0]
    ax.text(.045,.85,f'{s:.1f} mm  ·  {100*s/L:.1f}% at 20 psi',transform=ax.transAxes,weight='bold',size=12)
    ax.text(.045,.749,f'At vent onset of zero pressure    {c["travel_mm"][0]:.1f} mm'.replace('At vent onset of zero pressure','At first return to 0 psi'),transform=ax.transAxes,color=muted,size=10)
 f.text(.047,.057,'Dotted line = 25% extension (23.7 mm). Shading shows the gap between ramps. Zero-pressure settling is excluded from the curves.',color=muted,fontsize=10.5)
 f.text(.047,.026,'Assumed TPU properties and damping. The loop includes inertia and damping. Printed-material hysteresis has not been measured.',color=muted,fontsize=10.5)
 f.savefig(f'ca/stroke-{rate}.png',dpi=165);pdf.savefig(f);plt.close(f)
f,axs=plt.subplots(2,2,figsize=(13,8.5));f.subplots_adjust(top=.80,bottom=.26,hspace=.46,wspace=.20,left=.08,right=.96)
f.text(.05,.924,'After venting   /   Return toward the initial length',size=20,weight='bold')
f.text(.05,.87,'Zero time marks the end of the pressure ramp. Negative stroke means transient compression.',color=muted)
for i,d in enumerate(data):
 ax=axs.flat[i];q=split(d)[2]
 ax.plot((q['time_s']-q['time_s'][0])*1000,q['travel_mm'],c=orange,lw=2)
 ax.axhline(0,c=ink,lw=.9);ax.grid(color='#dee7ef')
 ax.set(xlim=(0,320),ylim=(-6,11),xticks=np.arange(0,321,40))
 ax.set_title(f'{names[i]}    /    {[40,10][i//2]} psi/s',loc='left',weight='bold')
 if i%2==0:ax.set_ylabel('Stroke (mm)')
 if i>=2:ax.set_xlabel('Time after venting (ms)')
 ax.text(.98,.81,f'Final stroke    {q["travel_mm"][-1]:+.3f} mm',ha='right',transform=ax.transAxes)
f.text(.05,.164,'Model assumptions',weight='bold',size=13)
f.text(.05,.117,'Five links, fixed inlet, sealed tip, no tendon load. Each Ca link has four nominal 0.72 mm walls and three connected pressure spaces.\nUniform prescribed pressure. The model omits flow restrictions, leakage, gravity, print anisotropy, tendon holes and non-axisymmetric buckling.',size=10.6)
f.text(.05,.06,'Compressible neo-Hookean TPU, E = 20 MPa, ν = 0.47, density 1,200 kg/m³. Assumed Rayleigh damping C = 35 M + 0.000060 K₀ in SI time units.\nHHT-α = −0.10. No self-intersection detected in the sampled sections. No contact forces, viscoelasticity or permanent set modeled.',size=10.6,color=muted)
pdf.savefig(f);plt.close(f)
for off in [0,2]:
 f=plt.figure(figsize=(13,8.5));f.text(.05,.927,'At 20 psi   /   Stress and strain after the hold',size=21,weight='bold')
 f.text(.05,.878,f'{[40,10][off//2]} psi/s ramp   •   Longitudinal sections at the same scale   •   Inlet left, sealed tip right   •   True deformation',color=muted)
 for j in [0,1]:
  folder=folders[off+j];d=data[off+j];k=split(d)[3]
  m=pickle.load(open(folder+'/fem.pkl','rb'))
  u=np.memmap(folder+'/u.f32',dtype='f',mode='r').reshape(-1,*m.X.shape)[k].astype(float)
  strain,vm=fields(u,slice(None))
  tri=(m.ids[:,::2]//2)[:,[0,3,1,4,2,5]]
  pts=(m.X+u)[tri][:,:,::-1];verts=np.concatenate([pts,pts*[1,-1]])
  for h,(v,limit,unit) in enumerate([(vm,9,'MPa'),(strain,45,'%')]):
   ax=f.add_axes([.06,.687-.373*h-.148*j,.758,.14])
   pc=PolyCollection(verts,cmap='turbo',edgecolors='face',lw=.22,rasterized=True);pc.set_array(np.tile(v,2));pc.set_clim(0,limit);ax.add_collection(pc)
   ax.set(xlim=(-2,180),ylim=(-20,20),aspect='equal');ax.axis('off')
   f.text(.048,.739-.373*h-.148*j,names[j],weight='bold',size=13)
   f.text(.835,.739-.373*h-.148*j,f'{v.max():.2f} {unit}',weight='bold')
   if j==0:
    f.text(.05,.818-.373*h,['von Mises stress (MPa)','Maximum principal engineering strain (%)'][h],weight='bold',size=13)
    f.colorbar(pc,cax=f.add_axes([.935,.548-.373*h,.013,.25]))
 f.text(.05,.083,'Values are element maxima over integration points. Local peaks depend on corner radii and mesh size.',color=muted)
 f.text(.05,.042,'These are idealized stress and strain predictions. They do not establish a pressure rating for the printed part.',color=muted)
 pdf.savefig(f,dpi=180)
 if off==0:f.savefig('ca/fields.png',dpi=155)
 plt.close(f)
pdf.close()
