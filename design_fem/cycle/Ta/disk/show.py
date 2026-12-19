from disk import *
from post import fem
import matplotlib.pyplot as plt, matplotlib as mpl, csv,subprocess
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.patches import Circle
from pathlib import Path
dst=Path('twist')
ink='#122e47';muted='#455e76';blue='#2267a8';red='#c34f21';teal='#007f74'
plt.rcParams.update({'font.size':11,'font.family':'DejaVu Sans','text.color':ink,'axes.labelcolor':muted,'axes.edgecolor':'#a8b9ca','axes.spines.top':False,'axes.spines.right':False,'xtick.color':muted,'ytick.color':muted,'pdf.fonttype':42,'axes.axisbelow':True,'grid.color':'#dee7f0'})
def head(f,title,sub):
 f.text(.047,.928,title,weight='bold',size=21);f.text(.048,.881,sub,color=muted,size=12)
def note(f,s,y=.047):
 f.text(.048,y,s,color=muted,size=10.7)
pdf=PdfPages(dst/'Ta2-study.pdf')
keys=['Ta','Ta2','LH','plain'];labels=['Ta','Ta2','Mirrored Ta2','Radial folds']
D=[np.loadtxt(dst/(key+'16.csv'),delimiter=',',skiprows=1) for key in keys]
with open(dst/'pressure.csv','w') as file:
 wr=csv.writer(file);wr.writerow(['design','phase']+open(dst/'Ta216.csv').readline().lstrip('# ').strip().split(','))
 for name,arr in zip(labels,D):
  for i,row in enumerate(arr):wr.writerow([name,'loading' if i<=10 else 'unloading',*row])
f=plt.figure(figsize=(13,8.5))
head(f,'Ta2   /   Pressure turns the hub through the spiral folds','One L3 diaphragm   •   Free rotation and axial travel   •   No external torque   •   Same 0.72 mm wall and material in all four designs')
ax=f.add_axes([.063,.553,.218,.254]);im=plt.imread(dst/'SpiRob-Ta2-L3.png')
ax.imshow(im);ax.axis('off')
f.text(.304,.759,'3 folds',size=19,weight='bold');f.text(.304,.70,'120° sweep',size=15,weight='bold');f.text(.304,.642,'1.85 mm amplitude',size=12);f.text(.304,.597,'0.85 mm hub rise',size=12)
def graph(x,y,col,lab,lim,ticks,index):
 a=f.add_axes([x,y,.377,.253])
 for i in index:
  z=D[i][:11];a.plot(z[:,0],z[:,col],color=[blue,red,teal,muted][i],marker='o',lw=2.25,ms=4,label=labels[i])
 a.grid();a.set(xlim=(0,20),ylim=lim,xticks=[0,5,10,15,20],xlabel='Gauge pressure (psi)',ylabel=lab)
 a.legend(loc='best',fontsize=9,ncol=2,frameon=True,framealpha=.92)
 return a
a=graph(.57,.556,2,'Hub rotation (°)',(-11.5,11.5),[],[0,1,2,3]);a.get_legend().remove()
a.legend(loc='center left',bbox_to_anchor=(.01,.18),ncol=2,fontsize=8.5)
b=graph(.085,.164,1,'Hub lift (mm)',(0,4.5),[],[0,1])
c=graph(.57,.164,-1,'Tangent stiffness (N mm/rad)',(295,470),[],[0,1])
c.axvspan(3,6,alpha=.11,color=teal)
note(f,'Ta2 turns 3.36 times as far as Ta at 20 psi. Its softest sampled point is 4 psi. The stiffness rises again as the membrane unfolds.',.042)
f.savefig(dst/'summary.png',dpi=155);pdf.savefig(f);plt.close(f)
f=plt.figure(figsize=(13,8.5));head(f,'Pushing the flat annulus past first buckling','Displacement control   •   Rigid hub, fixed rim, no pressure   •   Three independent mesh resolutions   •   Positive torque resists imposed twist')
for j,fn in enumerate(['torque','thin']):
 ar=np.loadtxt(dst/(fn+'.csv'),delimiter=',',skiprows=1)
 a=f.add_axes([.084+j*.49,.519,.381,.267])
 for n,c in zip([16,23,30],[teal,blue,red]):
  s=ar[ar[:,0]==n]
  a.plot(s[:,1],s[:,2],'.-',lw=1.7,color=c,label=f'{n} × {n*5}')
 a.grid();a.set(xlabel='Hub twist (°)',ylabel='Torque (N mm)',xlim=[(35,80),(28,48)][j],ylim=[(245,462),(54,95)][j])
 a.set_title(['0.72 mm   /   Ta wall thickness','0.24 mm   /   Two nominal Z layers'][j],loc='left',weight='bold',pad=12)
 a.axvspan(*[(62,80),(38,48)][j],color='#eedacb',alpha=.44)
 a.legend(loc='upper left',fontsize=9)
for y,ttl,body in [(.392,'Gradual softening is visible before the sharp drop.', ['For the 0.72 mm annulus, the torque slope falls from about 450 N mm/rad at small rotation to 228 N mm/rad over 60–62° on the','finest mesh. At 63°, 66° and 74° respectively, the fine, medium and coarse models exhibit sudden drops. Severe local distortion','and nonconvergent curvature make the shaded range unreliable for predicting a physical instability.']),(.196,'The thin sheet does change its wrinkle count.', ['The 0.24 mm calculation changes from three crests to five or six near 40–43°. In the finest run the torque falls from 78.6 to','76.5 N mm across 39–40°, then rises. The surface folds back in projection near the transition. Contact and material failure are','not modeled. This is a candidate secondary mode, not evidence for a stable, low-torque operating range.'])]:
 f.text(.055,y,ttl,weight='bold',size=14)
 for j,l in enumerate(body):note(f,l,y-.044*(j+1))
pdf.savefig(f);plt.close(f)
def fieldpage(title,subtitle,items,nmax,emax):
 f=plt.figure(figsize=(13,8.5));head(f,title,subtitle)
 for j,(label,x,y,v,e) in enumerate(items):
  pos=.048+j*.257
  f.text(pos+.113,.806,label,ha='center',weight='bold',size=12)
  for row,(s,mx) in enumerate([(v,nmax),(e,emax)]):
   bot=.512-row*.36
   a=f.add_axes([pos,bot,.225,.281]);a.axis('off');a.set_aspect('equal')
   wrap=lambda ar:np.c_[ar,ar[:,0]]
   a.pcolormesh(wrap(x),wrap(y),wrap(s),vmin=0,vmax=mx,cmap='inferno',shading='gouraud',rasterized=True)
   f.text(pos+.112,bot-.02,'Peak  %.1f '%s.max()+['MPa','%'][row],ha='center',color=muted)
   if j==0:f.colorbar(ScalarMappable(norm=Normalize(0,mx),cmap='inferno'),cax=f.add_axes([.842,bot+.025,.015,.23]),extend='max').set_label(['von Mises (MPa)','Principal strain (%)'][row])
 note(f,'Top views. Membrane fields at the midsurface exclude additional bending stresses through the thickness. Peaks are mesh sensitive.',.055)
 note(f,'The imposed-twist fields are for a smooth sheet. The pressure fields use molded corrugations as the stress-free geometry.',.025)
 pdf.savefig(f,dpi=145);plt.close(f)
def pressure(name,p):
 a=np.load(dst/f'{name}16_{p}.npz');q=a['q'];n,m=q.shape[0]-3,q.shape[1]
 R,T=basis(n,m,a['r'],a['t'])
 return np.stack([R[0]@v@T[0].T for v in q.transpose(2,0,1)]),a['out']
items=[]
for key in ['Ta','Ta2','plain']:
 (x,y,z),v=pressure(key,20)
 items.append((labels[keys.index(key)],x,y,v[:,:,1],v[:,:,0]*100))
fieldpage('Pressure loading   /   20 psi','Same stress and strain scales across all three panels. Calculated with a 16 × 96 span mesh.',items,3.5,16)
items=[]
for name,ang,lab in [('n30',45,'0.72 mm   /   45°'),('n30',60,'0.72 mm   /   60°'),('t30',38,'0.24 mm   /   38°')]:
 r,t,z,H,w,v,e=fem('twist/'+name,ang,175,360);items.append((lab,r*np.cos(t),r*np.sin(t),v,e))
fieldpage('Imposed hub rotation   /   Before localization','These large local strains are a warning against relying on a heavily pre-twisted flat membrane.',items,34,140)
f=plt.figure(figsize=(13,8.5));head(f,'Study definition and limitations','Quasi-static numerical predictions for an isolated diaphragm. No print, pressure test or material calibration.')
for i,(ttl,lines) in enumerate([
 ('Geometry',['Radius 2.65–10.70 mm. With u = (r − 2.65)/8.05 and θ in radians, the Ta2 midsurface height in mm relative to the outer rim is','z = 0.85(1 − u) + 1.85 sin²(πu) cos(3θ − 2πu). Positive rotation follows increasing θ. Mirror the sweep to reverse the response.','Ta uses −0.85 mm hub offset, six crests, 0.70 mm amplitude and 66° sweep. The STEP model retains the L3 rims, bore and guides.']),
 ('Mechanics',['Full annulus, cubic spline Kirchhoff–Love shell. Incompressible neo-Hookean membrane with assumed E = 20 MPa, quadratic','change-of-curvature bending and 0.72 mm thickness unless noted. The rim is fixed. Hub tilt is suppressed, with prescribed edge','height gradients. Pressure work includes a rigid closed center disk, representing end thrust through the bore. The CAD bore is open.']),
 ('Checks',['Tangent stiffness comes from ±0.4° perturbations at fixed pressure with axial travel free. At 20 psi, Ta2 rotation is 9.84°, 9.90°','and 9.91° on 12 × 72, 16 × 96 and 22 × 132 spans. Peak Ta2 midsurface strain changes from 12.2% to 14.9%. At zero load the','elastic cycle returns to the initial geometry. This calculation excludes TPU hysteresis, leakage, tendon restraint and surrounding links.']),
 ('Selection',['144 coarse combinations varied wave count, sweep, amplitude, radial bias and initial hub height. Aggressive, tightly curved folds','were set aside. Reversing the selected hub offset gave a consistent rotation direction from the first pressure step. The increase','in rotation includes a change in coupling and a smaller reduction in stiffness. A second snap is not needed to explain the effect.'])]):
 y=.803-i*.20;f.text(.047,y,ttl,size=14,weight='bold')
 for j,line in enumerate(lines):note(f,line,y-.043*(j+1))
pdf.savefig(f);plt.close(f);pdf.close()
