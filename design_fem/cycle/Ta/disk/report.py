from post import *
import matplotlib.pyplot as plt,matplotlib as mpl,csv
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.collections import PolyCollection
from scipy.interpolate import BSpline
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
ink='#132f48';gray='#465e73';blue='#13679c';red='#c25124';teal='#008575'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'text.color':ink,'axes.labelcolor':gray,'axes.edgecolor':'#b2c5d4','axes.spines.top':False,'axes.spines.right':False,'xtick.color':gray,'ytick.color':gray,'pdf.fonttype':42,'axes.axisbelow':True})
pdf=PdfPages('Ta-shell.pdf')
def heading(a,b):
 f=plt.figure(figsize=(14,9));f.text(.044,.932,a,size=21,weight='bold');f.text(.045,.887,b,color=gray,size=12);return f
def polar(ax,r,t,z,mx,cmap='RdBu_r',signed=True):
 x,y=[np.column_stack([v,v[:,0]]) for v in [r*np.cos(t),r*np.sin(t)]]
 ax.pcolormesh(x,y,np.column_stack([z,z[:,0]]),shading='gouraud',cmap=cmap,vmin=-mx if signed else 0,vmax=mx,rasterized=True)
 ax.axis('off');ax.set_aspect('equal');ax.set_xlim(-10.9,10.9);ax.set_ylim(-10.9,10.9)
 for radius in (ri,ro):ax.add_patch(plt.Circle((0,0),radius,fc='none',ec=ink,lw=.55))
def bar(f,y,mx,label,cmap='RdBu_r',signed=True):
 a=f.add_axes([.854,y,.014,.237]);f.colorbar(ScalarMappable(norm=Normalize(-mx if signed else 0,mx),cmap=cmap),cax=a,extend='both' if signed else 'max').set_label(label)
def ring(n=160,m=390):
 return np.meshgrid(np.linspace(ri,ro,n),np.arange(m)*2*np.pi/m,indexing='ij')
r,t=ring()
ref=[r,t,*ta(r,t),r]
A=fem('check72');B=fem('m72-4')
models=[ref,A,B];titles=['Ta   /   6 crests','Shell   /   3 crests','Shell   /   4 crests']
f=heading('Does a twisted disk reproduce Ta?','Flat annulus   •   0.72 mm thick   •   Outer rim fixed   •   45° imposed hub rotation   •   No pressure   •   Same scale in each row')
for j,(r,t,z,H,w,*_) in enumerate(models):
 x=.024+j*.27
 f.text(x+.131,.817,titles[j],ha='center',weight='bold',size=14)
 for idx,(v,mx) in enumerate([(z,.70),(H,.75)]):
  y=.516-idx*.36
  polar(f.add_axes([x,y,.262,.285]),r,t,v,mx)
  st=f'Peak   {abs(v).max():.2f} mm' if not idx else f'RMS   {rms(v,w):.3f} mm⁻¹'
  f.text(x+.131,y-.025,st,ha='center',color=gray)
 print(titles[j],z.max(),r[z.argmax()//z.shape[1],z.argmax()%z.shape[1]],rms(H,w),abs(H).max())
bar(f,.535,.7,'Height (mm)');bar(f,.174,.75,'Mean curvature (mm⁻¹)')
f.text(.045,.064,'Ta shows the original analytical corrugation with its shallow conical baseline removed. Red and blue show opposite signs.',color=gray)
f.text(.045,.032,'Shell orientations are arbitrary. Curvature colors saturate at ±0.75 mm⁻¹. RMS values use the full field and projected area weights.',color=gray)
f.savefig('comparison.png',dpi=155);pdf.savefig(f,dpi=170);plt.close(f)
# Angular harmonic fit vs radius using cubic splines with clamped zeros
def fit(model,k):
 r,t,z,H,w=model[:5];K=knots(14);fn=BSpline(K,np.eye(17)[:,2:-2],3)
 X=fn(r.ravel());X=np.hstack([X*np.cos(k*t.ravel()[:,None]),X*np.sin(k*t.ravel()[:,None])])
 p=np.linalg.solve((X.T*w.ravel())@X,X.T@(w*z).ravel())
 def pred(r,t):
  co=np.cos(k*t);si=np.sin(k*t)
  spl=BSpline(K,np.vstack([np.zeros((2,2)),p.reshape(2,-1).T,np.zeros((2,2))]),3)
  a,b=spl(r).transpose(2,0,1);da,db=spl(r,1).transpose(2,0,1);ea,eb=spl(r,2).transpose(2,0,1)
  v=a*co+b*si;xr=da*co+db*si;xt=k*(b*co-a*si)/r
  rr=ea*co+eb*si;rt=k*(db*co-da*si)/r-xt/r;tt=xr/r-k*k*v/r**2
  he=((1+xt**2)*rr-2*xr*xt*rt+(1+xr**2)*tt)/(2*(1+xr**2+xt**2)**1.5)
  return v,he,a,b
 v,he,_,_=pred(r,t)
 print(k,'fit height and curvature',corr(z,v,w),corr(H,he,w),'rmse',rms(z-v,w),rms(H-he,w),'Ta error',rms(z-ta(r,t)[0],w),rms(H-ta(r,t)[1],w))
 R,T=ring(190,1);_,_,a,b=pred(R,T)
 amp=np.hypot(a,b)[:,0];phase=np.unwrap(np.arctan2(b[:,0],a[:,0]))/k
 phase-=phase[94]
 print('max amp',amp.max(),R[amp.argmax()],np.rad2deg(phase[[10,40,94,160]]))
 return R[:,0],amp,np.rad2deg(phase)
f=heading('Fold geometry   /   Where the shapes differ','Each curve traces the dominant spiral wave. The radial fits use the deformed positions of the shell nodes and interpolated surface points.')
ax=f.add_axes([.076,.46,.391,.32]);bx=f.add_axes([.562,.46,.39,.32])
with open('profiles.csv','w') as fp:
 wr=csv.writer(fp);wr.writerow(['model','crests','radius_mm','amplitude_mm','crest_phase_relative_deg'])
 for j,k in enumerate([6,3,4]):
  R,amp,phase=fit(models[j],k)
  wr.writerows(zip([titles[j]]*len(R),[k]*len(R),R,amp,phase))
  ok=amp>.025
  for a,x,y in [(ax,R,amp),(bx,R[ok],phase[ok])]:a.plot(x,y,c=[gray,blue,red][j],lw=2.5,label=titles[j],ls='--' if j==0 else '-')
for a,lab in [(ax,'Amplitude (mm)'),(bx,'Crest angle relative to midspan (°)')]:
 a.set(xlabel='Current radius (mm)',ylabel=lab,xlim=(2.65,10.7));a.grid(color='#e1eaf0')
f.legend(*ax.get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.5,.862),ncol=3,frameon=False)
f.text(.055,.33,'The largest folds move toward the hub',weight='bold',size=15)
f.text(.055,.278,'Ta places its maximum amplitude at 6.68 mm. The two simulated patterns peak near 5 mm. Their crests turn rapidly near the hub,',size=12)
f.text(.055,.242,'then straighten toward the rim. Ta uses a constant angular sweep per millimeter. Angles are hidden below 0.025 mm amplitude.',size=12)
f.text(.055,.166,'The 66° sweep describes Ta’s geometry. It is independent of the 45° rotation imposed here. Rotating the entire pattern cannot',size=12)
f.text(.055,.13,'reconcile three or four waves with six. A radial amplitude and phase fit can capture the dominant wave of each simulated branch.',size=12)
f.text(.055,.051,'Profiles are descriptive fits to the simulated shapes. They do not predict torque or pressure-driven rotation.',color=gray)
pdf.savefig(f);plt.close(f)
f=heading('Thickness sensitivity   /   Twist applied in 5° steps','Smooth disk, no preferred wave count. Both control meshes were started with small random perturbations.')
ax=f.add_axes([.085,.474,.53,.338])
with open('twist.csv','w') as file:
 wr=csv.writer(file);wr.writerow(['mesh','thickness_mm','rotation_deg','peak_abs_height_mm','dominant_crest_count','rms_H_per_mm','max_membrane_MPa','max_inplane_or_thickness_strain_pct','energy_mJ'])
 for h,col in zip([24,72,84],[teal,blue,red]):
  for name in ['fine','check']:
   angs=np.arange(5,36 if h==24 else 51,5);pv=[]
   for ang in angs:
    r,t,z,H,w,vm,st=fem(name+str(h),ang,96,230)
    assert w.min()>0
    mode=np.linalg.norm(np.fft.rfft(z,axis=1),axis=0).argmax() if abs(z).max()>.01 else 0
    pv.append(abs(z).max())
    wr.writerow([name,h*.01,ang,pv[-1],mode,rms(H,w),vm.max(),st.max(),float(np.load(f'{name}{h}_{ang}.npz')['energy'])])
   ax.plot(angs,pv,'o-' if name=='check' else '--',color=col,label=f'{h*.01:.2f} mm' if name=='check' else None,ms=4.5)
ax.grid(color='#d9e4ec');ax.set(xlabel='Imposed rotation (°)',ylabel='Peak absolute height (mm)',ylim=(-.02,.85),xlim=(0,51));ax.legend(frameon=False,loc='upper left')
for i,s in enumerate(['Saved QIDI settings','0.4 mm nozzle, 0.12 mm layer height','0.42 mm outer, 0.45 mm inner line width','','0.24 mm = two nominal Z layers','0.72 mm = Ta design thickness','0.84 mm = two 0.42 mm line widths','','These dimensions do not guarantee','two continuous paths in a sloped wall.']):
 f.text(.658,.795-i*.035,s,weight='bold' if i==0 else 'normal',color=ink if i==0 else gray)
for i,s in enumerate(['The 0.24 mm sheet wrinkles first. Its high-twist response is sensitive to the mesh and the initial perturbation. The plot stops at 35°','for that sheet because the two runs later diverge and the refined solution folds back in projection at 45°. Contact was not included.','','At 45°, the 0.72 mm and 0.84 mm random-start runs both give three crests. Four-crest solutions are also accessible. At 0.72 mm,','three and four crests store 133.37 and 133.06 mJ respectively. A five-crest seed also gave a local solution at 134.17 mJ.','','Dashed curves use 18 × 96 spline spans. Solid curves use 25 × 132. Their near overlap applies to the displayed range only.']):
 f.text(.06,.337-.041*i,s,size=11)
pdf.savefig(f);plt.close(f)
for choice in [[('check72',45),('m72-4',45),('check84',45)],[('check24',30),('check72',30),('check84',30)]]:
 f=heading(f'Midsurface fields   /   {choice[0][1]}° hub rotation','Nonlinear membrane response only   •   Thickness-direction bending stress is excluded   •   Same color scale within each row')
 for j,(name,ang) in enumerate(choice):
  r,t,z,H,w,vm,st=fem(name,ang)
  x=.024+j*.27
  f.text(x+.131,.812,f'{int(name[5:] if name.startswith("check") else 72)/100:.2f} mm   /   '+(f'{np.linalg.norm(np.fft.rfft(z,axis=1),axis=0).argmax()} crests' if z.max()>.01 else 'flat'),ha='center',weight='bold',size=13)
  for idx,(v,mx) in enumerate([(vm,24),(st,105)]):
   y=.516-idx*.36
   polar(f.add_axes([x,y,.262,.285]),r,t,v,mx,'magma',False)
   f.text(x+.131,y-.025,f'Sampled peak   {v.max():.1f} '+['MPa','%'][idx],ha='center',color=gray)
 bar(f,.535,24,'von Mises stress (MPa)','magma',False);bar(f,.174,105,'Max. principal strain (%)','magma',False)
 f.text(.045,.064,'Large local stretches appear at the restrained hub. Sampled peaks depend on the idealized clamp, material law and spatial resolution.',color=gray)
 f.text(.045,.032,'These fields describe imposed twisting of a smooth disk. They cannot establish an allowable twist or predict failure of a printed membrane.',color=gray)
 pdf.savefig(f,dpi=150);plt.close(f)
f=heading('Methods and checks','Geometry comparison only   /   No pressure, tendon tension, twisting torque target or printing operation')
for i,(head,lines) in enumerate([
 ('Model',['Cubic C² tensor-product B-spline Kirchhoff–Love shell. The full annulus spans radii 2.65–10.70 mm with a periodic angular basis.','The outer edge is fixed. The hub rotates clockwise with zero axial travel. Both edges hold zero out-of-plane slope on the flat disk.','An incompressible neo-Hookean plane-stress membrane uses assumed E = 20 MPa. Bending is quadratic in the change of the','second fundamental form with ν = 0.5. No contact, plasticity, time dependence, layer anisotropy or initial prestress is modeled.']),
 ('Equilibrium and sensitivity',['Energy minimization uses L-BFGS and 3 × 3 Gauss points per span. The random-start path adds 0.001 mm RMS perturbations at each','step. Separate runs seeded 2–6 waves. Local minima are possible. No full stability or global minimum proof is implied.','At 45°, refining the three-crest solution changed peak height from 0.683 to 0.684 mm. A separate smooth cone with Ta’s slope','of 0.106 also gave a dominant three-crest mode at 45°. An exact printed hub may change both the mode and its onset.']),
 ('Curvature and shape fit',['Mean curvature H = (κ₁ + κ₂)/2 comes from first and second derivatives of the deformed surface. The Ta reference is the generating','equation with its baseline slope removed, not a scan of the manufactured surface. RMS averages use projected area.','The fitted harmonic is z = a(r) cos(nθ) + b(r) sin(nθ), with cubic radial splines and zero endpoint values and slopes. This is an','in-sample reconstruction, not a new mechanics prediction. The radial profiles are supplied separately.']),
 ('Interpretation',['At 45°, Ta height RMS error is 0.422 mm against the three-crest solution and 0.383 mm against four. The signed mean curvature','RMS errors are 0.319 and 0.337 mm⁻¹. Refitting the dominant harmonic reduces them to 0.048 and 0.063 mm⁻¹ respectively.','A twisted disk and a molded spiral at zero stress have different reference metrics. The twist test does not measure pneumatic actuation.'])]):
 y=.806-.201*i;f.text(.047,y,head,size=14,weight='bold')
 for j,l in enumerate(lines):f.text(.047,y-.04*(j+1),l,size=10.8,color=gray)
pdf.savefig(f);plt.close(f);pdf.close()
