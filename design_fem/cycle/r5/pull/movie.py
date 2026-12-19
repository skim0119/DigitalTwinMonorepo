import numpy as np, matplotlib as mpl,matplotlib.pyplot as plt,subprocess,csv
from matplotlib.collections import PolyCollection
from matplotlib.colors import PowerNorm
from matplotlib.cm import ScalarMappable
from scipy.interpolate import interp1d
from matplotlib.colors import LinearSegmentedColormap
ink='#162f45';blue='#2879ad';orange='#dd702e';gray='#536a7c'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'text.color':ink,'axes.labelcolor':gray,'axes.edgecolor':'#b8c8d2','axes.spines.top':False,'axes.spines.right':False,'xtick.color':gray,'ytick.color':gray,'axes.titlecolor':ink,'axes.axisbelow':True})
labels='L1 J12 L2 J23 L3 J34 L4 J45 L5'.split()
cmap=LinearSegmentedColormap.from_list('stress',['#192848','#205b92','#1b9da3','#b1d67c','#ffbe43','#ef622f','#ab1034'])
fig=plt.figure(figsize=(16,10),dpi=100)
ds=[dict(np.load('fine_%s.npz'%p)) for p in [0,20]]
def measures(d):
 angle=np.unwrap(np.deg2rad(d['angle']),axis=1)*180/np.pi
 return angle[:,-1],np.diff(angle,axis=1),np.diff(d['X'][d['ii'].ravel(),1])
with open('bending.csv','w') as file:
 w=csv.writer(file);w.writerow(['psi','kgf','tip_deg','peak_VM_MPa','peak_principal_strain_pct']+[l+'_deg' for l in labels]+[l+'_deg_per_mm' for l in labels])
 for p,d in zip([0,20],ds):
  a,b,l=measures(d);print(p,a[-1],b[-1],b[-1]/l,b[-1,::2].sum()/b[-1].sum(),d['peak'][-1])
  for i,t in enumerate(d['load']):w.writerow([p,t,a[i],d['peak'][i,0],100*d['peak'][i,1],*b[i],*(b[i]/l)])
  for j in [0,1]:
   k,s=np.unravel_index(d['field'][-1,:,:,j].argmax(),d['field'][-1,:,:,j].shape)
   print(j,d['X'][d['tri'][k]].mean(0),s)
def setup(mode):
 fig.clear()
 fig.text(.046,.944,'R5    /    Where does SpiRob bend?',size=23,weight='bold')
 fig.text(.047,.905,'Five links   •   Hose end fixed at left   •   One tendon pulled through ten guides   •   True deformation scale',color=gray,size=13)
 val=fig.text(.954,.94,'',ha='right',size=19,weight='bold',color='#90385c')
 norm=PowerNorm(.52,0,[8,40][mode])
 cb=fig.colorbar(ScalarMappable(norm,cmap),cax=fig.add_axes([.328,.821,.344,.016]),orientation='horizontal',ticks=[[0,.25,1,2,4,6,8],[0,1,5,10,20,30,40]][mode])
 cb.ax.set_title(['von Mises stress  (MPa)','Maximum principal engineering strain  (%)'][mode],size=12)
 artists=[]
 for j,d in enumerate(ds):
  left=.058+j*.496
  ax=fig.add_axes([left,.345,.405,.419]);ax.set(xlim=(-6,131),ylim=(-22,82),aspect='equal',xticks=np.arange(0,121,20),yticks=np.arange(-20,81,20))
  ax.set_ylabel('Lateral position (mm)');ax.grid(color='#e7edf1')
  fig.text(left+(.404 if j else 0),.818,['Vented   /   0 psi','Pressurized   /   20 psi'][j],ha='right' if j else 'left',weight='bold',size=16)
  text=fig.text(left,.773,'',size=12)
  X=d['X'];tri=d['tri'][:,[0,3,1,4,2,5]]
  pc=PolyCollection([],cmap=cmap,norm=norm,lw=.28,edgecolors='face',antialiased=True,zorder=2);ax.add_collection(pc)
  line,=ax.plot([],[],color='#de1460',lw=1.9,marker='o',ms=4,mec='white',mew=.6,zorder=4)
  bar=fig.add_axes([left,.108,.405,.159]);bar.set(ylim=(0,21),xticks=np.arange(9),xticklabels=labels,yticks=[0,5,10,15,20],ylabel='Rotation (°)')
  bar.grid(axis='y',color='#e6ebef')
  bars=bar.bar(np.arange(9),np.zeros(9),color=([blue,orange]*5)[:9],width=.68)
  nums=[bar.text(i,0,'',ha='center',size=10) for i in range(9)]
  a,b,l=measures(d)
  fun=[interp1d(d['load'],v,axis=0,copy=False) for v in [d['q'],d['field'][:,:,:,mode],d['path'],a,b,d['peak'][:,mode]]]
  artists.append((pc,line,text,bars,nums,fun,tri))
 fig.text(.5,.29,'Axial position (mm)     •     Pink line shows the tendon path',ha='center',color=gray)
 fig.text(.048,.04,'L  =  body',color=blue,weight='bold');fig.text(.143,.04,'J  =  joint between links',color=orange,weight='bold')
 fig.text(.955,.04,'Quasi-static reduced FEM   •   Estimated TPU properties   •   Color scale expands low values',ha='right',color=gray)
 def draw(t):
  val.set_text(f'Tendon pull    {t:.3f} kgf')
  for pc,line,text,bars,nums,fun,tri in artists:
   q,field,path,tip,b,peak=[g(t) for g in fun]
   x,y,A,B,C=q.reshape(-1,5).T
   pc.set_verts(np.vstack([np.c_[y+s*B,x+s*A][tri] for s in [1,-1]]))
   factor=[1,100][mode];pc.set_array(field.T.ravel()*factor)
   line.set_data(np.r_[0,path[:,1]],np.r_[15,path[:,0]])
   text.set_text(f'Tip rotation   {tip:.1f}°       |       Peak   {factor*peak:.2f} '+['MPa','%'][mode])
   for h,v,n in zip(b,bars,nums):v.set_height(h);n.set_y(h+.4);n.set_text(f'{h:.1f}')
 return draw
for mode in [1,0]:
 draw=setup(mode);draw(.1);fig.savefig(['stress.png','strain.png'][mode],dpi=125)
proc=subprocess.Popen(['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgba','-s','1600x1000','-r','20','-i','-','-c:v','libx264','-crf','16','-pix_fmt','yuv420p','-movflags','+faststart','R5-tendon.mp4'],stdin=subprocess.PIPE)
for t in np.r_[np.zeros(12),np.linspace(0,.1,141),np.full(53,.1)]:
 draw(t);fig.canvas.draw();proc.stdin.write(fig.canvas.buffer_rgba())
proc.stdin.close();assert proc.wait()==0
