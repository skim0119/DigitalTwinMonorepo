from curve import *
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.collections import LineCollection
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
ink='#1B3144';blue='#1169ab';orange='#c14d1c';gray='#50687b';green='#008878'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'text.color':ink,'axes.labelcolor':ink,'axes.edgecolor':'#c7d6df','axes.spines.top':False,'axes.spines.right':False,'axes.titleweight':'bold','axes.titlesize':13,'axes.grid':True,'grid.color':'#e3eaf0','axes.axisbelow':True,'xtick.color':gray,'ytick.color':gray,'pdf.fonttype':42})
root=Path('opt')
def csv(f):return np.loadtxt(f,delimiter=',',skiprows=1)
def folder(n,d=3.3):return next(root.glob(f'v{n}_20_{d}_*'))
v=folder(40);a=csv(v/'data.csv');b=csv(folder(40,3.)/'data.csv');base=csv('freeze/postP/data.csv');fine=csv(root/'fine.csv')
pdf=PdfPages(root/'Ta5-report.pdf')
def page(title,sub):
 global fig
 fig=plt.figure(figsize=(13,8.7));fig.text(.06,.936,title,weight='bold',size=21);fig.text(.06,.889,sub,size=11.7,color=gray)
def done(name,foot):
 fig.text(.06,.047,foot,size=10.5,color=gray,linespacing=1.5);fig.savefig(root/(name+'.png'),dpi=145);pdf.savefig(fig,dpi=170);plt.close(fig)
page('Five crests   /   Low-pressure rotation','A 20° forming twist, 3.3 mm fold amplitude and 0.65 mm initial hub rise give the largest rotation at 1 psi in the final sweep.')
ax=fig.add_axes([.09,.21,.49,.57])
for m,c,lab in [(a,orange,'3.3 mm amplitude, 0.32 mm wall'),(b,blue,'3.0 mm amplitude, 0.36 mm wall'),(base,gray,'Original five crests, 0.24 mm wall')]:
 z=m[:np.argmax(m[:,0])+1];z=z[z[:,0]<=5]
 ax.plot(z[:,0],z[:,2],'-o',color=c,lw=2.4,ms=5,label=lab)
 ax.annotate('%.1f°'%z[-1,2],z[-1,[0,2]],xytext=(8,0),textcoords='offset points',va='center',color=c,weight='bold')
ax.set(xlim=(0,5.7),ylim=(0,22),xlabel='Gauge pressure (psi)',ylabel='Counterclockwise hub rotation (°)',xticks=range(6));ax.legend(frameon=False,loc='lower right',fontsize=10);ax.set_title('Free rotation',loc='left')
ax=fig.add_axes([.657,.21,.295,.57]);M=np.full((4,5),np.nan)
for i,d in enumerate([2.4,2.7,3.,3.3]):
 for j,g in enumerate([20,30,40,50,60]):
  e=fine[(fine[:,0]==g)&(fine[:,1]==d)]
  if len(e):M[i,j]=max(e[:,4])
ax.grid(False);ax.set_facecolor('#edf1f4');ax.imshow(M,origin='lower',cmap='Blues',vmin=4,vmax=9.4)
for (i,j),m in np.ndenumerate(M):ax.text(j,i,('%.2f'%m if m>0 else '—'),ha='center',va='center',color='white' if m>6.6 else ink,weight='bold')
ax.set(xticks=range(5),xticklabels=[20,30,40,50,60],yticks=range(4),yticklabels=[2.4,2.7,3.,3.3],xlabel='Forming angle (°)',ylabel='Fold amplitude (mm)');ax.set_title('Best rotation at 1 psi (°)',loc='left')
fig.text(.665,.755,'0.32 mm wall   /   18 × 90 spans',color=gray)
done('rotation','The map takes the best tested phase profile and rise in each cell. Dashes mark excluded geometries. The curves use 40 × 200 spans for the new shells.\nBelow 0.5 psi the original shell rotates more. Loading and unloading agree within 0.001° at shared points for both new elastic models.')
page('From a twisted annulus to a solid coupon','The 25 mm coupon includes a 5.30 mm solid hub, a flexible annulus and a 1.8 mm radial clamping rim. Both faces are open to inspection.')
import trimesh as tm
m=tm.load(root/'A/Ta5.stl')
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
ax=fig.add_axes([.005,.14,.56,.73],projection='3d');ax.set_axis_off();ax.view_init(35,-63);ax.set_box_aspect([25,25,8],zoom=1.32);ax.set(xlim=(-12.5,12.5),ylim=(-12.5,12.5),zlim=(0,8))
from matplotlib.colors import to_rgb
rgb=np.where((np.linalg.norm(m.triangles_center[:,:2],axis=1)<10.699)[:,None]&(np.linalg.norm(m.triangles_center[:,:2],axis=1)>2.651)[:,None],to_rgb('#53b8cd'),to_rgb('#64778f'))
rgb=rgb*(.48+.52*np.clip(m.face_normals@[-.35,-.52,.78],0,1))[:,None]
ax.add_collection3d(Poly3DCollection(m.triangles,facecolors=rgb,edgecolors='none',rasterized=True))
ax=fig.add_axes([.6,.23,.35,.55])
x,w,k=geom(20,3.3,2.5,.32,.65,401,720)
for i,c in zip([0,23,46],[blue,orange,green]):ax.plot(np.linalg.norm(x[:,i,:2],axis=1),x[:,i,2],c=c,lw=2,label=f'{i/2:g}°')
ax.set(xlabel='Radius (mm)',ylabel='Midplane height (mm)');ax.legend(frameon=False,ncol=3,loc='lower center');ax.set_ylim(-4.7,4.5);ax.set_title('Radial cuts at three azimuths',loc='left')
done('solid','The design retains the dominant five-crest pattern and phase sweep from the formed surface. The radial envelope and phase are smoothed analytically.\nMinimum sampled radius %.3f mm, half-wall 0.160 mm. The closed STL is a standalone diaphragm for a fixture. It contains no pressure chamber or hose fitting.'%(1/k.max()))
page('QIDI Studio   /   Toolpath audit','Q1 Pro   •   0.4 mm nozzle   •   QIDI TPU 95A-HF   •   0.08 mm layers after a 0.20 mm first layer   •   93 layers   •   1.70 g   •   50 min 49 s')
s=np.load(root/'G/path.npz')['S'];sec=np.load(root/'G/section.npz')
for i,z in enumerate([.84,3.48,5.64]):
 ax=fig.add_axes([.056+.314*i,.476,.268,.335]);ax.axis('off');ax.set(aspect='equal',xlim=(-13,13),ylim=(-13,13))
 for flag,c in [(1,'#e99957'),(0,blue)]:
  p=s[(s[:,7]==flag)&(s[:,4]==z)]
  ax.add_collection(LineCollection(p[:,:4].reshape(-1,2,2),colors=c,lw=p[:,6]*6.4,rasterized=True))
 ax.set_title('Z = %.2f mm'%z)
ax=fig.add_axes([.11,.17,.78,.235]);q=sec['m']+sec['sup']*2
ax.imshow(q,aspect='auto',origin='lower',extent=[-11.5,11.5,.12,7.8],cmap=ListedColormap(['white',blue,'#e99957',ink]),vmin=0,vmax=3,interpolation='nearest')
ax.grid(False);ax.set(ylabel='Height (mm)',xlabel='Center section across the coupon (mm)');ax.legend(handles=[Patch(color=blue,label='Part'),Patch(color='#e99957',label='Support')],ncol=2,loc='upper right',frameon=False)
done('paths','No unsupported islands or connected gaps detected at 0.020 mm XY sampling with nominal and 95% bead widths. A 90% trial at 0.025 mm showed a gap.\nSupport is removable from below in principle. TPU may fuse or tear. QIDI logged two wall-direction reversals. Pressure retention requires a physical test.')
page('Membrane stress and strain   /   5 psi','The highest local values depend on mesh resolution. The predicted angle changes much less than the peak strain.')
p=np.load(v/'007.npz');r,t=np.meshgrid(p['r'],p['t'],indexing='ij')
for i in range(2):
 ax=fig.add_axes([.06+i*.455,.405,.37,.395]);ax.axis('off');ax.set_aspect('equal')
 e=p['out'][:,:,1-i]*[1,100][i];im=ax.scatter((r*np.cos(t)).ravel(),(r*np.sin(t)).ravel(),c=e.ravel(),s=1.7,cmap='inferno',vmin=0,rasterized=True)
 ax.set_title(['von Mises stress (MPa)','Max principal strain (%)'][i]);fig.colorbar(im,cax=fig.add_axes([.414+i*.455,.45,.013,.30]));ax.text(0,0,'%.2f'%e.max(),ha='center',va='center',weight='bold')
ax=fig.add_axes([.065,.147,.87,.202]);ax.axis('off')
rows=[]
for n in [24,32,40]:
 y=csv(folder(n)/'data.csv');rows.append([f'{n} × {n*5}',*['%.2f°'%u for u in y[[3,4,7],2]],'%.2f mm'%y[7,1],'%.1f%%'%y[7,5],'%.2f MPa'%y[7,6]])
tab=ax.table(cellText=rows,colLabels=['Spans','1 psi','2 psi','5 psi','Lift at 5 psi','Peak strain','Peak stress'],loc='center',cellLoc='center');tab.scale(1,1.7)
for (i,j),c in tab.get_celld().items():c.set_edgecolor('white');c.set_facecolor('#dce9f4' if not i else '#f2f6fa')
done('mechanics','Material-coordinate maps. Incompressible neo-Hookean membrane, E = 20 MPa, quadratic bending, free concentric hub, clamped rim.\nNo print anisotropy, viscoelasticity, self-contact or damage model. The stress maps exclude bending stress. These loads are simulation inputs only.')
pdf.close()
