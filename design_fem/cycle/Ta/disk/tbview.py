from disk import *
import matplotlib.pyplot as p,matplotlib as mpl
from matplotlib.collections import PolyCollection
from matplotlib.patches import Circle
from pathlib import Path
D=Path('TB/25');data=np.loadtxt(D/'data.csv',delimiter=',',skiprows=1);data[:,2]*=-1
ink='#172f49';blue='#096bb3';red='#c14d1c'
p.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#91a5b6','text.color':ink,'axes.labelcolor':ink,'xtick.color':ink,'ytick.color':ink,'pdf.fonttype':42})
def plot(ax,j):
 for sl,co,sty,label in [(slice(0,32),blue,'-','Loading'),(slice(31,None),red,'--','Unloading')]:
  ax.plot(data[sl,0],data[sl,j],sty,c=co,lw=2,marker='o' if co==blue else None,ms=3,label=label)
 if j==2:
  for x,col in [(8.625,blue),(4.625,red)]:ax.axvspan(x-.125,x+.125,color=col,alpha=.12)
 ax.grid(alpha=.22);ax.set_xlim(-.1,10.2);ax.set_ylim(bottom=-.01)
 ax.set_title({1:'Hub lift (mm)',2:'Clockwise rotation (°)',5:'Peak principal strain (%)',6:'Peak von Mises stress (MPa)'}[j],loc='left',weight='bold')
def chart():
 fig,axs=p.subplots(2,2,figsize=(11,7));fig.subplots_adjust(left=.07,right=.97,top=.82,bottom=.15,hspace=.42,wspace=.2)
 fig.text(.062,.926,'TB   /   Pressure cycle of the five-pleat diaphragm',fontsize=20,weight='bold')
 fig.text(.063,.87,'Nonlinear shell FEM    •    0.32 mm wall    •    1.50 mm initial rise    •    Outer rim fixed, hub free to lift and twist')
 for a,j in zip(axs.flat,[2,1,5,6]):plot(a,j)
 axs[0,0].legend(frameon=False,loc='lower right')
 for a in axs[1]:a.set_xlabel('Gauge pressure (psi)')
 fig.text(.065,.027,'Mid-surface material fields. Lines join equilibria. The return path excludes TPU viscosity, friction and permanent set.',size=10)
 for ext in ['pdf','png']:fig.savefig('TB/cycle.'+ext,dpi=175)
 p.close(fig)
def render(i):
 obj=np.load(D/f'{i:03}.npz');Q=obj['q'];n,m=Q.shape[:2];r=np.linspace(ri,ro,n-2);t=np.arange(m)*2*np.pi/m
 b,a=basis(n-3,m,r,t);P=np.stack([b[0]@v@a[0].T for v in Q.transpose(2,0,1)],2)
 S=obj['out'].reshape(n-3,3,m,3,6).mean((1,3))
 val,dh,ang=data[i,:3];fig=p.figure(figsize=(12.8,7.2),dpi=100)
 fig.text(.037,.918,'TB   /   Five spiral pleats',size=22,weight='bold')
 fig.text(.038,.86,f'{"LOAD" if i<31 else "PEAK" if i==31 else "VENT"}     {val:.2f} psi       |       {ang+0.00001:.2f}° clockwise       |       {dh+.00001:.2f} mm lift',size=15,color=blue if i<=31 else red)
 for j in range(2):
  ax=fig.add_axes([.014+j*.337,.205,.338,.55]);ax.set_aspect('equal');ax.axis('off');ax.set(xlim=(-12,12),ylim=(-11,12))
  ax.set_title(['Top view   /   Hub direction','Oblique view   /   Lift'][j],size=13,weight='bold')
  def project(x):
   X,Y,Z=x.T;return np.array([X,Y if not j else .68*Y+.733*Z]).T
  B=project(P);C=np.roll(B,-1,1);faces=np.stack([B[:-1],C[:-1],C[1:],B[1:]],2).reshape(-1,4,2)
  order=np.argsort(np.repeat(P[:-1,:,1].ravel(),1)*(-1)+P[:-1,:,2].ravel())
  norm=mpl.colors.Normalize(0,[18,4][j]);cmap=['inferno','viridis'][j];sm=mpl.cm.ScalarMappable(norm,cmap)
  colors=sm.to_rgba((S[:,:,j]*[100,1][j]).ravel()[order])
  ax.add_collection(PolyCollection(faces[order],fc=colors,ec='#ffffff40',lw=.33))
  ax.fill(*B[0].T,color=ink,ec='white',lw=1.2,zorder=5)
  th=np.radians(ang);yy=(1.5+dh)*.733 if j else 0
  ax.plot([0,0],[yy,yy+2.55*(.68 if j else 1)],'--',c='#9eb5c9',lw=1.4,zorder=6)
  ax.plot([0,2.36*np.sin(th)],[yy,yy+2.36*np.cos(th)*(.68 if j else 1)],c='white',lw=2.8,zorder=7)
  if not j:
   ax.plot([0,11*np.sin(th)],[0,11*np.cos(th)],color='white',lw=1,ls=':',zorder=6)
   ax.scatter(11*np.sin(th),11*np.cos(th),color=blue,s=50,zorder=8)
  cb=fig.colorbar(sm,cax=fig.add_axes([.06+.337*j,.165,.245,.018]),orientation='horizontal')
  cb.set_label(['Principal strain (%)','von Mises stress (MPa)'][j])
 for y,j in [(.54,2),(.17,1)]:
  ax=fig.add_axes([.733,y,.235,.235]);plot(ax,j);ax.scatter(val,data[i,j],s=85,c=ink,edgecolors='white',zorder=6)
  if j==1:ax.set_xlabel('Pressure (psi)')
 fig.text(.04,.027,'Quasi-static FEM    /    Actual displacement scale    /    Mid-surface fields    /    Blue loading, orange unloading    /    Playback time is illustrative',size=10)
 fig.savefig(f'TB/f{i:03}.png');p.close(fig)
if __name__=='__main__':
 if len(sys.argv)>1:render(int(sys.argv[1]))
 else:
  chart()
  for i in range(len(data)):render(i)
