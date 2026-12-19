from disk import *
import subprocess
import matplotlib.pyplot as plt,matplotlib as mpl
from matplotlib.patches import Circle
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
from scipy.interpolate import interp1d
ink='#112e43';muted='#44617a';red='#bd4418'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':12,'text.color':ink,'axes.labelcolor':muted,'axes.edgecolor':'#aec0ce','axes.spines.top':False,'axes.spines.right':False,'xtick.color':muted,'ytick.color':muted,'axes.axisbelow':True})
f=plt.figure(figsize=(12.8,7.2),dpi=100)
f.text(.05,.918,'Ta2    /    How pressure drives twist',size=22,weight='bold')
f.text(.05,.86,'Free hub    •    Fixed outer rim    •    No applied torque    •    Interpolated quasi-static loading',color=muted)
xx=f.text(.95,.915,'',ha='right',size=19,weight='bold',color=red)
data=np.loadtxt('twist/Ta216.csv',delimiter=',',skiprows=1)[:11]
qs=[];ss=[]
for p in data[:,0]:
 d=np.load('twist/Ta216_%d.npz'%p);qs.append(d['q']);ss.append(d['out'][:,:,1])
R,T=basis(16,96,d['r'],d['t'])
rr=np.linspace(ri,ro,80);th=np.linspace(0,2*np.pi,180)
B,C=basis(16,96,rr,th)
ev=interp1d(data[:,0],qs,axis=0);sv=interp1d(data[:,0],ss,axis=0);val=interp1d(data[:,0],data,axis=0)
a=f.add_axes([.026,.168,.40,.635]);a.axis('off');a.set_aspect('equal');a.set(xlim=(-11.2,11.2),ylim=(-11.2,11.2));a.set_title('Top view   /   Hub marker',weight='bold')
bar=f.add_axes([.435,.227,.012,.519]);f.colorbar(ScalarMappable(norm=Normalize(0,3),cmap='inferno'),cax=bar).set_label('Membrane stress  (MPa)')
b=f.add_axes([.602,.531,.347,.241]);b.set(xlim=(-11,11),ylim=(-3,6),ylabel='Height (mm)',xticks=[-10,-5,0,5,10]);b.set_title('Opposite material radii   /   Side view',weight='bold',size=12);b.grid(color='#e2ebf1')
c=f.add_axes([.602,.175,.347,.217]);c.plot(data[:,1],data[:,2],c=muted,lw=2)
c.set(xlim=(0,4.3),ylim=(0,11),xlabel='Lift (mm)',ylabel='Rotation (°)');c.grid(color='#e2ebf1')
pt,=c.plot([],[],'o',color=red,ms=10)
note=f.text(.225,.117,'',ha='center',size=15,weight='bold')
f.text(.05,.035,'Dotted line marks the initial angle. The hub and outer ring are schematic. Motion is shown at the calculated scale.',color=muted,size=11)
def get(q,R,T):return np.stack([R[0]@x@T[0].T for x in q.transpose(2,0,1)])
def side(q):
 x,y,z=get(q,B,C);return np.r_[x[::-1,90],x[:,0]],np.r_[z[::-1,90],z[:,0]]
b.plot(*side(qs[0]),ls=':',color=muted,lw=1.6);live,=b.plot([],[],c=red,lw=2.6)
a.add_patch(Circle((0,0),ri,fc=ink,ec='white',lw=1,zorder=5))
a.add_patch(Circle((0,0),ro,fc='none',ec=ink,lw=2,zorder=4))
a.plot([0,6],[0,0],c='white',ls=':',lw=2,zorder=7)
needle,=a.plot([],[],color='#6af4ff',lw=3,zorder=6)
h=None
proc=subprocess.Popen(['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgba','-s','1280x720','-r','20','-i','-','-c:v','libx264','-crf','17','-pix_fmt','yuv420p','-movflags','+faststart','twist/Ta2.mp4'],stdin=subprocess.PIPE)
for p in np.r_[np.zeros(9),np.linspace(0,20,121),np.full(30,20.)]:
 if h is not None:h.remove()
 q=ev(p);x,y,z=get(q,R,T);s=sv(p)
 wrap=lambda w:np.c_[w,w[:,0]]
 h=a.pcolormesh(wrap(x),wrap(y),wrap(s),shading='gouraud',cmap='inferno',vmin=0,vmax=3)
 live.set_data(*side(q));dh,phi=val(p)[1:3];pt.set_data([dh],[phi])
 needle.set_data([0,6*np.cos(np.deg2rad(phi))],[0,6*np.sin(np.deg2rad(phi))])
 xx.set_text(f'{p:04.1f} psi');note.set_text(f'{dh:.2f} mm lift     /     {phi:.2f}° rotation')
 f.canvas.draw()
 proc.stdin.write(f.canvas.buffer_rgba())
proc.stdin.close();assert proc.wait()==0
