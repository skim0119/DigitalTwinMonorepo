import numpy as np
from contact import Arm
from PIL import Image,ImageDraw,ImageFont
import subprocess,sys
from matplotlib import font_manager
from functools import lru_cache
@lru_cache(None)
def font(sz,bold):
 return ImageFont.truetype(font_manager.findfont(font_manager.FontProperties(family='DejaVu Sans',weight='bold' if bold else 'normal')),sz*2)
ink='#152e49';red='#c54c19';blue='#116baf';grey='#486078';line='#deE6ef'
W,H=1500,940
class Frame:
 def __init__(self,psi):
  self.m=m=Arm(psi)
  m0=np.load('run%g-0.1.npz'%psi)
  self.q=m0['q'];self.tt=m0['data'][:,1]
  self.start=m.route(self.q[0])[0]
  a=m.a;X=a['X'];Y=a['Y']
  adj={}
  for i,k,j in a['bd']:
   adj.setdefault(i,[]).append(j);adj.setdefault(j,[]).append(i)
  seq=[a['seq'][0],a['seq'][2]]
  while seq[-1]!=seq[0]:
   seq.append(next(j for j in adj[seq[-1]] if j!=seq[-2]))
  self.r,self.z=Y[seq].T
  self.h=np.r_[0,m.a['rows'][:,3]]
  self.label=('%g'%round(psi,2))+' psi'
 def draw(self,x0,tt):
  def px(x):return x0+116+1.61*x
  def py(z):return 751-1.61*z
  label(x0+250,133,self.label,25,ink,True,'mm')
  for i in range(0,351,50):
   rule([(x0+53,py(i)),(x0+470,py(i))],line)
   if x0==0: label(42,py(i),str(i),15,grey,False,'rm')
  for i in range(0,201,100):
   rule([(px(i),py(0)),(px(i),py(350))],line)
   label(px(i),py(0)+19,str(i),15,grey,False,'mm')
  m=self.m;j=np.searchsorted(self.tt,tt).clip(1,len(self.tt)-1)
  a=(tt-self.tt[j-1])/(self.tt[j]-self.tt[j-1]);q=self.q[j-1]*(1-a)+self.q[j]*a
  x,z,al,tip=m.shape(q)
  # Interpolate the pressure-section outlines between moving guide stations.
  cx,cz,phi=[np.interp(self.z,self.h,t) for t in (np.r_[0,x],np.r_[0,z],np.r_[0,al])]
  excess=np.maximum(self.z-self.h[-1],0)
  cx+=excess*np.sin(phi);cz+=excess*np.cos(phi)
  for s in [-1,1]:
   xx=px(cx+s*self.r*np.cos(phi));yy=py(cz-s*self.r*np.sin(phi))
   d.polygon(list(zip((2*xx).astype(int),(2*yy).astype(int))),fill='#afc6d8',outline='#395871',width=2)
  for k,colour in [(3,blue),(0,red)]:
   path=m.paths(q)[k];rule(list(zip(px(path[:,0]),py(path[:,1]))),colour,2)
   xx,yy=2*px(path[-1,0]),2*py(path[-1,1])
   d.ellipse([xx-7,yy-7,xx+7,yy+7],fill=colour)
  rule([(px(-19),751),(px(19),751)],ink,4)
  lens=m.route(q)[0]
  label(x0+250,812,'%.0f° total bend'%abs(np.rad2deg(al[-1])),22,ink,True,'mm')
  label(x0+250,850,'%.1f mm pull'%abs(self.start[0]-lens[0]),18,red,True,'rm')
  label(x0+258,850,'·   %.1f mm payout'%abs(lens[3]-self.start[3]),18,blue,True,'lm')
def label(x,y,t,sz,col=ink,bold=False,anchor='lm'):
 d.text((2*x,2*y),t,fill=col,font=font(sz,bold),anchor=anchor)
def rule(pts,col,w=1):
 d.line([(int(x*2),int(y*2)) for x,y in pts],fill=col,width=w*2,joint='curve')
frames=[Frame(p) for p in [0,23.445707,40]]
def render(tt):
 global d
 im=Image.new('RGB',(2*W,2*H),'white');d=ImageDraw.Draw(im)
 label(48,43,'SpiRob   /   Tendon-driven bending',32,ink,True)
 label(49,85,'Five tendons held at 0.100 kgf each   ·   Matched scale in mm   ·   Fixed base',19,grey)
 label(1454,44,'Selected tendon    %.3f kgf'%tt,27,red,True,'rm')
 label(1454,85,'%.2f N above preload'%abs((tt-.1)*9.80665),19,grey,False,'rm')
 for i,scene in enumerate(frames): scene.draw(500*i,tt)
 rule([(46,883),(1454,883)],line,2)
 label(750,911,'Quasi-static sweep   ·   Interpolated section outlines   ·   Cable travel relative to balanced preload at each pressure',17,grey,False,'mm')
 return im.resize((W,H),Image.Resampling.LANCZOS)
render(.14).save('Routing.png')
if '--preview' not in sys.argv:
 p=subprocess.Popen(['ffmpeg','-y','-v','error','-f','rawvideo','-pix_fmt','rgb24','-s','%dx%d'%(W,H),'-r','24','-i','-','-c:v','libx264','-pix_fmt','yuv420p','-threads','4','-crf','16','-movflags','+faststart','Tendon.mp4'],stdin=subprocess.PIPE)
 for tt in np.r_[np.full(10,.1),np.linspace(.1,.2,121),np.full(15,.2),np.linspace(.2,.1,70)]:
  p.stdin.write(render(tt).tobytes())
 p.stdin.close();assert p.wait()==0
