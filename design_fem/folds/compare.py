from metrics import *
import subprocess,functools
from PIL import Image,ImageDraw,ImageFont
def outline(bd):
 adj={}
 for i,k,j in bd:
  adj.setdefault(i,[]).append((k,j));adj.setdefault(j,[]).append((k,i))
 seq=[bd[0,0]]
 for _ in bd:
  k,j=next((k,j) for k,j in adj[seq[-1]] if len(seq)==1 or j!=seq[-3])
  seq.extend([k,j])
 assert seq[-1]==seq[0]
 return seq
cases=[]
for name,label,col in zip(['bellfine','guarded','extra','plus'],['Bellows  /  10','Cones  /  10','Cones  /  14','Cones  /  16'],['#4c6581','#007f76','#c35712','#764699']):
 tab,X,U,bd,links=data(name)
 idx=outline(bd)
 tab=np.vstack([np.zeros(6),tab]);U=np.concatenate([U[:1]*0,U])
 assert tab[-1,0]==40
 cases.append((label,col,tab,X[idx],U[:,idx]))
@functools.lru_cache(None)
def font(n):return ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf',n*2)
def text(x,y,s,n=22,c='#23354b',a='lm'):d.text((2*x,2*y),s,font=font(n),anchor=a,fill=c)
def line(v,col,w=1):d.line([tuple(pt) for pt in np.rint(np.asarray(v)*2).astype(int)],fill=col,width=2*w)
proc=subprocess.Popen(['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1440x1060','-r','24','-i','-','-c:v','libx264','-threads','4','-crf','15','-pix_fmt','yuv420p','-movflags','+faststart','Compare.mp4'],stdin=subprocess.PIPE)
for k,psi in enumerate(np.r_[np.zeros(10),np.linspace(0,10,72),np.full(16,10),np.full(20,15),np.linspace(15,40,132),np.full(50,40)]):
 im=Image.new('RGB',(2880,2120),'white');d=ImageDraw.Draw(im)
 text(50,45,'SpiRob   /   Full-length deformation',36)
 text(50,90,'Axisymmetric nonlinear FEM     •     True displacement scale     •     Interpolated equilibria, with a cut from 10 to 15 psi',22)
 text(1380,50,f'{psi:.1f} psi    /    {psi*6.89476:.0f} kPa',30,'#1f5d89','rm')
 x0=244;scale=3.33
 for x in [0,50,100,150,200,250,268.29943,335.374]:
  x1=x0+x*scale
  line([(x1,129),(x1,759)],'#e0e6ee' if x<268 else '#8ea3ba')
  text(x1,126,str(int(x)) if x<268 else ('Rest tip' if x<300 else '+25%'),16,a='mm')
 for j,(label,col,tab,X,U) in enumerate(cases):
  y=216+j*156
  i=min(int(psi/5),7);f=psi/5-i
  u=U[i]*(1-f)+U[i+1]*f
  val=tab[i]*(1-f)+tab[i+1]*f
  for sign in (-1,1):
   def conv(X):return np.c_[x0+X[:,1]*scale,y+sign*X[:,0]*scale]
   d.polygon(list(map(tuple,np.rint(conv(X+u)*2).astype(int))),fill=col)
   line(conv(X),'#96a7b6',1)
  text(45,y-30,label,24,col)
  text(45,y+4,f'+{val[2]:.2f} mm',23)
  text(45,y+35,f'{val[3]:.2f}% stretch',19)
  text(45,y+61,f"Peak strain {val[5]:.1f}%",17)
  tx=x0+scale*(268.29943+val[2])
  line([(tx,y-36),(tx,y+36)],col,2)

 for j,(label,col,tab,X,U) in enumerate(cases):
  x0=40+350*j
  text(x0,805,label+'   •   L1 section',21,col)
  area=(X[:,1]>=41.4)&(X[:,1]<=60.4)
  start=np.argmin(abs(X[:,1]-42.39))
  for z in [X,X+(1-f)*U[i]+f*U[i+1]]:
   for seg in np.split(np.where(area)[0],np.flatnonzero(np.diff(np.where(area)[0])>1)+1):
    if len(seg)>1:line(np.c_[x0+30+10.35*(z[seg,1]-z[start,1]+1),1004-z[seg,0]*10.35],col if z is not X else '#bbc5ce',3)
 text(50,1038,'Gray = unloaded. Pressure steps are illustrative. The simulation does not resolve snap speed, impact or material failure.',19)
 im=im.resize((1440,1060),Image.Resampling.LANCZOS)
 if k==260:im.save('side-by-side.png');im.resize((720,530)).save('preview.png')
 proc.stdin.write(im.tobytes())
proc.stdin.close()
assert proc.wait()==0
