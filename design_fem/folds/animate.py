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
for name,label,col in zip(['basefine','balancedfine','widefine'],['R2 baseline','Thicker fold','High stroke'],['#4c6581','#007f76','#c35712']):
 tab,X,U,bd,links=data(name)
 idx=outline(bd)
 assert tab[-1,0]==40
 cases.append((label,col,tab,X[idx],U[:,idx]))
@functools.lru_cache(None)
def font(n):return ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf',n*2)
def text(x,y,s,n=22,c='#23354b',a='lm'):d.text((2*x,2*y),s,font=font(n),anchor=a,fill=c)
def line(v,col,w=1):d.line([tuple(pt) for pt in np.rint(np.asarray(v)*2).astype(int)],fill=col,width=2*w)
proc=subprocess.Popen(['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1440x900','-r','24','-i','-','-c:v','libx264','-threads','4','-crf','15','-pix_fmt','yuv420p','-movflags','+faststart','SpiRob-40psi.mp4'],stdin=subprocess.PIPE)
for k,psi in enumerate(np.r_[np.zeros(10),np.linspace(0,40,120),np.full(42,40),np.linspace(40,0,120),np.zeros(10)]):
 im=Image.new('RGB',(2880,1800),'white');d=ImageDraw.Draw(im)
 text(50,45,'SpiRob   /   Full-length deformation',36)
 text(50,90,'Axisymmetric nonlinear FEM     •     True displacement scale     •     Pressure-controlled, quasi-static sweep',22)
 text(1380,50,f'{psi:.1f} psi    /    {psi*6.89476:.0f} kPa',30,'#1f5d89','rm')
 x0=238;scale=3.86
 for x in [0,50,100,150,200,250,268.29943]:
  x1=x0+x*scale
  line([(x1,129),(x1,608)],'#e0e6ee' if x<268 else '#8ea3ba')
  text(x1,126,str(int(x)) if x<268 else 'Rest tip',16,a='mm')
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
  tx=x0+scale*(268.29943+val[2])
  line([(tx,y-36),(tx,y+36)],col,2)
 text(50,652,'L1 fold detail',25)
 text(50,692,'Thicker fold',22,c=cases[1][1])
 text(50,730,'Gray = unloaded',19)
 label,col,tab,X,U=cases[1];Y=X+U[i]*(1-f)+U[i+1]*f
 for z in [X,Y]:
  mask=(X[:,1]>41.6)&(X[:,1]<60.5)
  for seg in np.split(np.where(mask)[0],np.flatnonzero(np.diff(np.where(mask)[0])>1)+1):
   if len(seg)>1:line(np.c_[298+(z[seg,1]-41.6-(z[np.argmin(abs(X[:,1]-42.39)),1]-42.39))*11,830-z[seg,0]*11],col if z is Y else '#b7c3cf',3)
 text(670,645,'Whole-robot extension (mm)',21)
 for v in [0,5,10,15]:
  line([(710,823-10*v),(1330,823-10*v)],'#d7dde4');text(698,823-10*v,str(v),17,a='rm')
 for x in [0,10,20,30,40]:text(710+x*15.5,844,str(x),17,a='mm')
 for _,col,tab,*rest in cases:
  line(np.c_[710+tab[:,0]*15.5,823-tab[:,2]*10],col,2)
  xx=710+psi*15.5;yy=823-np.interp(psi,tab[:,0],tab[:,2])*10
  d.ellipse((xx*2-10,yy*2-10,xx*2+10,yy*2+10),fill=col)
 text(1020,878,'Gauge pressure (psi)',18,a='mm')
 text(48,874,'Illustrative TPU model    •    No material failure criterion',18)
 im=im.resize((1440,900),Image.Resampling.LANCZOS)
 if k==130:im.save('comparison.png');im.resize((720,450)).save('preview.png')
 proc.stdin.write(im.tobytes())
proc.stdin.close()
assert proc.wait()==0
