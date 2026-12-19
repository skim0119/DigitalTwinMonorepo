from response import *
import subprocess
from PIL import Image,ImageDraw,ImageFont
from functools import lru_cache
file='modesfine.npz'
a=np.load(file)
edges=a['edges'].T
adj={}
for l,r in edges:
 adj.setdefault(l,[]).append(r);adj.setdefault(r,[]).append(l)
loop=[edges[0,0],edges[0,1]]
while loop[-1]!=loop[0]:
 loop.append(next(k for k in adj[loop[-1]] if k!=loop[-2]))
assert len(loop)==len(edges)+1
xy=a['xy'][:,loop]
loc=a['nd'][:,loop]
ii=np.searchsorted(a['I'],loc)
valid=a['I'][ii]==loc
t=np.arange(361)/3000
X=np.linspace(0,.12,1201)
navy='#142d45';teal='#007f80';orange='#c45816';gray='#567085'
@lru_cache(None)
def font(n,b):return ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial'+(' Bold' if b else '')+'.ttf',2*n)
def txt(x,y,s,n=21,col=navy,b=False,an='lm'):d.text((x*2,y*2),s,font=font(n,b),fill=col,anchor=an)
def line(x,y,col,w=2):d.line(list(zip((2*x).astype(int),(2*y).astype(int))),fill=col,width=w*2)
def plot(yy,lo,hi,top,label,unit,color):
 txt(815,top-40,label,22,navy,True);txt(1370,top-40,f'{yy[k*3 if False else round(k*10/3)]:.1f} {unit}',25,color,True,'rm')
 xx=865+X*4150
 Y=lambda y:top+155*(hi-y)/(hi-lo)
 for v in [lo,0,hi]:
  d.line((1730,Y(v)*2,2726,Y(v)*2),fill='#c9d5dd',width=2)
  txt(851,Y(v),str(v),17,gray,False,'rm')
 line(xx,Y(yy),'#c7d3db',2)
 j=round(k*10/3)
 if j:line(xx[:j+1],Y(yy[:j+1]),color,3)
 u,v=xx[j]*2,Y(yy[j])*2
 d.line((u,2*top,u,2*(top+155)),fill=navy,width=2)
 d.ellipse((u-10,v-10,u+10,v+10),fill=color)
 for q in range(0,121,20):txt(865+4.15*q,top+179,str(q),16,gray,False,'mm')
proc=subprocess.Popen(['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1440x810','-r','30','-i','-','-c:v','libx264','-threads','4','-crf','17','-pix_fmt','yuv420p','-movflags','+faststart','R2-transient.mp4'],stdin=subprocess.PIPE)
for rise in [.005,.025]:
 Y,P,_=response(file,X,rise=rise)
 y,p,Q= response(file,t,rise=rise)
 U=(a['us'][ii,None]*p/10+a['V'][ii]@Q)*valid[:,:,None]
 for k in range(len(t)):
  im=Image.new('RGB',(2880,1620),'#f4f7fa');d=ImageDraw.Draw(im)
  txt(52,52,'SpiRob R2   /   Pressure and recovery',36,navy,True)
  txt(52,103,f'Axisymmetric FEM     •     {int(rise*1000)} ms ramp     •     10 kPa peak     •     Release begins at 50 ms',22,gray)
  txt(1370,60,f'{t[k]*1000:05.1f} ms',34,navy,True,'rm')
  txt(52,165,'Links 02–04     /     Motion ×50',23,navy,True)
  txt(737,165,'100× slower than real time',20,gray,False,'rm')
  for sign in [-1,1]:
   def points(A):return list(map(tuple,np.rint(np.c_[65+(A[1]-21.28)*11.25,407+sign*A[0]*11.25]*2).astype(int)))
   d.polygon(points(xy+50*U[:,:,k]),fill=teal,outline='#00585d',width=2)
   d.line(points(xy),fill='#f0ad51',width=3)
  txt(64,647,'Fixed',19,gray);txt(388,647,'L1 fold',20,navy,True,'mm');txt(735,647,'Free',19,gray,False,'rm')
  txt(60,703,'Gold outline = unloaded shape',20,gray)
  plot(P,0,10,208,'Pressure','kPa',orange)
  plot(Y,-15,55,500,'Distal travel','µm',teal)
  txt(1110,715,'Time (ms)',17,gray,False,'mm')
  txt(52,770,'Assumed TPU    /    E = 20 MPa     •     ν = 0.47     •     1,200 kg/m³     •     5% modal damping     •     No tendon tension',20,gray)
  im=im.resize((1440,810),Image.Resampling.LANCZOS)
  if k==18 and rise==.005:im.resize((720,405)).save('sample.png')
  proc.stdin.write(im.tobytes())
proc.stdin.close()
assert proc.wait()==0
