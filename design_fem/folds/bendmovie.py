import numpy as np,subprocess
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
for f,n,title,col in [('original','0.0','Original   /   0 psi','#445873'),('target16','0.0','16 cones   /   0 psi','#007f76'),('plus','10.0','16 cones   /   10 psi','#c35712'),('target16','23.445707','16 cones   /   23.45 psi','#764699')]:
 b=np.load('bend-'+f+n+'.npz');i=outline(np.load(f+'.npz')['bd'])
 cases.append((b['Y'][i],b['V'][i,:,0],b['dx'][b['tip'],0],title,col))
proc=subprocess.Popen(['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1440x900','-r','24','-i','-','-c:v','libx264','-threads','4','-crf','15','-pix_fmt','yuv420p','-movflags','+faststart','Bending.mp4'],stdin=subprocess.PIPE)
fonts={n:ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf',2*n) for n in [19,22,25,34]}
def text(x,y,s,n=22,c='#20364c',anc='lm'):d.text((x*2,y*2),s,font=fonts[n],fill=c,anchor=anc)
for k,w in enumerate(np.r_[np.linspace(0,1,45),np.ones(15),np.linspace(1,-1,87),-np.ones(15),np.linspace(-1,0,45)]):
 im=Image.new('RGB',(2880,1800),'white');d=ImageDraw.Draw(im)
 text(44,48,'SpiRob   /   Lateral tip load',34)
 text(44,95,'First circumferential bending mode    •    Actual displacement scale    •    Gray outline = no lateral load',22)
 text(1380,52,f'{w:+.2f} mN',34,anc='rm')
 for j,(X,V,tip,title,col) in enumerate(cases):
  y=208+173*j;L=3.23
  text(38,y-21,title,22,col)
  text(38,y+19,f'{w*tip:+.2f} mm',25)
  for sign in [1,-1]:
   def points(a):return list(map(tuple,np.rint(np.c_[286+L*(X[:,1]+a*sign*V[:,1]),y-L*(sign*X[:,0]+a*V[:,0])]*2).astype(int)))
   d.polygon(points(w),fill=col)
   d.line(points(0),fill='#a9b4c0',width=2)
  x=286+L*max(X[:,1])
  d.line((x*2,y*2,2*(x+35),y*2),fill='#9ba1ae',width=3)
  d.ellipse((2*x-6,2*(y-w*tip*L)-6,2*x+6,2*(y-w*tip*L)+6),fill=col)
 text(42,848,'Fixed base    /    Each pressure state is held constant. Motion shows a quasi-static load sweep, without gravity or tendon tension.',19)
 im=im.resize((1440,900),Image.Resampling.LANCZOS)
 if k==45:im.save('Bending.png');im.resize((720,450)).save('bthumb.png')
 proc.stdin.write(im.tobytes())
proc.stdin.close()
assert proc.wait()==0
