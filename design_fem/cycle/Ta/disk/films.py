from disk import *
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
import matplotlib as mpl,subprocess
from scipy.interpolate import interp1d
from functools import lru_cache
view=ct.CDLL('./films/view.dylib')
view.render.restype=None
W,H=1500,1000;S=2
ink='#182f45';gray='#50687b';blue='#146aac';orange='#bc441c';teal='#047970';light='#dbe4eb'
@lru_cache(None)
def font(sz,bold):
 return ImageFont.truetype(str(Path(mpl.get_data_path())/'fonts/ttf'/('DejaVuSans'+('-Bold' if bold else '')+'.ttf')),sz*S)
def txt(x,y,word,sz=20,col=ink,b=False,a='lm'):
 draw.text((S*x,S*y),word,font=font(sz,b),anchor=a,fill=col)
def line(u,c=light,w=1):
 draw.line([(int(x*S),int(y*S)) for x,y in u],fill=c,width=int(S*w))
def dot(x,y,c,r=5):
 draw.ellipse((S*(x-r),S*(y-r),S*(x+r),S*(y+r)),fill=c)
def plot(x,y,w,h,mn,mx,lo,hi,xx,yy,X,Y,col):
 px=lambda a:x+w*(a-mn)/(mx-mn)
 py=lambda a:y+h*(hi-a)/(hi-lo)
 for v in xx:
  line([(px(v),y),(px(v),y+h)]);txt(px(v),y+h+18,str(v),16,gray,a='mm')
 for v in yy:
  line([(x,py(v)),(x+w,py(v))],gray if v==0 else light)
  txt(x-12,py(v),str(v),16,gray,a='rm')
 line(zip(px(X),py(Y)),col,3)
 return px,py
def prep(thin):
 global angles,controls,torques,initial,crit,limit,stmax,ampmax,R,T,rr,tt,track,cmap,hh
 hh=.24 if thin else .72
 arr=np.loadtxt('twist/'+('thin' if thin else 'torque')+'.csv',skiprows=1,delimiter=',')
 limit=44 if thin else 62;crit=3.312 if thin else 25.251;stmax=18 if thin else 36
 arr=arr[(arr[:,0]==30)&(arr[:,1]<=limit)]
 angles=np.r_[0,arr[:,1]];torques=np.r_[0,arr[:,2]]
 n,m=30,150
 rr=np.linspace(ri,ro,121);tt=np.linspace(0,2*np.pi,451);R,T=basis(n,m,rr,tt)
 rb=np.convolve(knots(n)[1:-1],np.ones(3)/3,'valid')
 coord=rb[:,None]*np.exp(2j*np.pi*np.arange(m)/m)/(2/3+np.cos(2*np.pi/m)/3)
 initial=np.stack([coord.real,coord.imag,coord.real*0],-1)
 controls=[initial]+[np.load('twist/'+('t' if thin else 'n')+'30_%d.npz'%u)['Q'] for u in angles[1:]]
 cmap=np.ascontiguousarray(255*mpl.colormaps['turbo'](np.linspace(.07,.98,1024))[:,:3])
 track=np.argmin(abs(rr-4.8))
def fields(theta):
 j=np.clip(angles.searchsorted(theta),1,len(angles)-1)
 a,b=angles[j-1:j+1]
 f=(theta-a)/(b-a)
 Q=(1-f)*controls[j-1]+f*controls[j]
 if a<crit<=b:
  Q[:,:,2]=controls[j][:,:,2]*np.sqrt(max(0,(theta-crit)/(b-crit)))
 Q[0,:,:2]=(initial[0,:,:2]@np.array([[np.cos(np.deg2rad(theta)),-np.sin(np.deg2rad(theta))],[np.sin(np.deg2rad(theta)),np.cos(np.deg2rad(theta))]]))
 def ev(i,j):return np.stack([R[i]@z@T[j].T for z in Q.transpose(2,0,1)],-1)
 p=ev(0,0);u,v=ev(1,0),ev(0,1)/rr[:,None,None]
 N=np.cross(u,v);J2=(N*N).sum(2);N/=np.sqrt(J2)[:,:,None]
 tr=(u*u+v*v).sum(2)
 l1=.5*(tr+np.sqrt(np.maximum(0,tr**2-4*J2)));l2=J2/l1;l3=1/J2
 vm=20/3*np.sqrt(.5*((l1-l2)**2+(l2-l3)**2+(l3-l1)**2))
 return np.ascontiguousarray(np.concatenate([p,np.sqrt(vm[:,:,None]/stmax),N],2)),vm
def frame(theta,elev,az):
 global draw
 data,vm=fields(theta)
 im=np.full((H*S,W*S,3),255,dtype='uint8')
 for x,y,size,el,azim,mag,g in [(496,407,40.6,elev,az,2.5,.69),(1231,397,18.65,90,0,1,.34)]:
  view.render(W*S,H*S,*ptr(im),len(rr),len(tt),*ptr(data,cmap),*map(ct.c_double,[np.deg2rad(el),np.deg2rad(azim),size*S,x*S,y*S,mag,np.deg2rad(theta),g]))
 canvas=Image.fromarray(im)
 draw=ImageDraw.Draw(canvas)
 thin=hh==.24
 txt(50,46,'SpiRob    /    Torsional buckling',35,ink,True)
 txt(51,93,f'{hh:.2f} mm flat disk    •    Fixed rim    •    Clockwise hub rotation    •    No pressure',21,gray)
 txt(1450,49,f'{theta:04.1f}°   /   {np.interp(theta,angles,torques):.1f} N·mm',30,ink,True,'rm')
 stage='Flat equilibrium' if theta<=crit else '3 crests'
 if thin and theta>=40:stage='6 crests   /   Model-sensitive'
 elif thin and theta>=38:stage='3 crests   /   Model-sensitive'
 elif not thin and theta>=58:stage='3 crests   /   Localized bending'
 txt(1450,94,stage,21,orange if ' / ' in stage else teal,True,'rm')
 line([(50,125),(1450,125)])
 txt(495,156,'Oblique view   ·   Height ×2.5',20,gray,True,'mm')
 txt(1231,156,'Top view   ·   True scale',20,gray,True,'mm')
 line([(987,147),(987,609)])
 txt(51,646,'von Mises stress  (MPa)',20,ink,True)
 grad=np.repeat(cmap[np.linspace(0,1023,590*S).astype(int)][None,:,:].astype('uint8'),14*S,0)
 canvas.paste(Image.fromarray(grad),(337*S,640*S))
 for i,x in enumerate([0,1,3,6,10,14,18]):
  txt(337+590*np.sqrt(x/18),671,str(x*(1 if thin else 2)),16,gray,a='mm')
 txt(1231,642,'30 × 150 spline elements',19,ink,True,'mm')
 txt(1231,670,'White line marks the rotating hub',17,gray,a='mm')
 line([(50,697),(1450,697)])
 txt(53,730,'Wrinkle height (mm)   /   Material ring at r₀ = 4.8 mm',20,ink,True)
 txt(903,730,'Reaction torque (N·mm)',20,ink,True)
 z=data[track,:,2];x=np.rad2deg(tt)
 plot(110,768,667,126,0,360,-1,1,[0,90,180,270,360],[-1,-.5,0,.5,1],x,z,blue)
 txt(443,941,'Initial angle around ring (°)',17,gray,a='mm')
 top=100 if thin else 450
 px,py=plot(928,768,505,126,0,45 if thin else 65,0,top,[0,10,20,30,40] if thin else [0,15,30,45,60],[0,25,50,75,100] if thin else [0,150,300,450],angles,torques,'#aebccc')
 sel=angles<theta
 line(zip(px(np.r_[angles[sel],theta]),py(np.r_[torques[sel],np.interp(theta,angles,torques)])),orange,3)
 dot(px(theta),py(np.interp(theta,angles,torques)),orange,6)
 txt(1180,941,'Hub rotation (°)',17,gray,a='mm')
 txt(750,977,'Interpolated static equilibria   •   Midsurface stress, square-root color scale   •   No contact or damage model',17,gray,a='mm')
 return canvas.resize((W,H),Image.Resampling.BILINEAR)
if __name__=='__main__':
 thin=sys.argv[1]=='thin';prep(thin)
 if len(sys.argv)>2:
  frame(40 if thin else 59,24,10).resize((960,640)).save('screen.png');sys.exit()
 out='films/'+('Thin-0.24' if thin else 'Ta-0.72')+'.mp4'
 proc=subprocess.Popen(['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1500x1000','-r','24','-i','-','-c:v','libx264','-crf','16','-pix_fmt','yuv420p','-movflags','+faststart','-threads','4',out],stdin=subprocess.PIPE)
 seq=np.r_[np.zeros(9),np.linspace(0,30,113),np.linspace(30,39,77),np.full(31,39),np.full(40,40),np.linspace(40,44,53),np.full(32,44)] if thin else np.r_[np.zeros(9),np.linspace(0,25,62),np.linspace(25,32,52),np.linspace(32,55,96),np.linspace(55,62,55),np.full(46,62)]
 for i,v in enumerate(seq):
  u=i/(len(seq)-1);az=-12+44*u
  if thin:az=-12+25*min(1,i/198)+19*max(0,(i-270)/84)
  el=25+5*np.cos(2*np.pi*u)
  if thin:el=24+6*np.cos(np.pi*min(1,i/198)/2)+6*np.sin(np.pi*max(0,(i-270)/84)/2)
  img=frame(v,el,az)
  if i in [190,239,len(seq)-1]:img.save(out[:-4]+'-'+str(i)+'.png')
  proc.stdin.write(img.tobytes())
 proc.stdin.close();assert proc.wait()==0
