exec(open('films.py').read().split('def prep')[0].replace('./films','./freeze'))
import sys
root=Path('freeze')
cmap=np.ascontiguousarray(255*mpl.colormaps['turbo'](np.linspace(.07,.98,1024))[:,:3])
def read(s):return np.loadtxt(root/s/'data.csv',delimiter=',',skiprows=1)
def fields(ref):
 n,m=ref.shape[0]-3,ref.shape[1]
 R,T=basis(n,m,np.linspace(ri,ro,n*3+1),np.linspace(0,2*np.pi,m*3+1))
 def ev(i,j,q):return np.stack([R[i]@v@T[j].T for v in q.transpose(2,0,1)],-1)
 def sq(u):return (u*u).sum(2,keepdims=True)
 U,V=ev(1,0,ref),ev(0,1,ref)
 L=np.sqrt(sq(U));G=(U*V).sum(2,keepdims=True)/sq(U);F=L/np.sqrt(sq(np.cross(U,V)))
 def calc(q):
  u,v=ev(1,0,q),ev(0,1,q)
  a,b=u/L,(v-u*G)*F
  N=np.cross(a,b);J=sq(N);tr=sq(a)+sq(b)
  x=(tr+np.sqrt(np.maximum(0,tr**2-4*J)))/2;y=J/x;z=1/J
  vm=20/3*np.sqrt(.5*((x-y)**2+(y-z)**2+(z-x)**2))
  return np.ascontiguousarray(np.concatenate((ev(0,0,q),np.sqrt(vm/10),N/np.sqrt(J)),2))
 return calc
def movie(rad):
 global draw
 names=[('dyn'+s+'R' if rad else s+'P') for s in ['pre','post']]
 A=[read(s) for s in names]
 if rad:
  Q=[np.memmap(root/s/'q.bin',dtype='f',mode='r').reshape(-1,21,90,3) for s in names]
  ts=np.arange(481)*.025;X=A[0][:,0];load=A[0][:,1]
 else:
  Q=[np.array([np.load(root/s/('%03d.npz'%i))['q'] for i in range(len(A[0]))]) for s in names]
  ts=np.linspace(0,40,321);load=A[0][:,0];X=np.where(np.arange(len(load))<=load.argmax(),load,40-load)
 calc=[fields(q[0].astype(float)) for q in Q]
 file=str(root/('radial' if rad else 'pressure'))+'.mp4'
 proc=subprocess.Popen(['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1500x1000','-r','30','-i','-','-c:v','libx264','-crf','16','-pix_fmt','yuv420p','-movflags','+faststart','-threads','4',file],stdin=subprocess.PIPE)
 for k,t in enumerate(ts):
  i=min(len(X)-2,max(0,X.searchsorted(t)-1));f=(t-X[i])/(X[i+1]-X[i]);blend=lambda v:v[i]*(1-f)+v[i+1]*f
  im=np.full((H*S,W*S,3),255,np.uint8)
  for j,q in enumerate(Q):
   a=blend(A[j])[3 if rad else 2];data=calc[j](blend(q).astype(float))
   nr,nt=data.shape[:2]
   view.render(W*S,H*S,*ptr(im),nr,nt,*ptr(data,cmap),*map(ct.c_double,[np.deg2rad(32),0,29*S,(375+750*j)*S,376*S,1,-np.deg2rad(a),.68,(nr-1)/3,(nt-1)/3]))
  img=Image.fromarray(im);draw=ImageDraw.Draw(img)
  txt(44,44,'Outward radial traction' if rad else 'Pressure beneath the diaphragm',34,ink,True)
  txt(1450,44,(f'{t:5.2f} ms    /    {blend(load):4.1f} N' if rad else ('Loading' if t<=20 else 'Unloading')+f'    /    {blend(load):5.2f} psi'),30,ink,True,'rm')
  line([(40,85),(1460,85)])
  for j,c in enumerate([blue,orange]):
   x=375+750*j;v=blend(A[j]);a=v[3 if rad else 2];z=v[2 if rad else 1]
   txt(x,121,['Before transition   •   3 crests','After transition   •   5 crests'][j],24,c,True,'mm')
   txt(x,160,f'{a:+.2f}°   /   {z:+.2f} mm',27,ink,True,'mm')
  txt(65,618,'Membrane von Mises stress  (MPa)',19,ink,True)
  for ii,rgb in enumerate(cmap[::2]):line([(455+ii,605),(455+ii,626)],tuple(map(int,rgb)),1)
  for h in [0,1,2,4,6,8,10]:txt(455+512*np.sqrt(h/10),644,str(h),16,gray,a='mm')
  txt(1445,618,'Positive twist is counterclockwise',19,gray,a='rm')
  for j,(x,lo,hi,ticks,lab) in enumerate([(90,-.5,11,[0,2,4,6,8,10],'Hub rotation  (°)'),(840,-2.5 if rad else -.25,.5 if rad else 6,[-2,-1,0] if rad else [0,2,4,6],'Axial motion  (mm)')]):
   txt(x,693,lab,22,ink,True)
   px,py=plot(x,729,585,170,0,X[-1],lo,hi,range(0,13,2) if rad else [],ticks,np.array([0.,0.]),np.zeros(2),light)
   if not rad:
    for xt in range(0,41,5):
     line([(px(xt),729),(px(xt),899)]);txt(px(xt),918,str(min(xt,40-xt)),16,gray,a='mm')
   for v,c in zip(A,[blue,orange]):
    y=v[:,(3 if rad else 2)-j]
    line(zip(px(np.r_[X[:i+1],t]),py(np.r_[y[:i+1],blend(y)])),c,3);dot(px(t),py(blend(y)),c,6)
   txt(x+292,965,'Time  (ms)   •   transient shell FEM' if rad else 'Pressure  (psi)   •   interpolated equilibria',18,gray,a='mm')
  fr=img.resize((W,H),Image.Resampling.LANCZOS)
  if k==(240 if rad else 160):fr.save(file[:-4]+'.png')
  proc.stdin.write(fr.tobytes()*(24 if k in [0,len(ts)-1] else 1))
 proc.stdin.close();assert proc.wait()==0
if __name__=='__main__':movie(sys.argv[1]=='R')
