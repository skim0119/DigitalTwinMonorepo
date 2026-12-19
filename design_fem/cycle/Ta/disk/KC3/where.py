from check import *
for k in sys.argv[1:]:
 a=np.load(D/f'{k}-path.npy');b=np.zeros((410,701,1341),'u1');status=L.trace(len(a),ct.c_void_p(a.ctypes.data),ct.c_void_p(b.ctypes.data),ct.c_double(1),1)
 i,j,l=np.where(b==6);x=(j-350)*.05;y=i*.08+.16-16;z=32.3-(l-670)*.05;r=np.hypot(x,y)
 print(k,len(x))
 if len(x):print(np.round(np.percentile([x,y,z,r,z%17.4],[0,5,50,95,100],axis=1),3))
 for g in [240,300]:
  xx,yy=13.65*np.array([np.cos(np.radians(g)),np.sin(np.radians(g))]);w=np.hypot((np.arange(701)[None,:]-350)*.05-xx,np.arange(410)[:,None]*.08+.16-16-yy)<1.35
  t=np.where(((b[w]&2)>0).any(0))[0];print(k,g,[(round(32.3-(v[0]-670)*.05,2),round(32.3-(v[-1]-670)*.05,2)) for v in np.split(t,np.where(np.diff(t)>1)[0]+1) if len(v)])
