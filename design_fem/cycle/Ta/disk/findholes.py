from seal import *
def locate(label,d,h,lh):
 dx=.04;w=int(23/dx);data=np.load('opt/'+label+'/path.npz');S=data['S'];p=data['p'];S[:,4]=.2+.1*np.round((S[:,4]-.2)/lh);Z=np.zeros((91,w,w),'uint8')
 a=S[S[:,7]==0];lib2.paint(len(a),*ptr(a),w,ct.c_double(dx),*ptr(Z),ct.c_double(1.))
 X,Y=np.meshgrid((np.arange(w)-w//2)*dx,(np.arange(w)-w//2)*dx,indexing='ij');r=np.hypot(X,Y)
 from scipy.ndimage import map_coordinates
 z=map_coordinates(p[:,:,2],np.array([np.clip((r-ri)/(ro-ri)*160,0,160),np.angle(X+1j*Y)%(2*np.pi)*360/(2*np.pi)]),mode='grid-wrap',order=1)
 for pad in [0,.04,.08,.12,.16,.20]:
  empty=(Z==0)&(r<11.15)
  L,n=ndi.label(empty&(np.arange(91)[:,None,None]*lh+.2-lh/2<=z+pad))
  a=L[0,w//2+85,w//2];j,k,t=np.where((L==a)&(np.arange(91)[:,None,None]*lh+.2-lh/2>=z+pad-.08))
  if len(j): print(pad,len(j),np.round(np.percentile(r[k,t],[0,10,50,90,100]),2),np.round(np.stack([X[k,t],Y[k,t],z[k,t]],1)[::max(1,len(j)//5)],2))
  if pad==0:
   L,n=ndi.label(empty & (np.arange(91)[:,None,None]*lh+.2-lh/2>=z));a=L[-1,w//2+85,w//2]
   print('raster',np.sum(Z,axis=(1,2))[:10])
