s=open('energy.cpp').read().replace('o=N.dot(c),','o=N.dot(c)-d[80],').replace('d+=80','d+=81')
open('cone.cpp','w').write(s)
s=open('disk.py').read().replace('energy.dylib','cone.dylib').replace(' mat=np.ascontiguousarray(np.column_stack([x.data for x in (a,b,c,d,e)]))',''' slope=.106;sl=np.hypot(1,slope);wt*=sl
 mat=np.ascontiguousarray(np.c_[np.column_stack([x.data for x in (a/sl,b,c/sl**2,d/sl,e)]).reshape(-1,80),slope/(sl*np.repeat(r,len(t)))])''').replace(' f=q.copy();',' q[:,2]=np.repeat((rr-ri)*slope,m)\n f=q.copy();').replace('Q=q.reshape(-1,m,3)','Q=q.reshape(-1,m,3).copy();Q[:,:,2]-=(rr[:,None]-ri)*slope')
open('cone.py','w').write(s)
