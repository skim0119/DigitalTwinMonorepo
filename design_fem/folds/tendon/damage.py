"""Local screen on a nonlinear axial branch, plus first harmonic bending."""
import numpy as np,sys,csv
from skfem import MeshTri,Basis,ElementTriP2
from scipy.sparse.linalg import splu
from solver import Model
from contact import Arm
def field(psi):
 a=np.load('C%g.npz'%psi);X=a['X'];t=a['t'];Y=a['Y'];links=a['links']
 mode=np.load('modes%g.npz'%psi);M1=mode['M1']
 B=Basis(MeshTri(X[:t.max()+1].T,t.T.astype(int)),ElementTriP2(),intorder=2)
 coords=B.global_coordinates();r=coords[0];z=coords[1]
 def gradient(u):
  x,y=[B.interpolate(v) for v in u.T]
  M=np.zeros((*r.shape,3,3));M[...,0,:2]=np.moveaxis(x.grad,0,-1);M[...,1,:2]=np.moveaxis(y.grad,0,-1)
  M[...,2,2]=x/r
  return M
 inv=np.linalg.inv(gradient(Y-X)+np.eye(3))
 seq=a['seq']
 model=Model(X[:t.max()+1],t,set(tuple(sorted(e)) for e in zip(seq[::2],seq[2::2])))
 I=model.free
 W=np.exp(-((X[:,0]-5.12)/.62)**2-((X[:,1]-267.4)/.46)**2);W[W<1e-5]=0
 F=np.zeros(X.size);F[1::2]=-W/(2*np.pi*W.sum())
 b=np.load('branch%g.npz'%psi);loads=b['out'][:,1];states=b['U']
 def base(load):
  if load==0:return Y-X
  k=np.where(loads>=load)[0][0];assert k>0 and not np.any(b['out'][:k+1,6])
  h=(load-loads[k-1])/(loads[k]-loads[k-1])
  for hh in [h,1.,0.]:
   u=(states[k-1]*(1-hh)+states[k]*hh).ravel()
   for step in range(14):
    try:g,K=model.tangent(u,psi*.006894757293)
    except ValueError:break
    err=(g-F*load)[I]
    lu=splu(K[I][:,I].tocsc(),permc_spec='MMD_AT_PLUS_A',diag_pivot_thresh=0,options=dict(SymmetricMode=True))
    if np.linalg.norm(err)<1e-6:
     if min(lu.U.diagonal())>0 and np.max(np.abs(u-states[k].ravel()))<3:
      return u.reshape(-1,2)
     break
    u[I]-=lu.solve(err)
  return None
 def strain(G,v,side):
  A=gradient(v[:,:2]);A[...,2,2]+=B.interpolate(v[:,2])/r
  L=(A*side)@inv
  D=.5*(L+L.swapaxes(-1,-2))
  f=(np.eye(3)+D)@G
  mx=np.maximum(f[...,2,2],.5*(np.hypot(f[...,0,0]+f[...,1,1],f[...,0,1]-f[...,1,0])+np.hypot(f[...,0,0]-f[...,1,1],f[...,0,1]+f[...,1,0])))
  # separation of build planes = 1 / norm(F^-T n)
  n=np.array([side*np.sin(np.deg2rad(32)),np.cos(np.deg2rad(32)),0])
  layer=1/np.linalg.norm(n@np.linalg.inv(f),axis=-1)
  J=np.linalg.det(f);assert J.min()>0
  Wdev=np.maximum(0, .5*model.mu*((f*f).sum((-2,-1))*J**(-2/3)-3))
  return mx-1,layer-1,np.sqrt((D*D).sum((-2,-1))),Wdev
 edges=set(tuple(sorted(e)) for e in zip(seq[::2],seq[2::2]))
 wet=np.array([any(tuple(sorted([i,j])) in edges for i,j in zip(tri,np.roll(tri,1))) for tri in t])
 tip=np.searchsorted(links[:,3,0],z)
 neck=z<links[tip,0,0]
 cone=(~neck)&np.isin(tip,[*range(13),14,16,18])&(r<links[tip,1,1]*.74)
 area=np.select([neck,cone],['neck','active core'],'grip/end')
 idx=np.where(neck,np.maximum(tip,1),tip+1)
 def out(m,x,rows):
  high=np.argmax(np.where(m,x,-np.inf));j,k=np.unravel_index(high,r.shape)
  rows.extend([x[j,k],area[j,k],idx[j,k],z[j,k],r[j,k]])
 N=M1.shape[1]
 results=[]
 S=np.load('run%g-0.1.npz'%psi)
 cases=[(0,np.zeros(N),0)]+[(d[1],q[:N],d[3]) for d,q in zip(S['data'],S['Q']) if d[1] in [.1,.11,.12,.13,.14,.15,.18,.2] and d[11]+d[12]==0 and (psi!=10 or d[1]<.19)]
 for tt,q,load in cases:
  u=base(load)
  if u is None:
   print("skipped",psi,tt,load,flush=True);continue
  G=gradient(u)+np.eye(3)
  v=(M1@q).reshape(-1,3)
  both=[strain(G,v,side) for side in (1,-1)]
  mx,layer,inc=map(lambda x:np.maximum(*x),list(zip(*both))[:3])
  if tt<=.15:
   np.savez('energy%g-%g'%(psi,tt),W=np.stack([b[3] for b in both]),neck=neck,idx=idx,r=r,z=z,wet=wet)
  rows=[psi,tt,0.1 if tt else 0.,inc.max(),(X+u)[model.tip,1],(1+(u[model.tip,1]/268.29943)-1)*100]
  out(True,mx,rows);out(wet[:,None],mx,rows);out(wet[:,None],layer,rows)
  out(neck,mx,rows);out(cone,mx,rows)
  rows+=[np.percentile(mx[wet],99),np.max(both[0][0][neck]),np.max(both[1][0][neck])]
  results.append(rows)
  np.savez('field%g-%g'%(psi,tt),field=np.stack([b[0].max(axis=1) for b in both]),z=z.mean(1),r=r.mean(1),layer=layer.max(axis=1),wet=wet)
  print(*[round(v,4) if isinstance(v,float) else v for v in rows[:11]+[rows[16],rows[21],rows[-3]]],flush=True)
 return results
with open('damage.csv','w') as f:
 w=csv.writer(f)
 w.writerow(['pressure_psi','active_kgf','others_kgf','peak_bend_increment_norm','matched_axial_length_mm','matched_axial_extension_pct']+[k+'_'+h for k in ['global','wet','wet_build','neck','cone'] for h in ['tensile_fraction','region','body_or_preceding_neck','axial_mm','radius_mm']]+['wet_p99_unweighted','neck_active_side','neck_opposite_side'])
 for p in [23.445707,0,40,10]:w.writerows(field(p));f.flush()
