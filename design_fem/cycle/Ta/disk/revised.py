from disk import *
L=ct.CDLL('./twist/press.dylib');L.shell.restype=ct.c_double
def run(tag,k=3,amp=1.3,sweep=65,skew=0,offset=-.85,n=12,m=60,g=2,loads=[0,5,10,15,20],sign=1,h=.72,lift=None,free=True,save=False,rt=2.65,verify=False,stiff=False):
 ri=rt
 r,wr=quad(ri,ro,n,g);t,wt=quad(0,2*np.pi,m,g)
 knots0=np.r_[[ri]*3,np.linspace(ri,ro,n+1),[ro]*3];U=np.arange(m)*2*np.pi/m
 rr=np.convolve(knots0[1:-1],np.ones(3)/3,mode='valid')
 R=BSpline(knots0,np.eye(n+3),3)
 _,T=basis(n,m,ri+(r-ri)*(ro-ri)/(ro-ri),t)
 def kron(i,j):return sp.kron(sp.csr_matrix(R(r,i)/r[:,None]**j),sp.csr_matrix(T[j]),format='csr')
 a,b,c,d,e,G=[kron(i,j) for i,j in [(1,0),(0,1),(2,0),(1,1),(0,2),(0,0)]]
 wt=np.outer(wr*r,wt).ravel()
 idx=np.ascontiguousarray(G.indices,'i');assert len(idx)==16*len(wt)
 assert all(np.array_equal(x.indices,idx) for x in [a,b,c,d,e])
 A=20*h/3;D=20*h**3/9
 H=sp.diags(1/np.repeat(r,len(t)))
 def gram(x):return x.T@sp.diags(wt)@x
 K=gram(a)+gram(b);B=gram(c)+2*gram(d-H@b)+gram(e+H@a)
 ix=np.arange(m,(n+2)*m);iz=ix[m:-m]
 xy=solver((A*K)[ix][:,ix]);zz=solver((D*B+.10*A*K)[iz][:,iz])
 xy0=rr[:,None]*np.exp(1j*U)/(2/3+np.cos(2*np.pi/m)/3)
 q=np.zeros((xy0.size,3));q[:,:2]=np.column_stack([xy0.real.ravel(),xy0.imag.ravel()])
 u=(rr[:,None]-ri)/(ro-ri);v=u/(1+skew*(1-u))
 pattern=np.sin(np.pi*v)**2*np.cos(k*(U-sign*np.deg2rad(sweep)*v))
 pattern[[0,1,-2,-1]]=0
 from scipy.linalg import solve
 # spline interpolation on Greville points, clamped height gradient
 Ar=R(rr);Ar[1]=R(ri,1);Ar[-2]=R(ro,1)
 AT=basis(n,m,r,U)[1][0]
 pattern=solve(Ar,solve(AT,pattern.T).T)
 q[:,2]=(offset*(1-u)+amp*pattern).ravel()
 ref=q.copy()
 # rotate covariant derivatives to an orthonormal reference basis
 av=a@q; bv=b@q
 norm=lambda x:np.linalg.norm(x,axis=1)
 cr=np.cross(av,bv);j=norm(cr);N=cr/j[:,None]
 l=1/norm(av);s=norm(av)/j;z=-s*l*l*(av*bv).sum(1)
 wt*=j
 def rw(x,w):return x.data.reshape(-1,16)*w[:,None]
 coeff=[rw(a,l),rw(a,z)+rw(b,s),rw(c,l*l),rw(c,l*z)+rw(d,l*s),rw(c,z*z)+rw(d,2*s*z)+rw(e,s*s)]
 rest=[(N*np.einsum('ij,ijk->ik',M,q[idx.reshape(-1,16)])).sum(1) for M in coeff[2:]]
 mat=np.ascontiguousarray(np.column_stack([np.stack(coeff,2).reshape(-1,80),G.data.reshape(-1,16),*rest]))
 out=np.empty((len(wt),6));f=q.copy()
 args=[len(wt),*ptr(idx,mat,wt,q,f),ct.c_double(A),ct.c_double(D)]
 def fun(x):
  nonlocal torque,force
  i=len(ix);q[ix,0]=q0[ix,0]+xy(x[:i],True);q[ix,1]=q0[ix,1]+xy(x[i:i*2],True);q[iz,2]=q0[iz,2]+zz(x[i*2:-2],True)
  ang=x[-1]/25 if free else prescribed;dh=x[-2]/6 if lift is None else psi
  w=xy0[0]*np.exp(1j*ang)
  q[:m,0]=w.real;q[:m,1]=w.imag;q[:2*m,2]=ref[:2*m,2]+dh
  f.fill(0);en=L.shell(*args,ct.c_double(P),*ptr(out))-P*np.pi*ri**2*dh
  force=f[:2*m,2].sum()-P*np.pi*ri**2
  torque=f[:m,1]@w.real-f[:m,0]@w.imag
  return en,np.r_[xy(f[ix,0],False),xy(f[ix,1],False),zz(f[iz,2],False),force/6 if lift is None else 0,torque/25 if free else 0]
 prescribed=0;torque=force=0;last=np.zeros(2);res=[]
 for psi in loads:
  q0=q.copy();x=np.r_[np.zeros(2*len(ix)+len(iz)),last];P=psi*.006894757 if lift is None else 0.
  if verify and psi==5:
   dx=np.random.default_rng(42).normal(size=x.size);E,gr=fun(x);print('gradient',gr@dx,(fun(x+dx*1e-7)[0]-fun(x-dx*1e-7)[0])/2e-7)
  sol=minimize(fun,x,method='L-BFGS-B',jac=True,options=dict(ftol=2.e-12,gtol=1e-7,maxiter=950,maxcor=12))
  en,gr=fun(sol.x);last=sol.x[-2:]
  row=[psi,q[0,2]-ref[0,2],np.degrees(last[1]/25),force,torque,out[:,0].max()*100,out[:,1].max(),out[:,2].min(),out[:,3].max(),*out[:,4:].sum(0),np.linalg.norm(gr),sol.nit]
  if stiff:
   qbase=q.copy();obase=out.copy();free=False
   ts=[]
   for delta in [-.4,.4]:
    prescribed=last[1]/25+np.deg2rad(delta)
    new=minimize(fun,sol.x,method='L-BFGS-B',jac=True,options=dict(ftol=1.e-13,gtol=1.e-8,maxiter=600,maxcor=12))
    _,g2=fun(new.x);assert np.linalg.norm(g2)<.001
    ts.append(torque)
   row.append((ts[1]-ts[0])/np.deg2rad(.8))
   free=True;q[:]=qbase;out[:]=obase
  res.append(row)
  if save:np.savez(f'twist/{tag}_{psi}',q=q.reshape(-1,m,3),ref=ref.reshape(-1,m,3),out=out.reshape(len(r),len(t),6),row=row,r=r,t=t)
 print(tag,np.round(row,5),flush=True)
 return np.array(res)
if __name__=='__main__':
 for p in [('flat',3,0,0,0,0),('Ta',6,.70,66),('Ta3',3,1.3,66),('inner',3,1.5,70,-.5),('outer',4,1.6,85,.6),('wide',3,2,85,0,-2)]:
  print(run(*p,verify=True)[:,:4])
