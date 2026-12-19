s=open('reset.py').read()
s=s[:s.index(' def fun(x)')]+''' dt=float(sys.argv[4])*1e-6;rho=1.2e-9;mass=G.T@sp.diags(wt*h*rho)@G
 M0=rho*np.pi*ri**2*h;I0=.5*M0*ri**2;damp=1200.
 C=(mass*((1+dt*damp)/dt**2)).tocsr()
 xy=solver((C+A*K)[ix][:,ix]);zz=solver((C+D*B+.18*A*K)[iz][:,iz])
''' +s[s.index(' def fun(x)'):]
s=s.replace('  force=f', '''  dq=q-pred;df=C@dq;f[:]+=df
  en+=.5*(np.sum(dq*df)+np.sum(inertia*(x[-2:]-preHub)**2))
  force=f''').replace('  return en,np.r_', '''  force+=6*inertia[0]*(x[-2]-preHub[0]);torque+=25*inertia[1]*(x[-1]-preHub[1])
  return en,np.r_''')
s=s[:s.index(' for psi in loads:')]+''' v=np.zeros_like(q);hubrate=np.zeros(2);v[iz,2]=np.random.default_rng(7).normal(0,5,len(iz))
 inertia=np.array([M0/36,I0/625])*(1+damp*dt)/dt**2
 states=open(output/'q.bin','wb')
 log=open(output/'data.csv','w')
 print('ms,radial_N,lift_mm,twist_deg,max_strain_pct,max_vm_MPa,elastic_mJ,kinetic_mJ,grad,it',file=log)
 for step in range(round(.012/dt)+1):
  ms=step*dt*1000
  load=np.interp(ms,[0,5,6,11,12],[0,40,40,0,0]);F=load/wt.sum();P=0.
  old=q.copy();pred=q+v*dt/(1+dt*damp);preHub=last+hubrate*dt/(1+dt*damp);q0=pred
  if not step:pred=q0=old
  x=np.r_[np.zeros(2*len(ix)+len(iz)),preHub]
  sol=minimize(fun,x,method='L-BFGS-B',jac=True,options=dict(ftol=1.e-13,gtol=1.e-7,maxiter=400,maxcor=8))
  en,gr=fun(sol.x)
  if step:
   v=(q-old)/dt;hubrate=(sol.x[-2:]-last)/dt
  last=sol.x[-2:]
  ke=.5*(np.sum(v*(mass@v))+M0*(hubrate[0]/6)**2+I0*(hubrate[1]/25)**2)
  row=[ms,load,q[0,2]-ref[0,2],np.degrees(last[1]/25),out[:,0].max()*100,out[:,1].max(),out[:,4:].sum(),ke,np.linalg.norm(gr),sol.nit]
  if step%20==0:print(tag,np.round(row,5),flush=True)
  print(*row,sep=',',file=log,flush=True)
  q.astype('f').tofile(states)
''' +s[s.index("if __name__=='__main__':"):]
open('freeze_dyn.py','w').write(s)
