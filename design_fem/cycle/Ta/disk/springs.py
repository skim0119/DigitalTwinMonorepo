import sweep,three,sys
for j in [int(sys.argv[1])]:
 m=three if j==3 else sweep
 m.param=(40,3.3,2.95,.65) if j==3 else (20,3.3,2.5,.65)
 m.steps=[0,.25,.5,.75,1,1.25,1.5,1.75,2,2.5,3,3.5,4,4.5,5]
 m.detail=True
 s=m.s.split('if __name__')[0]
 # follow free branch then twist both ways at fixed pressure
 s=s.replace('  np.savetxt', '  np.savetxt')
 s+="""
  if psi in [0,1,2,5]:
   keep=q.copy();free=False
   for delta in [-.5,-.25,.25,.5]:
    prescribed=last[1]/25+np.deg2rad(delta);q0=keep
    y=np.r_[np.zeros(2*len(ix)+len(iz)),last]
    r1=minimize(fun,y,method='L-BFGS-B',jac=True,options=dict(ftol=1.e-14,gtol=1e-8,maxiter=1300,maxcor=12))
    en,gr=fun(r1.x)
    with open(output/'perturb.csv','a') as f1:print(psi,delta,torque,np.linalg.norm(gr),r1.nit,sep=',',file=f1)
   q[:]=keep;free=True
"""
 exec(s,m.__dict__)
 path=m.Path('trio/spring%d'%j).resolve();path.mkdir(exist_ok=True);(path/'perturb.csv').write_text('psi,delta_deg,torque_Nmm,gradient,it\\n'.replace('\\n','\n'))
 m.run(str(path),0,'P',24,120,h=.32,verify=False)
