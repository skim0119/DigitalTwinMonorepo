s=open('press.py').read().replace('verify=False):','verify=False,stiff=False):').replace(' q[:,2]=(offset*(1-u)+amp*pattern).ravel()', ''' from scipy.linalg import solve
 # spline interpolation on Greville points, clamped height gradient
 Ar=R(rr);Ar[1]=R(ri,1);Ar[-2]=R(ro,1)
 AT=basis(n,m,r,U)[1][0]
 pattern=solve(Ar,solve(AT,pattern.T).T)
 q[:,2]=(offset*(1-u)+amp*pattern).ravel()''').replace('  ang=x[-1]/25 if free else 0;', '  ang=x[-1]/25 if free else prescribed;').replace(' torque=force=0;', ' prescribed=0;torque=force=0;').replace('  res.append(row)','''  if stiff:
   qbase=q.copy();obase=out.copy();free=False
   ts=[]
   for delta in [-.4,.4]:
    prescribed=last[1]/25+np.deg2rad(delta)
    new=minimize(fun,sol.x,method='L-BFGS-B',jac=True,options=dict(ftol=1.e-13,gtol=1.e-8,maxiter=600,maxcor=12))
    _,g2=fun(new.x);assert np.linalg.norm(g2)<.001
    ts.append(torque)
   row.append((ts[1]-ts[0])/np.deg2rad(.8))
   free=True;q[:]=qbase;out[:]=obase
  res.append(row)''')
open('revised.py','w').write(s)
