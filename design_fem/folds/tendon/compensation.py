exec(open('branch.py').read().split('def run')[0])
def calc():
 psi=23.445707
 a=Chain(psi).a;X=a['X'];t=a['t'];seq=a['seq']
 mod=Model(X[:t.max()+1],t,set(tuple(sorted(e)) for e in zip(seq[::2],seq[2::2])))
 u=(a['Y']-X).ravel();I=mod.free
 r,z=X.T;w=np.exp(-((r-5.12)/.62)**2-((z-267.4)/.46)**2);w[w<1e-5]=0;w/=w.sum()
 F=np.zeros_like(u);F[1::2]=-w/(2*np.pi)
 out=[];idx=mod.tip*2+1;j=np.searchsorted(I,idx)
 for load in [0,1,2,3,4,5,5.88399,6.864655,8,9.80665,12,14,16,18,20,22,24,26,28,30,32,35,39.2266,44.129925]:
  for it in range(18):
   f,K=mod.tangent(u,psi*.006894757293)
   g=(f-load*F)[I];err=np.linalg.norm(g)
   lu=splu(K[I][:,I].tocsc(),permc_spec='MMD_AT_PLUS_A',diag_pivot_thresh=0,options=dict(SymmetricMode=True))
   neg=np.sum(lu.U.diagonal()<=0)
   if err<1e-6:break
   a1,b=lu.solve(np.c_[-g,mod.load(X+u.reshape(-1,2))[I]]).T
   inc=-a1[j]/b[j]
   u[I]+=a1+b*inc;psi+=inc/.006894757293
  if err>1e-6 or psi>40 or neg:print('stop',load,err,psi,neg);break
  strain=mod.state(u,psi*.006894757293,False)[1]
  out.append([load,psi,np.max(strain),err,neg]);print(out[-1],flush=True)
  np.savetxt('compensation.csv',out,delimiter=',',header='total_N,psi_at_25pct,peak_principal_strain,residual,negative_pivots',comments='')
calc()
