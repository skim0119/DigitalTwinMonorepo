from pathlib import Path
s=Path('disk.py').read_text().split('if __name__')[0].replace('def run(th,n,m,k,seed,tag,angles):','def form(th,n,m,k,seed,tag,angles,lam,dz):')
s=s.replace(' mu=20/3',' # Uniform biaxial stretch, undeformed reference radius r/lam.\n mat*=np.array([lam,lam,lam**2,lam**2,lam**2])\n wt/=lam**2\n mu=20/3')
s=s.replace(' for ang in angles:', ''' hist=[]
 smooth=(1-np.cos(np.pi*(ro-rr)/(ro-ri)))/2
 smooth[:2]=1.;smooth[-2:]=0.
 for ang in angles:
  q[:,2]+=np.repeat(smooth,m)*dz*(ang-prev)/angles[-1]''')
s=s.replace('  if not prev:', '  if False:').replace('ftol=1e-13','ftol=1e-14').replace('maxcor=10','maxcor=18')
s=s[:s.index('  print(tag,ang')]+'''  hist.append([ang,dz*ang/angles[-1],np.linalg.norm(g),en,modes[1:].argmax()+1,modes[1:].max(),res.nit])
  prev=ang
 return Q.copy(),np.array(hist)
'''
a=Path('reset.py').read_text()
a=a[a.index('L=ct.CDLL'):a.index('if __name__')]
a=a[:a.index('def run')]+'''def test(tag,orig,loads,n,m,g=3,h=.32,free=True,verify=False,detail=False):
 mode="P"
 output=Path("inverse35/runs")/tag;output.mkdir(exist_ok=True)
'''+a[a.index(' rt='):]
a=a[:a.index(' orig=')]+a[a.index(' def sample'):]
a=a[:a.index(' U=U+.007')]+''' if orig.shape[:2]==(n+3,m):
  Q=orig.copy()
 else:
  pos=sample(orig,rr,U)
  Ar=R(rr);AT=basis(n,m,rr,U)[1][0]
  Q=np.stack([solve(Ar,solve(AT,v.T).T) for v in pos.transpose(2,0,1)],axis=2)
  Q[0:2,:,2]=orig[0,0,2];Q[-2:,:,2]=0.
'''+a[a.index(' q=np.ascontiguousarray'):]
a=a.replace('maxiter=950,maxcor=12','maxiter=2300,maxcor=20').replace('  print(tag,np.round(row,6),flush=True)','  if detail:print(tag,np.round(row,6),flush=True)').replace('  np.savez(','  if detail:np.savez(')
a+=' return np.array(res)\n'
Path('inverse35/solver.py').write_text(s+a)
