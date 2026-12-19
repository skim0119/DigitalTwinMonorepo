from fields import *
def projected(M,a,u,q):
    # Locate the 36 stations on the updated axial solution by the same weights as the reduction.
    r,z=M.X.T
    Y=M.X+u
    Z=[0.]
    for row in a['rows']:
        i=int(row[0]);s=(links[i,-1,0]-links[i,0,0])/17.19581
        dist=((z-row[1])/(s*.34))**2+((r-row[2])/(s*.7))**2
        w=np.where(dist<=6,np.exp(-dist),0)
        Z.append(w@Y[:,1]/w.sum())
    assert np.min(np.diff(Z))>0
    # Integrate a linear rotation field with each station's transverse shear.
    th,sh,e=q.reshape(3,-1)
    angle=np.r_[0,th.cumsum()]
    ray=Y[:,1]
    phi=np.interp(ray,Z,angle)
    def integral(s):
        rot=angle[:-1]+s*th*.5
        return s*(np.diff(Z)+1j*sh)*np.exp(1j*rot)*np.sinc(s*th/(2*np.pi))
    centers=np.r_[0j,integral(1.).cumsum()]
    j=np.clip(np.searchsorted(Z,ray)-1,0,len(th)-1)
    h=(ray-np.asarray(Z)[j])/np.diff(Z)[j]
    C=centers[j]+h*(np.diff(Z)[j]+1j*sh[j])*np.exp(1j*(angle[j]+np.minimum(1,h)*th[j]*.5))*np.sinc(h*th[j]/(2*np.pi))
    ext=ray>Z[-1]
    C[ext]=centers[-1]+(ray[ext]-Z[-1])*np.exp(1j*angle[-1])
    return [np.c_[C.real-sign*Y[:,0]*np.sin(phi),C.imag+sign*Y[:,0]*np.cos(phi)] for sign in (1,-1)]
def go(p):
    a=np.load(T/('C%g.npz'%p))
    X=a['X'];M=Meridian(X,a['t'])
    inv=np.linalg.inv(M.grad(a['Y']-X)+np.eye(3))
    src=D if p in (15,30) else T
    M1=np.load(src/('modes%g.npz'%p))['M1']
    b=np.load(src/('branch%g.npz'%p))
    k=np.where(b['out'][:,6]==0)[0][-1]
    d=b['out'][k]
    M.straight(b['U'][k],'branch-%g'%p,'Axial compression','16 cones under axial compression',
       f'{p:.2f} psi   /   {d[1]:.2f} N total compression','Nonlinear axial FEM',expected=None,
       comment='Last converged positive-pivot sample. Distal annulus load represents balanced tendon compression.')
    if p==15:return
    for pre,source in [(0.1,'ax'),(0,'slack')]:
        if not (T/('run%g-%g.npz'%(p,pre))).exists():continue
        s=np.load(T/('run%g-%g.npz'%(p,pre)))
        for d,q,Q in zip(s['data'],s['q'],s['Q']):
            t=d[1]
            fp=D/('%s-%g-%g.npz'%(source,p,t))
            if t==0 or not fp.exists() or d[11]+d[12] or (p==10 and t>=.10 and not pre):continue
            u=np.load(fp)['U'];G=M.grad(u)+np.eye(3)
            v=(M1@Q[:M1.shape[1]]).reshape(-1,3)
            L=M.grad(v)@inv;Dsym=(L+L.swapaxes(-1,-2))*.5
            peak=np.linalg.norm(Dsym,axis=(2,3)).max()
            fields=[invariants((np.eye(3)+sgn*Dsym)@G) for sgn in (1,-1)]
            expected=None
            if p in (0,10,23.445707,40) and pre:
                expected=100*np.load(T/('field%g-%g.npz'%(p,t)))['field']
                assert np.allclose(np.stack(fields)[:,:,0],expected,atol=.0001)
                expected=expected.max(0)
            if t==pre:
                method='Nonlinear axial FEM'
                group='Equal preload'
                label='16 cones with equal preload'
                comment='Sum of cable tensions applied at the distal annulus. Straight axial equilibrium.'
                Y=(X+u)[:,::-1];geom=[Y,Y*[1,-1]]
                load=f'{p:.2f} psi   /   all six tendons at 0.10 kgf'
            else:
                method='Reduced bending estimate'
                group='Tendon pulling' if pre else 'Other lines slack'
                label='16 cones  /  tendon-driven bending'
                comment=('Large local increment. Treat the field as exploratory.' if peak>.2 else 'First-order bending added to axial FEM.')+'  Shape reconstructed from station rotations.'
                geom=projected(M,a,u,q)
                load=f'{p:.2f} psi   /   {t:.2f} kgf selected   /   '+('0.10 kgf on each other line' if pre else 'five lines slack')
            M.store('%s-%g-%g'%(source,p,t),group,label,load,method,geom,fields,comment=comment,expected=expected,turn=d[6])
def compensated():
    a=np.load(T/'C23.4457.npz')
    M=Meridian(a['X'],a['t'])
    for b in sorted(D.glob('comp-*.npz')):
        sol=np.load(b);p=sol['psi'];force=sol['force']
        if force==0:continue
        M.straight(sol['U'],b.stem,'25% target','16 cones at 25% straight extension',
           f'{p:.2f} psi   /   equal preload of {force/(6*9.80665):.3f} kgf per line','Nonlinear axial FEM',
           comment='Pressure solved for 67.07 mm extension under a distributed axial load.')
if __name__=='__main__':
    compensated()
    for p in [40,23.445707,0,10,30,15]:go(p)
