"""Deformed meridian fields for existing SpiRob FEM outputs. All distances mm, stress MPa."""
from pathlib import Path
import sys, csv, re, logging
import numpy as np
from skfem import MeshTri, ElementTriP2, MeshTet, ElementTetP2, Basis
logging.getLogger('skfem').setLevel(logging.ERROR)
ROOT=Path(__file__).resolve().parent
P=ROOT.parent
F=P/'folds'
T=F/'tendon'
D=ROOT/'data'
O=ROOT/'states'
O.mkdir(exist_ok=True)
sys.path.insert(0,str(P))
try:
    from response import response
except ImportError:
    response=None
links=np.load(ROOT/'reference-links.npy') if (ROOT/'reference-links.npy').exists() else np.load(F/'plus.npz')['links']
E=20.; nu=.47
mu=E/(2*(1+nu));la=2*mu*nu/(1-2*nu)
def invariants(H,linear=False):
    """Return peak per element, each column independently maximized across samples."""
    if linear:
        e=np.linalg.eigvalsh((H+H.swapaxes(-1,-2))*.5)
        s=e*2*mu+la*e.sum(axis=-1,keepdims=True)
    else:
        J=np.linalg.det(H)
        if J.min()<=0:raise ValueError('Inverted deformation')
        v=np.linalg.eigvalsh(H@H.swapaxes(-1,-2))
        e=np.sqrt(v)-1
        s=(mu*(v-1)+la*np.log(J)[...,None])/J[...,None]
    vm=np.sqrt(1.5*np.sum((s-s.mean(axis=-1,keepdims=True))**2,axis=-1))
    return np.stack((100*e[...,2].max(1),vm.max(1),s[...,2].max(1),s[...,0].min(1)),axis=-1)
class Meridian:
    def __init__(self,X,t):
        self.X=X
        self.t=t.astype(int)
        self.B=B=Basis(MeshTri(X[:t.max()+1].T,self.t.T),ElementTriP2(),intorder=2)
        self.t6=B.element_dofs.T[:,[0,3,1,4,2,5]]
        assert np.allclose(B.doflocs.T,X,atol=1e-7)
        self.r=B.global_coordinates()[0]
    def grad(self,u):
        # The last column includes hoop stretch. A third component is the sine harmonic.
        U,V=[self.B.interpolate(q) for q in u[:,:2].T]
        G=np.zeros(self.r.shape+(3,3))
        G[...,0,:2]=np.moveaxis(U.grad,0,-1)
        G[...,1,:2]=np.moveaxis(V.grad,0,-1)
        G[...,2,2]=(U+(self.B.interpolate(u[:,2]) if u.shape[1]==3 else 0))/self.r
        return G
    def store(self,key,group,label,load,method,Y,V,comment='',expected=None,turn=0.,ref=None,full=True):
        # Y = two deformed cut faces in (axial, transverse) data coordinates.
        self.save(key,group,label,load,method,self.X,self.t6,Y,V,comment,expected,turn,ref,full)
    @staticmethod
    def save(key,group,label,load,method,X,t6,Y,V,comment='',expected=None,turn=0.,ref=None,full=True):
        Y=np.stack(Y);V=np.stack(V)
        assert np.isfinite(V).all() and np.isfinite(Y).all()
        if expected is not None:
            assert np.allclose(V[:,:,0].max(0),expected,rtol=1.e-5,atol=2.e-5), (key,V[:,:,0].max(),np.max(expected))
        tip=X[:,1].argmax()
        z=X[t6,1].mean(1)
        body=np.searchsorted(links[:-1,-1,0],z)+1 if full else np.zeros(len(z),int)
        start=X[:,1].min()
        np.savez(O/(key+'.npz'),group=group,label=label,load=load,method=method,comment=comment,
            X=X.astype('f'),t=t6.astype('i'),Y=Y.astype('f'),V=V.astype('f'),body=body.astype('i'),
            turn=turn,expected_checked=int(expected is not None),origin=start,
            tip=Y[:,tip,:].mean(0),ref=np.array(ref if ref is not None else []))
        print(key,'%.3f%% %.3f MPa'%tuple(V.max((0,1))[:2]),flush=True)
    def straight(self,u,*args,linear=False,**kwargs):
        G=self.grad(u)
        v=invariants(G if linear else G+np.eye(3),linear)
        Y=(self.X+u)[:,::-1]
        self.store(*args,[Y,Y*[1,-1]],[v,v],**kwargs)
def pressure():
    config=[('plus','16 inverted cones'),('guarded','10 inverted cones'),('extra','14 inverted cones'),('bellfine','10 nested bellows'),
        ('target','14 cones at 25% extension'),('target16','16 cones at 25% extension')]
    entries=[(F,n,label,'Pressure') for n,label in config]
    entries+=[(P/'opt40',n,label,'Profile study') for n,label in [('basefine','Baseline R2 profile'),('balancedfine','Thicker profile'),('mid','Intermediate profile'),('widefine','High-stroke profile')]]
    entries+=[(F,n,'Saved trial '+n,'Exploratory') for n in ['b','best','c','coarse','ct','deep','conefine','testcone','bell']]
    entries+=[(P/'opt40',n,'Coarse mesh '+n,'Exploratory') for n in ['wide','balanced','base']]
    for folder,n,label,group in entries:
        a=np.load(folder/(n+'.npz'))
        M=Meridian(a['X'],a['t'])
        k=np.flatnonzero(a['P']<=40.000001)[-1]
        U=a['U'][k]
        psi=a['P'][k]
        span=np.ptp(M.X[:,1])
        unit='cell' if span<30 else 'arm'
        travel=U[M.X[:,1].argmax(),1]
        M.straight(U,n,group,label,f'{psi:.2f} psi   /   {100*travel/span:.2f}% {unit} extension','Nonlinear axial FEM',
            expected=a['S'][k]*100,comment='Last saved state at or below 40 psi.' if group=='Exploratory' else 'Pressure only. Free distal end.',full=unit=='arm')
def bending():
    names={'bellfine':'10 nested bellows','guarded':'10 inverted cones','extra':'14 inverted cones','target':'14 inverted cones',
          'target16':'16 inverted cones','plus':'16 inverted cones','original':'Original SpiRob','tube':'Reference tube'}
    for src in sorted(F.glob('bend-*.npz')):
        name=max([n for n in names if src.stem.startswith('bend-'+n)],key=len)
        psi=float(src.stem[len('bend-'+name):])
        a=np.load(src);X=a['X'];Y=a['Y']
        M=Meridian(X,np.load(F/(name+'.npz'))['t'])
        G=np.eye(3)+M.grad(Y-X)
        for k,lab in enumerate(['1 mN lateral tip force','0.10 N·mm tip moment']):
            v=a['V'][:,:,k];J=M.grad(v)
            L=J@np.linalg.inv(G);Dsym=(L+L.swapaxes(-1,-2))/2
            out=[];geom=[]
            for side in (1,-1):
                out.append(invariants((np.eye(3)+side*Dsym)@G))
                geom.append(np.c_[Y[:,1]+side*v[:,1],side*Y[:,0]+v[:,0]])
            M.store(src.stem+str(k),'Small bending',names[name],f'{psi:.2f} psi   /   {lab}',
                'First bending harmonic',geom,out,comment='Total field on two opposing meridians. Incremental bending about the pressurized state.',full=name!='tube')
def linear():
    a=np.load(D/'fullp2.npz');M=Meridian(a['X'],a['t'])
    for p in [10,20]:
        M.straight(a['U']*p/10,'full%d'%p,'Linear FEM','20 bodies with alternating R2 chambers',f'{p} kPa   /   pressure only','Linear axial FEM',linear=True)
    a=np.load(P/'modesfine.npz');M=Meridian(a['xy'].T,a['tri'].T)
    def nodal(q):
        x=np.zeros(M.X.size);x[a['I']]=q;return x.reshape(-1,2)
    M.straight(nodal(a['us']),'axis','Linear FEM','Three-link R2 section','10 kPa   /   static equilibrium','Linear axial FEM',linear=True)
    t=np.linspace(0,.12,12001)
    for ms in (5,25):
        tip,p,h=response(P/'modesfine.npz',t,rise=ms/1000.)
        for lab,k in [('Peak travel',tip.argmax()),('End of pulse record',len(t)-1)]:
            u=nodal(a['us']*(p[k]/10)+a['V']@h[:,k])
            M.straight(u,'ramp%d-%d'%(ms,k),'Transient',f'{ms} ms pressure ramp  /  {lab}',f't = {1000*t[k]:.2f} ms   /   {abs(p[k]):.2f} kPa','Linear modal FEM',
                       linear=True,comment='32 modes with static correction and 5%% assumed damping. Tip motion %.3f µm.'%tip[k])
    for h in ['0.36','0.5','0.75']:
        a=np.load(P/('sol'+h+'.npz'));p=a['p'];t=a['t'];u=a['u'].T;X3=a['xyz'].T
        m=MeshTet(p.T,t.T.astype(int));B=Basis(m,ElementTetP2(),intorder=2)
        assert np.allclose(X3,B.doflocs.T)
        grad=np.stack([np.moveaxis(B.interpolate(v).grad,0,-1) for v in u.T],-2)
        V=invariants(grad.mean(axis=1,keepdims=True),True)
        assert np.allclose(V[:,0],100*a['eps'])
        np.savez(O.parent/('tetra-'+h+'.npz'),X=X3,U=u,t=B.element_dofs.T,centroid=V)
        r=np.hypot(*X3[:,[0,2]].T);X=np.c_[r,X3[:,1]]
        for p0 in ([10,20] if h=='0.36' else [10]):
            sides=[];vals=[];sub=[]
            for j,cut in enumerate([abs(X3[:,0]*np.sqrt(3)-X3[:,2])<1e-6,abs(X3[:,0])<1e-6]):
                ok=cut[t].sum(1)==3;ids=B.element_dofs.T[ok]
                idx=ids[cut[ids]].reshape(-1,6)
                theta=np.arctan2(r[idx]-r[idx].mean(1)[:,None],X[idx,1]-X[idx,1].mean(1)[:,None])
                idx=np.take_along_axis(idx,theta.argsort(axis=1),axis=1)
                sub.append(idx);vals.append(V[ok]*p0/10)
            Y3=X3+u*p0/10;Y=np.c_[Y3[:,1],np.hypot(*Y3[:,[0,2]].T)]
            for j,(idx,v) in enumerate(zip(sub,vals)):
                if j and (p0!=10 or h!='0.36'):continue
                plane='guide plane' if j else 'between guides'
                Meridian.save(f'3d-{h}-{p0}-{j}','Linear FEM' if h=='0.36' else 'Exploratory','R2 solid section  /  '+plane,
                    f'{p0} kPa   /   {h} mm mesh','3D tetrahedral FEM',X,idx,[Y,Y*[1,-1]],[v,v],
                    comment='Mirrored symmetry cut. Values refer to centroids of the adjacent tetrahedra. Full solid data in the field archive.')
if __name__=='__main__':
    for k in sys.argv[1:] or ['pressure','linear','bending']:globals()[k]()
