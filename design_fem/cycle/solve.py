import os,sys,numpy as np, pickle,ctypes as ct,time
import scipy.sparse as sp
from scipy.sparse.linalg import eigsh
sys.path[:0]=['../folds','../mechanism']
from observe import X,seq,ii,loop,L,links,active
from geometry import points
from skfem import MeshTri,ElementTriP2,Basis, BilinearForm,asm
m,paths,links=pickle.load(open('../folds/target16.cache','rb'))
assert np.allclose(X,m.X)
rho=1.2e-9;psi=.006894757293; nd=X.size
two=2*np.pi
# axisymmetric mass in N, mm, s, per radian
B=Basis(MeshTri(X[:m.t.max()+1].T,m.t.T.copy()),ElementTriP2(),intorder=5)
assert np.allclose(X,B.doflocs.T)
@BilinearForm
def mfun(u,v,w):return u*v*w.x[0]*rho
M=sp.kron(asm(mfun,B),sp.eye(2),format='csr')
free=np.zeros(nd,bool);free[m.free]=True; fixed=np.where(~free)[0]
M[fixed,:] if False else None
ids=m.ids.astype('i');bd=(m.edges[:,:,None]*2+np.array([0,1])).reshape(-1,6).astype('i')
def key(ids):
    i=ids[:,:,None].astype(np.int64);j=ids[:,None,:].astype(np.int64)
    return np.where((i>=j)&free[i]&free[j],j*nd+i,-1).ravel()
z=key(ids);w=key(bd)
allkeys=np.unique(np.r_[z,np.int64(nd+1)*fixed])[1:]
row=(allkeys%nd).astype('i');col=(allkeys//nd).astype('i')
def at(k):
    a=np.searchsorted(allkeys,k)
    a[k<0]=-1
    assert np.all(allkeys[a[k>=0]]==k[k>=0])
    return a.astype('i')
iz=at(z);iw=at(w)
Ptr=np.searchsorted(col,np.arange(nd+1)).astype('l')

hold=(~free[row]).astype(float)
mv=M[row,col].A1.copy();mv[~free[row]]=0.
G=np.ascontiguousarray(m.G);W=np.ascontiguousarray(m.W);x0=X.ravel().copy()
lib=ct.CDLL('./eiglib.dylib' if os.getenv('FASTCHECK') else './native.dylib')
def ptr(a):return ct.c_void_p(a.ctypes.data)
inputs=(len(ids),len(bd),*map(ptr,(ids,iz,G,W,bd,iw,x0)))
mu,la=ct.c_double(m.mu),ct.c_double(m.la)
f=np.empty(nd);K=np.empty(len(row));out=np.zeros(5)
def evaluate(u,p,tan=0):
    f.fill(0.)
    if tan:K.fill(0.)
    if lib.build(*inputs,ptr(u),ct.c_double(p*psi),mu,la,ptr(f),ptr(K),ptr(out),tan):raise ValueError('inverted')
    f[fixed]=0.
u0=np.zeros(nd)
evaluate(u0,0.,1)
kv=K.copy();kl=sp.csc_matrix((kv,row,Ptr),(nd,nd))
K0=(kl+kl.T-sp.diags(kl.diagonal())).tocsr()
def factor(val):
    if lib.factor(nd,ptr(Ptr),ptr(row),ptr(val)):raise ValueError('factor')
def solve(rhs):
    lib.solve(ptr(rhs))
def test():
    v=np.load('../folds/target16.npz')['U'][0].ravel().copy()
    p=22
    fr,kt=m.tangent(v,p*psi)
    evaluate(v,p,1)
    print('M',M.sum()/2*two*1e6,'g',len(row),'FE check',np.linalg.norm(f[m.free]-fr[m.free]),np.max(abs((kt[row,col].A1-K)[free[row]])),np.linalg.norm(f),out)
    A=K+4e6*mv+hold
    factor(A)
    r=f.copy();solve(r)
    print('solve residual',np.linalg.norm(((kt+4e6*M)@r-f)[m.free]))
    for k,fn in [('eval',lambda:evaluate(v,p)),('tan',lambda:evaluate(v,p,1)),('factor',lambda:factor(A)),('solve',lambda:solve(r)),('mass+K',lambda:M@v+K0@v)]:
        start=time.time()
        for j in range(12):fn()
        print(k,(time.time()-start)/12)
if __name__=='__main__':test()
