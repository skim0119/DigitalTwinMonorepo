"""Displacement-controlled axisymmetric diaphragm study, mm, MPa, N."""
from pathlib import Path
import sys
import numpy as np
from scipy.sparse.linalg import spsolve
from folds.solver import Model

OUT = Path(__file__).resolve().parents[1] / 'data/design_fem/membrane'
OUT.mkdir(parents=True, exist_ok=True)
# Middle R5 link, with the rim and hub idealized as rigid.
HUB, RIM, WALL = 2.6, 10.95 + .45/2, .72
PSI = .006894757293
CASES = {'Flat': (0,0), 'R5': (1,0), 'Crest': (1,1.5),
         'Trough': (1,-1.5), 'Wave': (1,1.2), 'Reverse': (1,-1.2),
         'Low': (1,1), 'High': (1,2), 'Deep': (1,2.5), 'Bowl': (1,-2),
         'T14': (1,-1.4), 'T16': (1,-1.6), 'T17': (1,-1.7)}

def profile(name, x):
    depth, amp = CASES[name]
    angle = 2*np.pi*x
    if name in ('Wave','Reverse'):
        wave = np.sin(angle)
        derivative = 2*np.pi*np.cos(angle)
    else:
        wave = (1-np.cos(angle))/2
        derivative = np.pi*np.sin(angle)
    return depth*(x-1)+amp*wave, (depth+amp*derivative)/(RIM-HUB)

def study(name, n, layers, step=.2):
    # Normal offsets preserve thickness throughout the corrugation.
    x = np.linspace(0,1,n+1)
    z, slope = profile(name,x)
    h = np.linspace(-WALL/2,WALL/2,layers+1)[:,None]/np.hypot(1,slope)
    p = np.stack([HUB+(RIM-HUB)*x-h*slope,z+h],axis=-1).reshape(-1,2)
    grid = np.arange(len(p)).reshape(layers+1,-1)
    a,b,c,d = [v.ravel() for v in (grid[:-1,:-1],grid[:-1,1:],grid[1:,:-1],grid[1:,1:])]
    t = np.vstack([np.c_[a,b,c],np.c_[c,b,d]])
    m = Model(p,t,{(i,i+1) for i in range(n)})
    # Wet boundary must run inward for positive axial pressure.
    if m.edges[0,0] == 0:
        m.edges = m.edges[::-1,::-1].copy()
    assert m.edges[-1,-1] == 0
    ends = []
    for side in (0,-1):
        ids = grid[:,side]
        ends.append(np.unique(m.outline[np.isin(m.outline[:,[0,2]],ids).all(1)]))
    hub, rim = ends
    free = np.setdiff1d(np.arange(m.X.size),(2*np.r_[hub,rim][:,None]+[0,1]).ravel())
    lift = np.zeros(m.X.size)
    lift[2*hub+1] = 1
    # Include the end-cap pressure thrust, per radian.
    thrust = p[0,0]**2/2
    def force(u):
        f = m.load(m.X+u.reshape(-1,2))
        f[2*hub[0]+1] += thrust
        return f
    assert np.isclose(force(0*lift)[1::2].sum(),p[n,0]**2/2)
    u = np.zeros_like(lift)
    pressure = 0.
    delta = np.zeros_like(lift)
    delta[1::2] = step*np.clip((RIM-m.X[:,0])/(RIM-HUB),0,1)
    delta[2*hub+1] = step
    delta[2*rim+1] = 0
    yield 0.,0.,0.
    for travel in np.arange(step,7.01,step):
        previous = u.copy()
        u += delta
        for _ in range(24):
            f,K = m.tangent(u,pressure)
            f[2*hub[0]+1] -= pressure*thrust
            residual = np.r_[f[free],lift@f]
            if np.linalg.norm(residual)<1e-7:
                break
            F = force(u)
            A = K[free][:,free]
            v,w = spsolve(A.tocsc(),np.c_[-f[free],F[free]]).T
            row = (K.T@lift)[free]
            dp = (lift@f+row@v)/(lift@F-row@w)
            u[free] += v+w*dp
            pressure += dp
        else:
            raise RuntimeError((name,travel))
        delta = u-previous
        yield travel,pressure/PSI,m.state(u,pressure,False)[1].max()
        if pressure/PSI>22:
            break

if __name__ == '__main__':
    n,layers = map(int,sys.argv[1:3])
    for name in sys.argv[3:] or CASES:
        rows = list(study(name,n,layers))
        np.savetxt(OUT/f'{name}-{n}-{layers}.csv',rows,delimiter=',',
                   header='link_mm,psi,peak_principal_strain',comments='')
        print(name,np.round(rows[::5],3),flush=True)
