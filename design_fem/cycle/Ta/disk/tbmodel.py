from tb import *
import trimesh as tm
x,w,k=c.geom(*par,121,300)
V=np.vstack([(x+sign*.16*w).reshape(-1,3) for sign in [1,-1]])
I=np.arange(len(V)).reshape(2,121,300);I=np.vstack([I[0],I[1,::-1]])
J=np.roll(I,-1,1);K=np.roll(I,-1,0);L=np.roll(J,-1,0)
F=np.vstack([np.stack(f,2).reshape(-1,3) for f in [(I,K,L),(I,L,J)]])
m=tm.Trimesh(V,F);print(m.is_volume,m.is_watertight,m.volume);assert m.is_volume;m.export('TB/TB-membrane.stl')
