import sys,os
sys.path[:0]=[os.getcwd(),os.path.join(os.getcwd(),'twist')]
from search import profile
import numpy as np, trimesh as tm,json
from pathlib import Path
from scipy.spatial import cKDTree
D=Path('KC3');M=324;N=101;F=16.37309;P=17.40;Z=9.;A=2.65;B=10.70;W=.88;T=2*np.pi*np.arange(M)/M
stations=[0,P,2*P];off=13.65
def ring(r,z):return np.array([r*np.cos(T),r*np.sin(T),z+0*T]).T
def mesh(rings,za,zb):
 v=np.vstack([np.concatenate(rings),[0.,0.,za],[0.,0.,zb]])
 i=np.arange(len(v)-2).reshape(-1,M);j=np.roll(i,-1,1)
 f=np.vstack([np.stack([i[:-1],j[:-1],j[1:]],-1).reshape(-1,3),np.stack([i[:-1],j[1:],i[1:]],-1).reshape(-1,3),np.stack([j[0],i[0],0*i[0]+len(v)-2],1),np.stack([i[-1],j[-1],0*i[0]+len(v)-1],1)])
 m=tm.Trimesh(v,f,process=False)
 assert m.is_volume
 return m
def surfaces(k):
 p=json.load(open('twist/best.json'))['K' if k=='K' else 'H']
 if k=='S':p[-1]=0
 f=profile(*p)
 # Thicken the target mid-surface by the envelope of balls of constant radius.
 # The rounding at tight turns prevents cusps in the offset walls.
 r=np.linspace(A,B,N);rr=np.linspace(A,B,(N-1)*3+1);tt=np.arange(M*3)*2*np.pi/(M*3)
 z=Z-f(rr,(-tt)%(np.pi*2));H=W/2
 lo=np.empty((N,M));hi=lo.copy()
 for i,R in enumerate(r):
  ids=np.flatnonzero(abs(rr-R)<H)
  v=np.arange(-int(np.ceil(H*len(tt)/2/np.pi/(R-H))),int(np.ceil(H*len(tt)/2/np.pi/(R-H)))+1)
  a=rr[ids,None];h2=H**2-(R-a)**2-2*R*a*(1-np.cos(v*2*np.pi/len(tt)))
  g,t=np.where(h2>=0);h=np.sqrt(h2[g,t])
  vals=z[ids[g],3*np.arange(M)[:,None]+v[t]-np.where(3*np.arange(M)[:,None]+v[t]>=M*3,M*3,0)]
  lo[i]=(vals-h).min(1);hi[i]=(vals+h).max(1)
 print(k,'range',lo.min(),hi.max(),'edge ptp',np.ptp(lo[[0,-1]],axis=1),np.ptp(hi[[0,-1]],axis=1),'min axial',np.min(hi-lo),flush=True)
 np.savez(D/f'{k}-skin.npz',lo=lo,hi=hi,r=r,z=z[::3,::3])
 return [ring(R,v) for R,v in zip(r,lo)],[ring(R,v) for R,v in zip(r,hi)]
def cyl(r,z,h,x=0,y=0):
 a=tm.creation.cylinder(r,h,sections=56);a.apply_translation([x,y,z+h/2]);return a
def textcut(k):
 # Strokes cut into the closed end disk
 strokes={'K':[[(-1.9,-3),(-1.9,3)],[(-1.9,-.6),(1.8,3)],[(-.8,.45),(1.9,-3)]],
 'S':[[(1.8,2.8),(-1.8,2.8)],[(-1.8,2.8),(-1.8,0)],[(-1.8,0),(1.8,0)],[(1.8,0),(1.8,-2.8)],[(1.8,-2.8),(-1.8,-2.8)]]}
 out=[]
 for a,b in strokes[k]:
  a=np.array(a);b=np.array(b);u=b-a
  t=tm.creation.box([np.linalg.norm(u)+.69,.87,.83]);t.apply_transform(tm.transformations.rotation_matrix(np.arctan2(u[1],u[0]),[0,0,1]));t.apply_translation([*(((a+b)/2)*[-1,1]),.015]) if False else t.apply_translation([*((a+b)/2),.015]);out.append(t)
 for t in out:t.apply_transform(np.diag([-1,1,1,1]))
 return out
def holes(x,y):
 # circular lower 270 degrees, 45 degree bridge roof on top
 R=1.32;a=np.linspace(np.pi*.75,2.25*np.pi,49)
 u=np.r_[R*np.cos(a),0]+x;v=np.r_[R*np.sin(a),R*np.sqrt(2)]+y
 m=tm.convex.convex_hull(np.vstack([np.array([u,v,u*0+h]).T for h in [-1,60]]))
 return m
def make(k):
 lo,hi=surfaces(k)
 rings=[ring(F-.48,0),ring(F,.48),ring(F,2.30),ring(3.5,2.30),ring(A,3.15)]
 for i,s in enumerate(stations):
  rings.extend([x+[0,0,s] for x in lo])
  rings.extend([ring(r,s+z) for r,z in [(B,7.68),(11.8,7.68),(13.4,8.96),(F,8.96),(F,13.),(3.80,20.8)]])
  if i<2:rings.extend([ring(3.30,s+20.8),ring(A,s+21.45)])
 # original hose barb profile extracted from reference
 m=tm.load('patterns/CAD/Ta3-R.stl')
 from shapely import LineString
 l=max(m.section(plane_normal=[0,1,0],plane_origin=[0,0,0]).discrete,key=lambda a:a[:,2].max())
 a=np.array(LineString(l[:,[0,2]]).simplify(.008).coords)
 tube=a[(a[:,1]>20.84)&(a[:,0]>0)]
 if tube[0,0]<1:tube=tube[::-1]
 print('barb',tube[[0,-1]])
 rings.extend([ring(r,2*P+z) for r,z in [(3.5,20.8),*tube,(1.35,20.8)]])
 for i,s in reversed(list(enumerate(stations))):
  rings.extend([ring(r,s+z) for r,z in [(1.35,20.06),(B,10.71)]])
  rings.extend([x+[0,0,s] for x in hi[::-1]])
  if i:rings.append(ring(1.35,s+hi[0][0,2]))
 m=mesh(rings,0,hi[0][0,2]);print('volume',m.volume,m.bounds,flush=True)
 a=np.arange(6)*np.pi/3
 cuts=[holes(off*np.cos(b),off*np.sin(b)) for b in a]+textcut(k)
 floor=tm.creation.box([50,10,80]);floor.apply_translation([0,-21,32]);cuts.append(floor)
 m=m.difference(cuts,engine='manifold');m.process(validate=True)
 print('check',m.is_volume,m.body_count,m.euler_number,m.bounds,m.volume,len(m.faces),flush=True)
 assert m.is_volume and m.body_count==1 and m.euler_number==-46
 m.export(D/f'{k}-3link.stl')
 # full length blockers for tendon paths plus a connected cavity blocker
 blocks=[cyl(2.26,-.15,51.5,off*np.cos(b),off*np.sin(b)) for b in a]
 R=[ring(2.,6.45)]
 for i,s in enumerate(stations):
  R.extend([x+[0,0,s] for x in [(lo[n]+hi[n])*.5 for n in range(0,N,2)]])
  R.extend([ring(r,s+z) for r,z in [(11.38,9),(11.38,11.35),(2.,20.73)]])
 R.append(ring(1.15,2*P+30.0))
 blocks.append(mesh(R,6.45,2*P+30.0))
 tm.util.concatenate(blocks).export(D/f'{k}-block.stl')
if __name__=='__main__':make(sys.argv[1])
