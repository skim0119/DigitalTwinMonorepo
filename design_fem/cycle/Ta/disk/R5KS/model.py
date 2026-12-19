import numpy as np,sys,os,json,trimesh as tm
from pathlib import Path
sys.path[:0]=['../../r5','twist',os.getcwd()]
import profile_r3 as orig
from search import profile
D=Path('R5KS');L=orig.BODIES[2][-1][0]
M=324;N=101;T=np.arange(M)*2*np.pi/M
deg=np.radians(2.55);ca=np.cos(deg);sa=np.sin(deg)
# local x,y,z = original Z,X,Y. Build Y follows arm axis, tilted to rest on the tapered rims
def ring(r,h):return np.stack((r*np.cos(T),r*np.sin(T),h+0*T),-1)
def disk(rings,z1,z2):
 v=np.vstack([np.concatenate(rings),[0,0,z1],[0,0,z2]])
 i=np.arange(len(v)-2).reshape(-1,M);j=np.roll(i,-1,1)
 f=np.vstack([np.stack([i[:-1],j[:-1],j[1:]],-1).reshape(-1,3),np.stack([i[:-1],j[1:],i[1:]],-1).reshape(-1,3),np.stack([j[0],i[0],0*i[0]+len(v)-2],1),np.stack([i[-1],j[-1],0*i[0]+len(v)-1],1)])
 m=tm.Trimesh(v,f,process=False)
 if m.volume<0:m.invert()
 assert m.is_volume;return m
def annulus(rings):
 v=np.concatenate(rings);i=np.arange(len(v)).reshape(-1,M);j=np.roll(i,-1,1);k=np.roll(i,-1,0);l=np.roll(j,-1,0)
 f=np.concatenate((np.stack([i,j,l],-1),np.stack([i,l,k],-1))).reshape(-1,3)
 m=tm.Trimesh(v,f,process=False)
 if m.volume<0:m.invert()
 assert m.is_volume;return m
def spec(i):
 a,b,c,d=orig.BODIES[i]
 sy=(d[0]-a[0])/17.19581;sr=b[1]/16.37309
 R=10.95*sr+.45*(4-i)/4;h=2.6*sr;top=a[0]+9.35*sy
 return h,R,top,sr,sy
def surfaces(k,i):
 p=json.load(open('twist/best.json'))['K' if k=='K' else 'H']
 if k=='S':p[-1]=0
 f=profile(*p);h,R,t,s,sy=spec(i)
 A=h+.30;B=R-.36
 r=np.linspace(A,B,N);rr=np.linspace(A,B,(N-1)*3+1);tt=np.arange(M*3)*2*np.pi/(M*3)
 u=(rr-A)/(B-A);scale=s*(.92 if k=='S' else 1.)
 base=t-.36-s*.5*(1+np.cos(np.pi*u))+(.18+(.88*u if k=='K' else 0.))*np.sin(np.pi*u)**2
 z=base[:,None]+scale*(f(2.65+8.05*u,tt)-.325*(1+np.cos(np.pi*u[:,None])))
 H=.45
 lo=np.empty((N,M));hi=lo.copy()
 for j,q in enumerate(r):
  ids=np.flatnonzero(abs(rr-q)<H)
  d=int(np.ceil(H*len(tt)/2/np.pi/(q-H)));v=np.arange(-d,d+1)
  a=rr[ids,None];h2=H**2-(q-a)**2-2*q*a*(1-np.cos(v*2*np.pi/len(tt)))
  g,m=np.where(h2>=0);l=np.sqrt(h2[g,m])
  vals=z[ids[g],(3*np.arange(M)[:,None]+v[m])%len(tt)]
  lo[j]=(vals-l).min(1);hi[j]=(vals+l).max(1)
 assert np.max(np.ptp(hi[[0,-1]],axis=1))<1e-5 and np.max(np.ptp(lo[[0,-1]],axis=1))<1e-5
 bot=orig.section()[2][0][5+9*i];a,b=bot
 chamber=a[0]+(r-a[1])*(b[0]-a[0])/(b[1]-a[1])
 gap=np.min(lo,1)-chamber
 roof=orig.section()[1][i][8]
 print(k,i+1,'hub R',h,R,'min gap',gap.min(),r[gap.argmin()],'roof',min(roof[0][0]-hi.max(1)),flush=True)
 np.savez(D/f'{k}{i}.npz',r=r,lo=lo,hi=hi)
 return r,lo,hi
def cutter(i):
 h,R,t,s,sy=spec(i)
 return [(h+.18,t-s-1.30),(R-.24,t-1.36),(R-.24,t+.84),(h+.18,t-s+1.)]
def holes(a,r=1.32,block=False):
 u=np.linspace(.75*np.pi,2.25*np.pi,49)
 xx=np.r_[np.cos(u),0]*r; yy=np.r_[np.sin(u),np.sqrt(2)]*r
 if block:xx,yy=r*np.cos(T[::6]),r*np.sin(T[::6])
 return [np.stack([xx+(15-z/27)*np.cos(a),yy+(15-z/27)*np.sin(a),0*xx+z],1) for z in (-.1,L+.1)]
def emboss(k):
 a={'S':[[(-1.48,1.82),(1.48,1.82)],[(-1.48,1.82),(-1.48,0)],[(-1.48,0),(1.48,0)],[(1.48,0),(1.48,-1.82)],[(1.48,-1.82),(-1.48,-1.82)]],
 'K':[[(-1.35,-1.82),(-1.35,1.82)],[(-1.35,-.3),(1.45,1.82)],[(-.25,.52),(1.45,-1.82)]]}
 out=[]
 for v,w in a[k]:
  v=np.array(v);w=np.array(w);u=w-v
  p=tm.creation.box([np.linalg.norm(u)+.5,.64,.55]);p.apply_transform(tm.transformations.rotation_matrix(np.arctan2(*u[::-1]),[0,0,1]));p.apply_translation([*((v+w)/2),L-.035]);out.append(p)
 return out
def make(k):
 # Actual R5 donor, cut precisely at shoulder between link 3 and joint 3.
 arm=tm.load('../../r5/slices/arm.stl')
 arm.vertices=arm.vertices[:,[2,0,1]].copy()
 clip=tm.creation.box([50,50,80]);clip.apply_translation([0,0,L-40]);arm=arm.intersection(clip)
 # Continue the moving hub with a solid terminal plug.
 seal=tm.creation.cylinder(1.62,L-50.22,sections=112);seal.apply_translation([0,0,(50.22+L)/2])
 arm=arm.union(seal)
 for i in range(3):
  h,R,t,s,sy=spec(i);r,lo,hi=surfaces(k,i)
  tool=tm.creation.revolve(np.array(cutter(i)+[cutter(i)[0]]),sections=M)
  arm=arm.difference(tool)
  skin=annulus([ring(h-.07,lo[0,0])]+[ring(q,z) for q,z in zip(r,lo)]+[ring(R+.08,lo[-1,0]),ring(R+.08,hi[-1,0])]+[ring(q,z) for q,z in zip(r[::-1],hi[::-1])]+[ring(h-.07,hi[0,0])])
  arm=arm.union(skin)
  print('link',i+1,arm.is_volume,arm.body_count,arm.euler_number,flush=True)
 arm=arm.difference([tm.convex.convex_hull(np.vstack(holes(a))) for a in np.arange(6)*np.pi/3]+emboss(k))
 print(k,arm.bounds,len(arm.faces),arm.body_count,arm.euler_number,arm.volume,arm.is_volume,flush=True)
 arm.export(D/f'{k}-3link.stl')
 out=tm.load(D/f'{k}-3link.stl')
 print('import check',out.is_volume,out.body_count,out.euler_number,out.is_winding_consistent,flush=True)
 assert out.is_volume and out.body_count==1 and out.euler_number==-70
if __name__=='__main__':make(sys.argv[1])
