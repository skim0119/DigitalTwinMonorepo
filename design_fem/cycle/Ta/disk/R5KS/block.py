from model import *
for k in 'KS':
 a=np.arange(6)*np.pi/3
 blocks=[tm.convex.convex_hull(np.vstack(holes(u,2.3,True))) for u in a]
 rings=[ring(1.15,-9.06),ring(1.15,-.5),ring(1.96,.4)]
 for i in range(3):
  q=np.load(D/f'{k}{i}.npz')
  h,R,t,s,sy=spec(i);aa=orig.BODIES[i][0][0]
  rings.extend([ring(3.25,aa+.15),ring(R+.45,t-2.9*sy),ring(R+.45,t-.05)])
  rings.extend([ring(r,v) for r,v in zip(q['r'][::-2],((q['lo']+q['hi'])/2+.26)[::-2])])
  rings.append(ring(1.95,t-s+.1))
 blocks.append(disk(rings,-9.06,50.7))
 for side in [-1,1]:
  box=tm.creation.box([5.6,15.1,L+.2]);box.apply_translation([side*7.,-7.8,L/2]);blocks.append(box)
 b=blocks[0].union(blocks[1:]);assert b.is_volume;b.export(D/f'{k}-block.stl')
