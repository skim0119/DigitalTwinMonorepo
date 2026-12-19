from body import *
for k in 'KS':
 data=np.load(D/f'{k}-skin.npz');lo,hi=[[ring(R,z) for R,z in zip(data['r'],data[q])] for q in ('lo','hi')]
 a=np.arange(6)*np.pi/3
 blocks=[cyl(2.2,-.15,51.5,off*np.cos(b),off*np.sin(b)) for b in a]
 R=[ring(2.,6.45)]
 for i,s in enumerate(stations):
  R.extend([x+[0,0,s-.22] for x in [(lo[n]+hi[n])*.5 for n in range(0,N,2)]])
  R.extend([ring(r,s+z) for r,z in [(11.38,9),(11.38,11.35),(2.,20.73)]])
 R.append(ring(1.15,2*P+30.0))
 blocks.append(mesh(R,6.45,2*P+30.0))
 for x in (-6.825,6.825):
  b=tm.creation.box([5.12,14.2,51.8]);b.apply_translation([x,-7.42,25.5]);blocks.append(b)
 blocker=blocks[0].union(blocks[1:]);assert blocker.is_volume
 blocker.export(D/f'{k}-block.stl')
