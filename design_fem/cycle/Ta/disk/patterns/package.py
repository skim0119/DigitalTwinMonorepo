from ref import *
import csv,zipfile
with open(root/'screen.csv','w') as f:
 w=csv.writer(f);w.writerow('trial spans_r pattern phase lean amplitude_or_arm_angle phase_or_offset width count radial_grade crest_grade crest_phase twist_0.5 twist_1 twist_2 lift_0.5 lift_1 lift_2 max_residual'.split())
 for g,n in [('scan?',11),('step?',16),('grade?',13),('final?',21)]:
  for name,p,t,d,err in get(g):w.writerow([name,n,*p,*([0]*(10-len(p))),*t,*d,err])
with zipfile.ZipFile(root/'Ta3-design-review.zip','w',compression=zipfile.ZIP_DEFLATED,compresslevel=4) as z:
 for f in list((root/'CAD').glob('*.step'))+[root/q for q in ('cycles.csv','screen.csv','patterns.png','fields.png','cycles.pdf','selected.json','notes.txt','review/layers.png','review/Ta3-ABC-review.3mf')]:
  z.write(f,f.relative_to(root))
 for k in 'ABC':
  z.write(root/'review'/f'{k}.stl',f'CAD/Ta3-{k}.stl')
  z.write(root/'cores'/f'{k}-membrane.stl',f'Membranes/{k}.stl')
 for k in 'ABCUR':
  z.write(root/'runs'/(k+'mesh')/'data.csv',f'Mesh-check/{k}.csv')
