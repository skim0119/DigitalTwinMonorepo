import sys
sys.argv.append('0')
from last import *
import trimesh as tm
p=cases['E']
fem.profile=m.profile=lambda a,d,b,h,v,r,t:shaped(a,d,b,h,v,*p[7:],r,t)
x,w,k=geom(p,121,300);w[[0,-1]]=[0,0,1]
exec(Path('tbmodel.py').read_text().split('x,w,k=c.geom(*par,121,300)')[1].replace('TB/TB-membrane','TC/TC3-membrane'))
