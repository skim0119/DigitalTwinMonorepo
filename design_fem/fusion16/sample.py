from check_section import *
from shapely.geometry import LineString
import json
ss=section()
cav=contour(ss[2][0])
chambers=[]
for n in ACTIVE:
    a,b,c,d=BODIES[n-1]
    r=3.3*b[1]/16.37309
    e=cav.intersection(LineString([(a[0],r),(d[0],r)]))
    chambers.append(list(e.interpolate(.5,normalized=True).coords[0]))
p=g.intersection(LineString([(0,15),(270,5)]))
lands=[k.interpolate(.5,normalized=True).coords[0] for k in p.geoms]
print('lands',len(lands),len(chambers))
assert len(lands)==36
out=dict(lands=lands,air=chambers)
with open('../fusion16/samples.json','w') as f:json.dump(out,f)
