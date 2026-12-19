import numpy as np,sys,os
from profile import *
from shapely.geometry import Polygon
from shapely.validation import explain_validity
def trace(arc):
    if len(arc)==2:return [arc[0]]
    a,b,c=map(np.array,arc)
    m=np.array([b-a,c-a])
    o=a+np.linalg.solve(m,(m*m).sum(axis=1)/2)
    u,v=np.arctan2(*((np.array([a,c])-o).T[::-1]))
    d=(v-u+np.pi)%(2*np.pi)-np.pi
    t=np.linspace(u,u+d,64,endpoint=False)
    return list(o+np.linalg.norm(a-o)*np.c_[np.cos(t),np.sin(t)])
def contour(loop):
    points=[p for edge in loop for p in trace(edge)]
    g=Polygon(points)
    assert g.is_valid,explain_validity(g)
    return g
g=None
for i,loops in enumerate(section()):
    for path in loops:
        f=contour(path)
        g=f if g is None else g.difference(f)
    print('stage',i, g.geom_type,round(g.area*g.centroid.y*math.tau,3))
    assert g.geom_type=='Polygon' and not g.interiors
print('air end',section()[2][0][-2],section()[3][0][0])
os.chdir('../folds')
sys.argv=['target16.py','0.4','.4','full','cone','5.25','10.5','.8']
e={}
exec(open('target16.py').read().split('from solver import Model')[0],e)
orig=Polygon(e['inner']+e['outer'][::-1])
print('deviation from sampled .4mm study meridian, mm',orig.boundary.hausdorff_distance(g.boundary))
print('areas',orig.area,g.area)
for i,loop in enumerate(section()[1]):print('outer',i+1,min([math.dist(a[0],a[-1]) for a in loop]))
