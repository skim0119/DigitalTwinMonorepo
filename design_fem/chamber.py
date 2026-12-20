"""Single sealed-end chamber based on the middle R5 link, lengths in mm."""
from pathlib import Path
import sys
import gmsh as gm
import numpy as np
from shapely.geometry import Polygon
from folds.solver import Model

OUT = Path(__file__).resolve().parents[1]/'data/design_fem/chamber'
OUT.mkdir(exist_ok=True, parents=True)
# (number of annular troughs, depth relative to slope, hub drop)
CASES = {'R5':(0,0,1), 'one':(1,1.5,1), 'two':(2,.8,1),
         'three':(3,.55,1), 'four':(4,.3,1), 'flat':(0,0,0),
         'two_low':(2,.55,.5), 'two_flat':(2,.85,0),
         'three_flat':(3,.6,0), 'one_low':(1,1,.5),
         'wide':(1,1.7,0), 'wide2':(1,2.1,0), 'mid':(1,1.85,.4),
         'pair':(2,1.1,0), 'pair2':(2,1.1,1),
         'arch':(1,-1.5,1), 'arch2':(1,-2,1), 'arch3':(1,-2,1.5),
         'outpair':(2,-1.2,1), 'outpair2':(2,-1.5,1.5),
         'a14':(1,-1.4,1.5), 'a15':(1,-1.5,1.5), 'a16':(1,-1.6,1.5),
         'a17':(1,-1.7,2), 'a18':(1,-1.8,2.5)}

def geometry(name, size, paired=False):
    count, depth, drop = CASES[name]
    # Offset both faces along the normal. Keep short lands for the junctions.
    r = np.linspace(2.82,11.0,161)
    k = 2*np.pi*count/np.ptp(r)
    angle = k*(r-r[0])
    slope = drop/8.575 - depth*k*np.sin(angle)/2
    z = (3.7 if paired else 10.35) + (r-11.175)*drop/8.575 - depth*(1-np.cos(angle))/2
    z -= .36*np.hypot(1,drop/8.575)
    curvature = abs(depth*k*k*np.cos(angle)/2)/(1+slope*slope)**1.5
    assert max(curvature)*.36 < .95
    normal = .36*np.c_[-slope,np.ones_like(r)]/np.hypot(1,slope)[:,None]
    lower, upper = [np.c_[r,z]+sign*normal for sign in (-1,1)]
    # Radial/axial coordinates. Inlet, chamber floor, sidewall, diaphragm, cap.
    wet = [(1.75,0),(1.35,1),(1.35,1.75),(2.25,1.75),
           (11.175,8.1),(11.175,lower[-1,1]),lower[::-1],
           (0,lower[0,1])]
    dry = [(0,lower[0,1]+1.6),(1.35,lower[0,1]+1.6),(1.35,18.196),
           (3.23,18.196),(16.373,15.965),(16.373,15.25),(2.6,15),
           (2.6,upper[0,1]),upper,(11.625,upper[-1,1]),(12.625,11.25),
           (16.373,6.8),(16.373,6.13),(3.38,1),(3.75,0)]
    if paired:
        wet=[(11.175,0),*wet[5:]]
        dry=[*dry[:2],(1.35,9.098),(3.23,9.098),(16.373,7.9),
             (16.373,7.15),(2.6,7.0),(2.6,upper[0,1]),upper,
             (11.625,upper[-1,1]),(12.625,4.6),(16.373,1.1),(16.373,0)]
    # Keep the outside wall below the inclined cavity floor.
    gm.initialize()
    try:
        gm.option.setNumber('General.Terminal',0)
        geo=gm.model.geo
        def point(q):
            a,b=q
            return geo.addPoint(a,b,0,min(size,.21,size*.31) if ((paired and b<5) or 6.9<b<10.8) and a<12 else size)
        start=prev=point(wet[0])
        lines=[]
        for q in wet[1:]+dry:
            if isinstance(q,np.ndarray):
                ids=[point(v) for v in q]
                lines.extend([geo.addLine(prev,ids[0]),geo.addSpline(ids)])
                prev=ids[-1]
            else:
                nxt=point(q)
                lines.append(geo.addLine(prev,nxt))
                prev=nxt
        lines.append(geo.addLine(prev,start))
        geo.addPlaneSurface([geo.addCurveLoop(lines)])
        geo.synchronize()
        mesh=gm.model.mesh
        mesh.generate(2)
        tags,xyz,_=mesh.getNodes()
        used,idx=np.unique(mesh.getElementsByType(2)[1],return_inverse=True)
        p=xyz.reshape(-1,3)[np.argsort(tags)[np.searchsorted(np.sort(tags),used)],:2]
        edges=[]
        for line in lines:
            seg=np.searchsorted(used,mesh.getElementsByType(1,line)[1]).reshape(-1,2)
            edges.extend(seg)
            if line==lines[len(wet)-1]:
                wet_edges={tuple(sorted(v)) for v in edges}
        m=Model(p,idx.reshape(-1,3),wet_edges)
        assert np.isclose(m.X[m.edges[-1,-1],0],0)
        mids={tuple(sorted((a,b))):c for a,c,b in m.outline}
        loop=np.array([[a,mids[tuple(sorted((a,b)))]] for a,b in edges]).ravel()
        assert Polygon(m.X[loop]).is_valid
        m.tip=np.argmin(np.linalg.norm(m.X-[3.23,9.098 if paired else 18.196],axis=1))
        return m,loop
    finally:
        gm.finalize()

def run(name,size,step):
    m,loop=geometry(name,size)
    rows=[[0,0]]
    frames=[m.X[loop]]
    print(name,len(m.t),flush=True)
    for pressure,u,_,_ in m.trace(step):
        section=(m.X+u)[loop]
        if not Polygon(section).is_valid:
            print('contact',flush=True)
            break
        frames.append(section)
        rows.append([pressure,u[m.tip,1]])
        if pressure>=6:
            break
    rows=np.array(rows)
    np.savez(OUT/f'{name}-{size}.npz',curve=rows,section=frames,wet=2*len(m.edges)+1)
    print(name,rows[::3].round(3),rows[-1],flush=True)

if __name__=='__main__':
    for name in sys.argv[3:] or CASES:
        run(name,float(sys.argv[1]),float(sys.argv[2]))
