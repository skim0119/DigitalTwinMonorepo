from profile import *
import gmsh as gm
gm.initialize()
gm.option.setNumber('General.Terminal',0)
gm.model.add('SpiRob-R3')
occ=gm.model.occ
def pt(p):
    return occ.addPoint(p[1],p[0],0.)
def turn(path):
    start=last=pt(path[0][0]);edges=[]
    for j,e in enumerate(path):
        end=start if j==len(path)-1 else pt(e[-1])
        if len(e)==2:edges.append(occ.addLine(last,end))
        else:edges.append(occ.addCircleArc(last,pt(e[1]),end,center=False))
        last=end
    face=occ.addPlaneSurface([occ.addCurveLoop(edges)])
    result=occ.revolve([(2,face)],0,0,0,0,1,0,math.tau)
    return [a for a in result if a[0]==3]
def mass(a):
    assert len(a)==1
    print('body',a[0],occ.getMass(*a[0]),flush=True)
def build():
    blank,outer,inner,vent=section()
    arm=turn(blank[0])
    mass(arm)
    for cutters in (outer,inner,vent):
        tools=[turn(p)[0] for p in cutters]
        arm=occ.cut(arm,tools)[0]
        mass(arm)
    # One oblique circular loft, partners rotated around the arm axis.
    paths=[]
    for n in range(6):
        if n==0:
            wires=[]
            for y in [0.,270.]:
                c=occ.addCircle(0,y,15-y/27,1-y/1080,zAxis=[0,1,0],xAxis=[1,0,0])
                wires.append(occ.addWire([c],checkClosed=True))
            tool=occ.addThruSections(wires,makeSolid=True,makeRuled=True)
        else:
            tool=occ.copy([paths[0]])
            occ.rotate(tool,0,0,0,0,1,0,n*math.pi/3)
        paths.extend(tool)
    for k,tool in enumerate(paths):
        arm=occ.cut(arm,[tool])[0]
        mass(arm)
    for dim in (2,1,0):
        occ.synchronize()
        loose=[(d,k) for d,k in occ.getEntities(dim) if len(gm.model.getAdjacencies(d,k)[0])==0]
        if loose:occ.remove(loose,recursive=False)
    occ.synchronize()
    assert len(occ.getEntities(3))==1
    print('faces',len(occ.getEntities(2)))
    gm.write('SpiRob-R3-OCC.step')
    gm.clear();gm.model.add('Check')
    imported=occ.importShapes('SpiRob-R3-OCC.step')
    occ.synchronize()
    mass(imported)
    print(occ.getBoundingBox(*imported[0]))
build()
gm.finalize()
