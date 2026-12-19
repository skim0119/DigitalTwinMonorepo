from pathlib import Path as P
p=P('../coupon/profile_r3.py').read_text().replace('(-10.,0.),(-10.,3.75),','(0.,0.),').replace('(-11.,0.),(-11.,1.875)','(-.5,0.),(-.5,1.875)')
P('profile_r3.py').write_text(p)
code=P('../../fusion16/solid.py').read_text().replace('from profile import','from profile_r3 import').replace('SpiRob-R3-OCC','R3-Barb').replace('0.,270.','0.,45.')
exec(code.replace('    for dim in (2,1,0):','''    src=occ.importShapes('nozzle-source.step')
    occ.translate(src,.05,0,.001477371938)
    barb=occ.intersect(src,[(3,occ.addCylinder(0,-10,0,0,10,0,3.9))])[0]
    mass(barb)
    print(occ.getBoundingBox(*barb[0]))
    arm=occ.fuse(arm,barb)[0]
    mass(arm)
    occ.synchronize()
    for y in [-8,-4,-1,0.2,21.5,23,27,33,39]:
        print(y,[gm.model.isInside(3,arm[0][1],[r,y,0]) for r in [0,.7,.85,1.3,1.8,2]])
    for dim in (2,1,0):'''))
exec(P('../surface.py').read_text().replace('../fusion16/SpiRob-R3-Fusion','R3-Barb'))
