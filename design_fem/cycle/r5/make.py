from pathlib import Path as P
code=P('../../fusion16/solid.py').read_text().replace('from profile import','from profile_r3 import').replace('SpiRob-R3-OCC','R5-Five').replace('0.,270.','0.,100.')
exec(code.replace('    for dim in (2,1,0):','''    barb=occ.importShapes('../out/Pressure-hose-connector.step')
    mass(barb)
    arm=occ.fuse(arm,barb)[0]
    mass(arm)
    occ.synchronize()
    for y in [-8,-4,-1,.1,21,41,60,78,86,87.4,88,90]:
        print(y,[gm.model.isInside(3,arm[0][1],[r,y,0]) for r in [0,.6,.85,1.25,1.5,2]])
    for dim in (2,1,0):'''))
exec(P('../surface.py').read_text().replace('../fusion16/SpiRob-R3-Fusion','R5-Five'))
