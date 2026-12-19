from pathlib import Path as P
profile=P('../../fusion16/profile.py').read_text().replace('ACTIVE = (1,2,3,4,5,6,7,8,9,10,11,12,13,15,17,19)','BODIES=BODIES[:2]\nACTIVE=(1,2)').replace('if n!=19','if n!=2').replace('shell=[(0.,0.),(0.,3.75)]','shell=[(-10.,0.),(-10.,3.75),(0.,3.75)]').replace('air=[(-.5,0.),(-.5,bore(-.5))]','air=[(-11.,0.),(-11.,1.875),(0.,1.875)]')
P('profile_r3.py').write_text(profile)
exec(P('../../fusion16/solid.py').read_text().replace('from profile import','from profile_r3 import').replace('SpiRob-R3-OCC','SpiRob-R3-2link'))
exec(P('../surface.py').read_text().replace('../fusion16/SpiRob-R3-Fusion','SpiRob-R3-2link'))
