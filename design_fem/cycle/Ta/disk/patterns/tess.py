import numpy as np,trimesh as tm
from pathlib import Path
D=Path('patterns');M=240
def turn(v):return tm.creation.revolve(np.array([*v,v[0]]),sections=M)
def cylinder(r,z,h,x=0,y=0):
 a=tm.creation.cylinder(r,h,sections=80);a.apply_translation([x,y,z+h/2]);return a
rim=16.37309
cap=turn([(0,0),(15.87,0),(rim,.5),(rim,2.25),(3.55,2.25),(2.65,3.15),(2.65,4.2),(2.48,4.45),(2.48,6.95),(0,6.9)])
shell=turn([(12.,7.96),(12.65,7.96),(14.12,9.72),(15.68,9.72),(rim,11.9),(rim,13.0),(3.8,20.8),(1.35,20.8),(1.35,20.4),(10.92,11.05),(10.92,10.65),(12.,10.65)])
orig=tm.load(D/'CAD/Ta3-R.stl')
barb=orig.intersection(cylinder(3.72,20.6,12))
shell=shell.union(barb)
holes=[cylinder(.96,-1,17,13.65*np.cos(a),13.65*np.sin(a)) for a in np.arange(6)*np.pi/3]
holes.append(cylinder(.82,-1,4,16.25*np.cos(np.pi/6),16.25*np.sin(np.pi/6)))
shell=shell.difference(holes[:-1]);cap=cap.difference(holes)
for j in 'ABC':
 m=tm.load(D/f'cores/Ta{j}.stl');m.apply_transform(np.diag([1,-1,-1,1]));m.apply_translation([0,0,12.8])
 m=m.difference([cylinder(2.78,10.35,4),turn([(10.59,11.),(13.,11.),(13.,14.),(10.59,14.)])])
 a=m.union([cap,shell]);a.process(validate=True)
 print(j,a.is_volume,a.volume,a.euler_number,a.body_count,flush=True)
 if a.is_volume and a.body_count==1 and a.euler_number==-22:a.export(D/f'review/{j}.stl')
