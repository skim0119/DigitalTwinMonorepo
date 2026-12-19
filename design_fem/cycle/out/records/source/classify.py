import numpy as np,sys,json,subprocess,os,math,shapely as sh
from pathlib import Path
env={'np':np,'Polygon':sh.Polygon}
from profile_r3 import *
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
active=np.array(ACTIVE);bodies=np.array(BODIES)
blank,outer,inside,vp=section();air=contour(inside[0]);vent=contour(vp[0]);pockets=[contour(p) for p in outer]
shell=contour(blank[0]);arm=shell.difference(air).difference(vent).difference(sh.union_all(pockets))
fold=sh.union_all(pockets).intersection(shell)
deep=sh.union_all([sh.intersection(g,sh.box(0,0,270,bodies[i-1,1,1]*.72)) for i,g in zip(active,pockets)])
for poly in [air,vent,fold,arm,deep]:sh.prepare(poly)
centre=np.mean(bodies[:,[0,3],0],axis=1);bounds=(bodies[1:,0,0]+bodies[:-1,3,0])/2.
zones=['Outside','Air chamber','Bore','Fold mouth','Deep fold','Guide hole','Tip vent','Joint gap']
def locate(xyz):
 x,z,y=xyz.T
 r=np.hypot(x,y)
 pos=np.searchsorted(bounds,z);b=pos+1;rad=bodies[pos,1,1]
 kind=np.zeros(len(r),'b')
 kind[(r<rad)&(z>=0)&(z<268.29943)]=7
 ang=np.mod(np.arctan2(y,x)+np.pi/6,np.pi/3)-np.pi/6
 g=np.hypot(r*np.cos(ang)-15+z/27,r*np.sin(ang))<(1-z/1080)
 kind[g&sh.contains_xy(arm,z,r)]=5
 kind[sh.contains_xy(fold,z,r)]=3
 kind[sh.contains_xy(deep,z,r)]=4
 kind[sh.contains_xy(vent,z,r)]=6
 inside=sh.contains_xy(air,z,r)&(z>=0)
 kind[inside]=1;kind[inside&(r<=(1.875-z*np.tan(np.deg2rad(.2))))]=2
 return np.c_[z,r,b,kind]
def get(case):
 d=Path('slices')/case
 f=d/'tool.bin'
 if not f.exists():subprocess.check_call(['./toolpath',d/'plate_1.gcode',f])
 dat=np.memmap(f,dtype='f',mode='r').reshape(-1,10)
 R=np.load(d.parent/(case.split('-')[0]+'.npy'))
 return d,dat,R
def points(dat,R,step=.18):
 ll=np.hypot(dat[:,2]-dat[:,0],dat[:,3]-dat[:,1])
 n=np.maximum(1,np.ceil(ll/step).astype('i'))
 ix=np.repeat(np.arange(len(ll)),n)
 a=((np.arange(len(ix))-(n.cumsum()-n)[ix]+.5)/n[ix])[:,None]
 xy=dat[ix,:2]*(1-a)+dat[ix,2:4]*a
 z=dat[ix,4]-dat[ix,5]*.5
 xyz=(np.c_[xy,z]-R[:3,3])@R[:3,:3]
 return np.c_[xyz,locate(xyz),dat[ix,7],(ll/n)[ix],(dat[:,8]/n)[ix],dat[ix,4],dat[ix,9],xy].astype('f')
def analyze(case):
 d,dat,R=get(case)
 info=json.load(open(d/'result.json'))['sliced_plates'][0]
 a=dat[dat[:,7]<=5]
 sup=np.zeros((21,len(zones)));dist=0;count=0
 path=d/'samples.bin'
 with open(path,'wb') as fp:
  for i in range(0,len(a),20000):
    pts=points(a[i:i+20000],R)
    pts.tofile(fp)
    s=pts[:,7]<=3
    np.add.at(sup,(pts[s,5].astype(int),pts[s,6].astype(int)),pts[s,8])
 np.savetxt(d/'support.csv',sup[1:],delimiter=',',header=','.join(zones),comments='',fmt='%.4f')
 print(case,round(info['total_predication']/3600,2),'h',round(info['filaments'][0]['total_used_g'],1),'g', 'support length by zone mm',sup.sum(0).round(1),'chamber',np.where(sup[:,1]>.01)[0],'fold',np.where(sup[:,4]>.01)[0],flush=True)
if __name__=='__main__':
 for n in sys.argv[1:]:
    analyze(n)
