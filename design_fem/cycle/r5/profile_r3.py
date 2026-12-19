import os
exec(open(os.path.join(os.path.dirname(__file__),'../barb/profile_r3.py')).read().split('BODIES=BODIES[:2]')[0])
BODIES=[(a if i==0 else (a[0],a[1]*.7),b,c,(d[0],d[1]*.7) if i<4 else d) for i,(a,b,c,d) in enumerate(BODIES[:5])]
LENGTH=BODIES[-1][-1][0]
ACTIVE=range(1,6)
WALL=float(os.environ.get('WALL','.72'))
exec('def rounded'+open(os.path.join(os.path.dirname(__file__),'../barb/profile_r3.py')).read().split('def rounded')[1].split('def section')[0])
HUB=float(os.getenv('HUB','2.6'))
DEP=float(os.getenv('DEP','1.0'))
RAD=float(os.getenv('RAD','10.95'))
def section():
 shell=[(0.,0.),(0.,3.75)]
 ext=[]
 air=[(-.5,0.),(-.5,1.75),(0.,1.75),(1.,1.35)]
 for n,(a,b,c,d) in enumerate(BODIES,1):
    shell.extend((a,b,c,d))
    sy=(d[0]-a[0])/17.19581
    sr=b[1]/16.37309
    z=a[0]+9.35*sy
    R=RAD*sr+float(os.getenv("EXTRA",".45"))*(5-n)/4
    hub=HUB*sr
    slope=DEP*sr/(R-hub)
    offset=WALL*math.hypot(1,slope)
    def top(r):return z+slope*(r-R)
    def low(r):return top(r)-offset
    op=[(a[0]+5.8*sy,b[1]),(z+.9, R+1.45,.68),(top(R+.45),R+.45,.65),(top(hub),hub,.55),(a[0]+14.0*sy,hub,.6),(a[0]+14.25*sy,b[1])]
    ext.append(op+[(op[-1][0],b[1]+.7),(op[0][0],b[1]+.7)])
    t=low(R)
    air.extend([(a[0]+.75*sy,1.35),(a[0]+.75*sy,2.25*sr),(t-1.5*sy,R,.85),(t,R,.55)])
    if DEP:air.append((low(hub),hub,.65))
    t=low(hub)
    if n<5:air.append((t,1.35))
    else:air.append((t,0.))
 shell.append((LENGTH,0.))
 vent=[(t+1.6,0.),(t+1.6,1.35),(LENGTH+1,1.35),(LENGTH+1,0.)]
 return [[rounded(p+[p[0]]) for p in loops] for loops in [[shell],ext,[air],[vent]]]
