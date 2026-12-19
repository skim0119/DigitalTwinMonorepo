import numpy as np, matplotlib.pyplot as plt,shapely as s
from matplotlib.patches import FancyArrowPatch
from matplotlib.lines import Line2D
from matplotlib.path import Path
from matplotlib.patches import PathPatch
import sys
sys.path.insert(0,'r5')
from classify import arm
from profile_r3 import BODIES
from shapely.affinity import affine_transform
from shapely.geometry.polygon import orient
Y=BODIES[2][0][0];R=16.37309;H=17.19581
ink='#132f45'; muted='#49667a'; solid='#95aebc'; air='#b8eafb'; water='#007ba5'; orange='#ce501c';paper='#f4f7f9'
plt.rcParams.update({'font.family':'DejaVu Sans','pdf.fonttype':42,'text.color':ink})
fig=plt.figure(figsize=(15,11.6),facecolor=paper)
def text(x,y,t,size=12,color=ink,b=False,**kw):fig.text(x,y,t,fontsize=size,color=color,weight='bold' if b else 'normal',**kw)
text(.04,.95,'SpiRob    /    More stroke inside the same link',24,b=True)
text(.04,.913,'L3 longitudinal section at rest     •     32.75 mm diameter     •     17.20 mm body height     •     Tendon holes omitted',13,muted)
for i,(c,t) in enumerate([(solid,'TPU'),(air,'Pressurized air'),('#ffffff','Open gap'),(orange,'Moving wall'),(water,'Pressure force')]):
 x=[.041,.134,.304,.443,.60][i]
 fig.add_artist(plt.Rectangle((x,.868),.018,.015,transform=fig.transFigure,fc=c,ec=muted,lw=.6));text(x+.025,.869,t,11)
text(.96,.869,'CONCEPT SKETCHES',10,muted,True,ha='right')
base=affine_transform(arm,[0,1,1,0,0,-Y]).intersection(s.box(0,-1,R+1,H+1))
env=s.Polygon([(0,-1),(2.37,-1),(2.366,0),(R,4.878),(R,15.015),(2.261,H),(2.26,H+1),(0,H+1)])
def curve(P,n=3):
 p=np.array(P)
 for i in range(n):
  q=np.stack([.75*p[:-1]+.25*p[1:],.25*p[:-1]+.75*p[1:]],1)
  p=np.vstack([p[0],q.reshape(-1,2),p[-1]])
 return p
def fill(ax,g,c,edge=ink,lw=1):
 if g.is_empty:return
 if g.geom_type!='Polygon':
  for part in getattr(g,'geoms',[]):fill(ax,part,c,edge,lw)
  return
 g=orient(g)
 ax.add_patch(PathPatch(Path.make_compound_path(*[Path(np.array(v.coords)) for v in [g.exterior,*g.interiors]]),facecolor=c,edgecolor=edge,lw=lw))
def arrow(a,x,y,z,col=water):
 a.add_patch(FancyArrowPatch((x,y),(x,z),arrowstyle='-|>',mutation_scale=12,color=col,lw=1.5,zorder=6))
def shape(i):
 hi=[(0,H+2),(1.35,H+2)]
 lo=[(0,-2),(1.35,-2),(1.35,.75),(2.25,.75),(11.175,7.13)]
 if i==0:return base,[],[(6,5.3,7.5)]
 if i==1:
  wall=curve([(2.6,8.4),(4.1,8.5),(5,10.75),(6.1,10.85),(7.4,7.95),(8.4,8.05),(9.5,10.55),(10.35,10.6),(11.175,9.35)])
  lo=lo[:-1]+[(11.175,6.75)]
  gap=[(2.6,14),(R,14.25),(R+1,14.25),(R+1,5.8),(R,5.8),(12.65,10.25)]
  ar=[(7.8,5.5,7.45)]
 if i==2:
  wall=curve([(4.6,8.25),(5.0,8.25),(5.1,11.6),(5.35,12.35),(6.3,12.7),(7.25,12.35),(7.6,11.5),(7.7,9.45),(8.3,9.2),(11.175,9.35)])
  gap=[(4.6,14.03),(R,14.25),(R+1,14.25),(R+1,5.8),(R,5.8),(12.65,10.25)]
  ar=[(6.33,8.45,11.85),(3.1,5.3,7.65)]
 if i==3:
  wall=curve([(2.6,8.0),(5,8.15),(9,8.55),(10.6,8.8)])
  upper=curve([(2.6,12.45),(5,12.4),(9,12.2),(10.6,12.1)])
  gap=[(2.6,10.5),*wall,(11.75,9.1),(R,5.8),(R+1,5.8),(R+1,14.25),(R,14.25),(11.75,11.5),*upper[::-1]]
  lo=lo[:-1]+[(10.6,6.55),*wall[::-1],(1.35,8),(1.35,12.45),*upper,(10.6,14.45),(2.25,16.35),(1.35,16.35)]
  g=env-s.Polygon(lo+hi[::-1])-s.Polygon(gap)
  return g.union(s.LineString(wall).buffer(.37)).union(s.LineString(upper).buffer(.37)),[wall,upper],[(7,5.75,7.85),(7,14.7,12.8)]
 g=env-s.Polygon(lo+list(wall[::-1])+[(1.35,wall[0,1])]+hi[::-1])-s.Polygon([*wall,*gap[::-1]])
 return g.union(s.LineString(wall).buffer(.37)),[wall],ar
titles=['R5   /   Shallow diaphragm','A   /   Corrugated diaphragm','B   /   Rolling sleeve','C   /   Two opposed diaphragms']
desc=[('The shallow cone lifts the central hub.','As it rises, membrane stretch resists further travel.'),('Two rounded ridges store extra wall length.','The ridges can flatten as the hub rises.','Watch for local snap-through and fused crests.'),('A deep annular fold wraps a wider central hub.','The fold can roll along the hub during extension.','Watch for radial ballooning and rubbing.'),('Two chambers share the bore and a floating waist.','Their faces push toward the waist, separating the rims.','Watch for face contact and a thin upper roof.')]
for i in range(4):
 x=.038+.478*(i%2);y=.475-.403*(i//2)
 fig.add_artist(plt.Rectangle((x,y),.446,.368,fc='white',ec='#d4dfe6',lw=.8,transform=fig.transFigure,zorder=-1))
 text(x+.018,y+.333,titles[i],16,b=True)
 ax=fig.add_axes([x+.012,y+.095,.422,.225]);ax.axis('off');ax.set_aspect('equal');ax.set_xlim(-20,20);ax.set_ylim(-2,20.3)
 g,walls,arr=shape(i)
 print(i,g.geom_type,g.is_valid,g.area)
 both=g.union(affine_transform(g,[-1,0,0,1,0,0]))
 space=s.box(-R-1,-.98,R+1,H+.98)-both
 chamber=next(p for p in space.geoms if p.contains(s.Point(0,5)))
 fill(ax,chamber,air,'none')
 fill(ax,both,solid,ink,1.0)
 ax.plot([0,0],[-1.6,19.4],ls=(0,(5,3)),color=muted,alpha=.65,lw=.85)
 for sign in [-1,1]:
  for wall in walls or [np.array([[2.65,8.0],[11.15,8.98]])]:
   ax.plot(sign*wall[:,0],wall[:,1],color=orange,lw=2.4,solid_capstyle='round')
  for u,v,z in arr:arrow(ax,sign*u,v,z)
  ax.plot([sign*R]*2,[5.8,14.25],ls=':',color='#93a5b1',lw=1)
 arrow(ax,0,-1.5,3.25)
 arrow(ax,3.6,17.7,20.25,orange)
 for n,line in enumerate(desc[i]):text(x+.018,y+.072-n*.025,line,11.3,muted if n else ink,b=n==0)
text(.04,.031,'Same external envelope at rest. Orange arrows indicate intended output motion. Stroke, elastic return and printability remain unverified.',11,muted)
fig.savefig('sketches/R5-concepts.png',dpi=170);fig.savefig('sketches/R5-concepts.pdf')
