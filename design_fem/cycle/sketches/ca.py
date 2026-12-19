exec(open('sketches/concepts.py').read().split('fig=plt.figure')[0])
exec('def fill'+open('sketches/concepts.py').read().split('def fill')[1].split('def shape')[0])
fig=plt.figure(figsize=(14,8.9),facecolor=paper)
def label(x,y,t,n=12,c=ink,b=False,ha='left'):
 fig.text(x,y,t,fontsize=n,color=c,weight='bold' if b else 'normal',ha=ha)
label(.046,.927,'Ca    /    Four diaphragms in one SpiRob link',24,b=True)
label(.047,.88,'Three connected chambers share one air supply. Two gaps stay open to the outside.',14,muted)
for x,c,t in [(.048,solid,'TPU'),(.15,air,'Shared air path'),(.34,'white','Vented gap'),(.5,orange,'Flexible wall'),(.67,water,'Pressure force')]:
 fig.add_artist(plt.Rectangle((x,.826),.019,.019,transform=fig.transFigure,fc=c,ec=muted,lw=.6));label(x+.027,.827,t,11)
R=16.37309;H=17.19581
for j,d in enumerate([0,2.0]):
 left=.034+.481*j
 fig.add_artist(plt.Rectangle((left,.264),.451,.523,fc='white',ec='#cedde5',transform=fig.transFigure,zorder=-1))
 label(left+.017,.746,['01    Rest configuration','02    Intended deployment'][j],15,b=True)
 ax=fig.add_axes([left+.005,.282,.441,.44]);ax.axis('off');ax.set_aspect('equal');ax.set(xlim=(-19,19),ylim=(-2,28))
 u=np.linspace(0,1,75);r=2.6+7.2*u
 walls=[]
 for i in range(4):
  a=[6.85,9.48,11.58,14.14][i];b=[7.25,9.12,11.94,13.78][i]
  v=a+(b-a)*u+d*(i+(u if i%2 else 1-u))+.32*d*(-1)**i*np.sin(np.pi*u)
  walls.append(np.c_[r,v])
 a,b,c,e=walls
 top=4*d
 lower=[(0,-1),(2.37,-1),(2.366,0),(R,4.878),(R,5.8),(11.6,8.25),*a[::-1],*b,*c[::-1],*e,(11.6,13.52+top),(R,14.25+top),(R,15.015+top),(2.261,H+top),(2.26,H+1+top),(0,H+1+top)]
 # pressure boundary follows the inside of all four leaves
 inside=[(0,-2),(1.35,-2),(1.35,.75),(2.25,.75),(9.8,5.9),*a[::-1],(1.35,a[0,1]),(1.35,b[0,1]),*b,*c[::-1],(1.35,c[0,1]),(1.35,e[0,1]),*e,(9.8,14.98+top),(2.25,16.36+top),(1.35,16.36+top),(1.35,H+2+top),(0,H+2+top)]
 # thicken the floating outer hoop
 lower=lower[:6+2*len(u)]+[(10.85,b[-1,1]-.04),(10.85,c[-1,1]+.04)]+lower[6+2*len(u):]
 g=s.Polygon(lower)-s.Polygon(inside)
 for w in walls:g=g.union(s.LineString(w).buffer(.36))
 both=g.union(affine_transform(g,[-1,0,0,1,0,0])).buffer(0)
 print([(a.area,a.bounds) for a in s.get_parts(both)])
 space=s.box(-R-1,-.98,R+1,H+.98+top)-both
 chamber=next(p for p in space.geoms if p.contains(s.Point(0,5)))
 fill(ax,chamber,air,'none');fill(ax,both,solid,ink,1)
 for sign in [-1,1]:
  for i,w in enumerate(walls):
   ax.plot(sign*r,w[:,1],color=orange,lw=2.4,solid_capstyle='round')
   m=34 if i!=2 else 53
   z=w[m,1];k=(-1)**i
   arrow(ax,sign*r[m],z-k*(1.78 if i==1 or i==2 else 2.05),z-k*.44)
  ax.plot([sign*R]*2,[5.8,14.25+top],ls=':',color='#93a5b1')
 ax.plot([0,0],[-1,H+top+1],ls='--',lw=.8,color=muted)
 arrow(ax,0,-1.6,3.2)
 for k,z in enumerate([4.65+d*.35,10.53+d*2,15.25+d*3.65]):
  ax.text(0,z,str(k+1),ha='center',va='center',color='white',weight='bold',fontsize=9,bbox=dict(boxstyle='circle,pad=.2',fc=water,ec='none'))
 if not j:
  ax.annotate('Floating hoop',xy=(10.45,10.55),xytext=(11,22.6),fontsize=11,ha='center',color=ink,arrowprops=dict(arrowstyle='->',color=ink,connectionstyle='angle,angleA=180,angleB=68,rad=4'))
  ax.text(-10.1,22.5,'Same outer rims',ha='center',fontsize=11,color=muted)
  ax.annotate('',(-16.1,15.2),(-12,22),arrowprops=dict(arrowstyle='->',color=muted))
 else:
  arrow(ax,4.7,25.2,27.85,orange)
  for z in [10.2,18.9]:
   ax.annotate('vent',xy=(15.6,z),xytext=(11.6,z-.36),ha='center',fontsize=10,color=muted,arrowprops=dict(arrowstyle='->',color=muted))
label(.044,.201,'How the stroke adds up',14,b=True)
label(.044,.155,'The lower and upper chambers each flex one wall. The middle chamber flexes two walls apart.',12)
label(.044,.118,'The two hollow hubs carry air between stages. The middle hoop can move freely inside the gripping rims.',12)
label(.044,.052,'L3 section   •   Tendon routes omitted   •   Right side illustrates motion only   •   Stroke, elastic return and printability are unverified',11,muted)
fig.savefig('sketches/Ca.png',dpi=170);fig.savefig('sketches/Ca.pdf')
