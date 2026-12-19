import numpy as np, matplotlib.pyplot as p
from matplotlib.patches import Circle
ink='#17344a';teal='#007e79';orange='#c05626'
p.rcParams.update({'text.color':ink,'font.family':'DejaVu Sans','font.size':11})
f,A=p.subplots(1,3,figsize=(12,4.6));f.subplots_adjust(left=.025,right=.98,top=.76,bottom=.2,wspace=.08)
f.text(.036,.9,'A spiral pleat that unwinds as the hub lifts',fontsize=20,weight='bold')
f.text(.037,.829,'Concept sketch   /   Five rounded pleats in one sealed sheet   /   Illustrative dimensions, no FEM',color='#516c81')
def xy(r,t):return r*np.array([np.cos(t),np.sin(t)])
R=10.7;r=2.65
for i,a in enumerate(A[:2]):
 a.set(aspect='equal',xlim=(-13,13),ylim=(-12,12));a.axis('off')
 a.set_title(['Vented  ·  molded rest shape','Pressurized  ·  hub rises'][i],weight='bold')
 d=np.deg2rad(55);h=[1.5,4][i];u=np.arccos(np.cos(d)+(h*h-2.25)/(2*R*r))
 a.add_patch(Circle((0,0),R,fc='#e5f2f1',ec=ink,lw=2))
 for t in np.arange(5)*2*np.pi/5:
  for phase,col in [(0,teal),(.55,orange)]:
   x=xy(r,t+phase+u);y=xy(R,t+phase)
   a.plot(*np.array([x,y]).T,c=col,lw=2,ls='-' if phase==0 else '--')
 a.add_patch(Circle((0,0),r,color=ink,zorder=4))
 a.plot(*np.array([[0,0],xy(2.25,np.pi/2+u-d)]).T,c='white',lw=3,zorder=5)
 if i:
  a.annotate('',(4,2.9),(0,5),arrowprops=dict(arrowstyle='->',color=ink,lw=2,connectionstyle='arc3,rad=-.3'))
 a.text(0,-13,['Hub height 1.5 mm','4 mm high   /   ~19° clockwise'][i],ha='center')
a=A[2];a.axis('off');a.set(xlim=(-12,12),ylim=(-2,12));a.set_title('One ridge viewed from the side',weight='bold')
for h,y,c in [(1.5,6.5,ink),(4,0,teal)]:
 L=np.sqrt(R**2+r**2-2*R*r*np.cos(d)+2.25);b=np.sqrt(L**2-h**2)
 a.plot([-10,10],[y,y],ls=':',c='#8499a7')
 a.plot([-9,-9+b],[y,y+h],lw=3,c=c)
 a.plot([-9+b,-9+b+4],[y+h]*2,lw=7,c=c)
 a.scatter([-9],[y],c=ink,s=65,zorder=5)
 a.text(8,y+h-.25,f'{h:g} mm',ha='center',color=c)
a.text(-10,10,'Fixed rim',size=10);a.text(0,10,'Moving hub',size=10)
a.text(0,-2,'Same length, shorter projection',ha='center')
f.text(.055,.045,'━━  Ridge',color=teal,weight='bold');f.text(.178,.045,'– – –  Valley',color=orange,weight='bold')
f.text(.377,.045,'The white mark tracks hub rotation. Fold ends would taper into the rims.',size=10)
f.savefig('spiral-pleat.png',dpi=145)
