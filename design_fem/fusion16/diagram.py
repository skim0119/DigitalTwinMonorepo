from check_section import *
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from shapely.affinity import scale
from shapely.geometry import box
os.chdir('../fusion16')
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.grid':False,'axes.edgecolor':'#b9c8d2','text.color':'#142d44','axes.labelcolor':'#49657a','xtick.color':'#49657a','ytick.color':'#49657a','pdf.fonttype':42})
fig=plt.figure(figsize=(14,8),facecolor='white')
ink='#142d44';gray='#49657a';edge='#244563';solid='#789ab3';blue='#7de1df';teal='#007772';orange='#b84619'
fig.text(.05,.932,'SpiRob R3   /   16 inverted cones',size=23,weight='bold')
fig.text(.05,.887,'Longitudinal section at rest   ·   20 bodies   ·   268.30 mm overall   ·   36.36 mm maximum diameter',size=12,color=gray)
fig.legend(handles=[Line2D([0],[0],lw=6,color=solid,label='Arm'),Line2D([0],[0],lw=6,color=blue,label='Air passage'),Line2D([0],[0],lw=1.6,ls='--',color=orange,label='Tendon axis')],loc='upper right',bbox_to_anchor=(.965,.967),frameon=False,ncol=3,fontsize=11)
air=contour(section()[2][0]).intersection(box(0,0,LENGTH,40))
hole=Polygon([(-.01,14.),(270,4.25),(270,5.75),(-.01,16.)])
arm=g.difference(hole)
def panel(ax,x0,x1,h,cut,detail=False):
    ax.set_aspect('equal');ax.set_xlim(x0,x1);ax.set_ylim(-h,h)
    ax.set_yticks([]);ax.tick_params(axis='x',labelsize=9)
    for s in [-1,1]:
        a=scale(air,yfact=s,origin=(0,0))
        ax.fill(*a.exterior.xy,facecolor=blue,edgecolor='none')
        for pol in (arm.geoms if cut else [g]):
            v=scale(pol,yfact=s,origin=(0,0))
            ax.fill(*v.exterior.xy,fc=solid,ec=edge,lw=.7 if detail else .45)
        if cut:ax.plot([0,268.3],[s*15,s*(15-LENGTH/27)],color=orange,ls='--',lw=1.15)
    ax.axhline(0,ls=':',color=gray,lw=.72)
ax=fig.add_axes([.048,.53,.91,.319]);panel(ax,-3,272,24,True)
for i,(a,b,c,d) in enumerate(BODIES,1):
    ax.text((a[0]+d[0])*.5,20.3,str(i),size=9.5,color=teal if i in ACTIVE else gray,ha='center',weight='bold')
ax.set_xticks([0,40,80,120,160,200,240,268.3])
fig.text(.05,.484,'Body 3   /   Diaphragm and air feed',size=14,weight='bold')
fig.text(.563,.484,'Body 19   /   End seal and vent',size=14,weight='bold')
ax=fig.add_axes([.055,.112,.407,.34]);panel(ax,29,74,17,False,True)
ax.set_xticks([30,40,50,60,70])
ax.text(46.8,10.5,'Fold',ha='right',color=ink,fontsize=10,weight='bold',bbox=dict(fc='white',ec='none',pad=1.5))
ax.annotate('',xy=(53.65,9.58),xytext=(47,10.5),arrowprops=dict(arrowstyle='->',lw=1.25,color=ink))
ax=fig.add_axes([.556,.112,.404,.34]);panel(ax,246,270,8.1,True,True)
ax.set_xticks([248,252,256,260,264,268])
ax.annotate('1.25 mm seal',xy=(256.4,0),xytext=(251.35,6.2),fontsize=10,weight='bold',ha='center',bbox=dict(fc='white',ec='none',pad=1.5),arrowprops=dict(arrowstyle='->',lw=1.25,color=ink))
ax.annotate('Vent',xy=(267.3,0),xytext=(267.,-6.4),fontsize=10,weight='bold',ha='center',bbox=dict(fc='white',ec='none',pad=1.5),arrowprops=dict(arrowstyle='->',lw=1.25,color=ink))
fig.text(.05,.044,'Axial position in mm from the inlet. The upper view and tip detail cut through two of the six tendon paths. Body 3 is shown between paths.',fontsize=10.6,color=gray)
fig.savefig('SpiRob-R3-section.png',dpi=170)
fig.savefig('SpiRob-R3-section.pdf')
fig.savefig('small.png',dpi=87)
