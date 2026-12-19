from fields import *
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib import patheffects as pe
from matplotlib.colors import PowerNorm,LinearSegmentedColormap
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.ticker import MaxNLocator
from functools import lru_cache
import json,os
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from PIL import Image
ink='#142D44';muted='#49657A';line='#cbd8df';teal='#007870';orange='#b54d1d'
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'text.color':ink,'axes.labelcolor':ink,'xtick.color':muted,'ytick.color':muted,'axes.titleweight':'bold','axes.titlepad':10,'axes.titlesize':13,'axes.edgecolor':line,'axes.spines.top':False,'axes.spines.right':False,'xtick.labelsize':9,'ytick.labelsize':9,'axes.axisbelow':True,'grid.color':'#e5eaf1','pdf.fonttype':42,'lines.linewidth':1.6})
cmap=LinearSegmentedColormap.from_list('thermal',['#18213d','#243f7e','#226c9d','#14999c','#68bf91','#d2dd72','#ffbf54','#f57334','#b51e36'],512)
def fmt(v):
    return f'{v:.{2 if v>=1 else 3 if v>=.1 else 4 if v>=.01 else 5}f}'
class Map:
    def __init__(self,key):
        a=np.load(O/(key+'.npz'));self.key=key
        self.__dict__.update({k:a[k].item() if a[k].ndim==0 else a[k] for k in a.files})
        self.z=self.X[self.t,1].mean(1);self.r=self.X[self.t,0].mean(1)
        self.AX=self.Y.copy()
        # Rotate the whole cut rigidly for better use of the page, preserving lengths and angles.
        if self.turn>8:
            v=self.tip
            theta=np.arctan2(v[1],v[0])
            if self.turn>180:theta=self.turn*np.pi/360
            self.AX=self.Y@np.array([[np.cos(theta),-np.sin(theta)],[np.sin(theta),np.cos(theta)]])
        self.poly=self.AX[:,self.t].reshape(-1,6,2)
        self.centers=self.poly.mean(1)
        self.values=self.V.reshape(-1,4)
        self.hi=self.poly.max((0,1));self.lo=self.poly.min((0,1))
    def location(self,j):
        i=j%len(self.t);z=self.z[i];l=self.body[i]
        if not l:return 'Test section'
        if l>1 and z<links[l-1,0,0]:return f'Joint {l-1}–{l}'
        return f'Body {l}'
    def pick(self,k):
        j=self.values[:,k].argmax()
        return j,self.values[j,k],self.centers[j]
    def caps(self):
        a,b=self.values[:,:2].max(0)
        for x,y in [(.005,.0012),(.05,.012),(.2,.05),(.5,.12),(1.25,.30),(2.5,.6),(5,1.2),(12,3),(55,12),(65,15)]:
            if a<=x and b<=y:return x,y
        return a,b
    def mesh(self,ax,k,norm,zoom=False,edge=True,marker=True,bar=True):
        j,val,pt=self.pick(k)
        if zoom:
            i=j%len(self.t)
            length=np.clip(self.r[i]*1.1,3.5,15)
            center=pt
            ext=np.array([length/2,length/2])
            take=(np.abs(self.centers-center)<ext+2).all(1)
        else:
            center=(self.hi+self.lo)/2
            ext=(self.hi-self.lo)*.53
            take=slice(None)
        poly=self.poly[take]
        col=PolyCollection(poly,array=self.values[take,k],cmap=cmap,norm=norm,edgecolors='face',linewidths=.28,rasterized=True)
        ax.add_collection(col,autolim=False)
        ax.set_aspect('equal');ax.set_xlim(center[0]-ext[0],center[0]+ext[0]);ax.set_ylim(center[1]-ext[1],center[1]+ext[1])
        ax.axis('off')
        if marker:
            ax.plot(*pt,'o',mfc='none',mec='white',ms=11 if zoom else 9,mew=1.35,zorder=7,
                    path_effects=[pe.Stroke(linewidth=2.8,foreground=ink),pe.Normal()])
        if bar and zoom:
            length=1 if ext[0]<4 else 2
            x=center[0]-.85*ext[0];y=center[1]-.82*ext[1]
            halo=[pe.withStroke(linewidth=2.8,foreground='white')]
            ax.plot([x,x+length],[y,y],color=ink,lw=2,path_effects=[pe.withStroke(linewidth=4.3,foreground='white')])
            ax.text(x,y+ext[1]*.08,f'{length} mm',fontsize=8.8,color=ink,path_effects=halo)
        if zoom:
            ax.add_patch(Rectangle(center-ext,*(2*ext),fill=False,color=line,lw=1.1))
    def profile(self,ax,k,norm):
        if self.body.max()>0 and np.ptp(self.z)>90:
            bins=self.body-1
            h=np.zeros(20)
            np.maximum.at(h,bins,self.V[:,:,k].max(0))
            ax.bar(np.arange(1,21),h,color=cmap(norm(h)),width=.76)
            ax.set(xlim=(0,21),xticks=[1,5,10,15,20])
            title='Peak by body from base'
        else:
            b=np.linspace(self.z.min(),self.z.max(),37)
            h=np.zeros(36);np.maximum.at(h,np.clip(np.searchsorted(b,self.z)-1,0,35),self.V[:,:,k].max(0))
            ax.bar((b[1:]+b[:-1])*.5,h,color=cmap(norm(h)),width=.85*np.diff(b))
            ax.xaxis.set_major_locator(MaxNLocator(4));title='Peak by axial position (mm)'
        ax.set_ylim(0,norm.vmax*1.04);ax.set_yticks([0,norm.vmax])
        ax.set_yticklabels(['0',f'{norm.vmax:g}']);ax.tick_params(length=2,pad=3,labelsize=8.5)
        ax.set_title(title,size=10,weight='normal',loc='left',color=muted,pad=5)
        ax.axhline(norm.vmax,color=line,lw=.7,ls='--')
    def page(self,number=1):
        f=plt.figure(figsize=(14,8.5),facecolor='white')
        f.text(.046,.944,self.label,weight='bold',size=21)
        f.text(.953,.947,self.method,ha='right',fontsize=12,weight='bold',color=teal)
        f.text(.047,.901,self.load+(f'   /   {self.turn:.0f}° total turn' if self.turn>1 else ''),fontsize=12.1,color=muted)
        f.text(.953,.903,'SpiRob     /     '+str(number).zfill(3),ha='right',weight='bold',color=muted)
        for y in [.872,.485,.098]:
            f.add_artist(Line2D([.046,.954],[y,y],color=line,lw=.95))
        for k,(title,unit,cap) in enumerate(zip(['Maximum principal strain','Von Mises stress'],['%',' MPa'],self.caps())):
            norm=PowerNorm(.5,vmin=0,vmax=cap,clip=True)
            y=.485-.387*k
            f.text(.047,y+.338,title,fontsize=14.3,weight='bold')
            f.text(.560,y+.338,'Peak detail',fontsize=12.4,weight='bold')
            j,peak,pt=self.pick(k);i=j%len(self.t)
            f.text(.766,y+.335,fmt(peak)+unit,size=17,weight='bold',color=ink)
            f.text(.766,y+.288,self.location(j),weight='bold',size=12,color=orange)
            f.text(.766,y+.251,'z₀ = %.2f mm   ·   r₀ = %.2f mm'%(self.z[i],self.r[i]),color=muted,fontsize=9.5)
            self.mesh(f.add_axes([.042,y+.099,.485,.217]),k,norm)
            self.mesh(f.add_axes([.548,y+.034,.192,.281]),k,norm,zoom=True)
            # Draw square-root-spaced ticks with the actual values at each tick.
            cb=f.add_axes([.061,y+.059,.445,.018])
            cb.imshow(np.linspace(0,1,256)[None,:],aspect='auto',extent=(0,1,0,1),cmap=cmap,interpolation='nearest')
            cb.set_yticks([]);cb.set_xticks(np.linspace(0,1,6))
            cb.set_xticklabels([f'{n:.3g}' for n in cap*np.linspace(0,1,6)**2]);cb.tick_params(pad=3,length=2)
            for sp in cb.spines.values():sp.set_visible(False)
            self.profile(f.add_axes([.774,y+.055,.177,.126]),k,norm)
        f.text(.047,.059,self.comment or 'Linear elastic reference calculation. The loaded shape is drawn without displacement magnification.',fontsize=10.6,color=muted)
        f.text(.047,.023,'Element peaks   /   Square-root color scale   /   Reference coordinates at element centers   /   Assumed TPU properties, E = 20 MPa and ν = 0.47',fontsize=9.6,color=muted)
        return f
if __name__=='__main__':
    for n in sys.argv[1:]:
        a=Map(n)
        f=a.page()
        f.savefig(n+'.png',dpi=109)
        plt.close(f)
