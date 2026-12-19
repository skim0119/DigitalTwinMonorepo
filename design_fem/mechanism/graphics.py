from geometry import *
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.lines import Line2D
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.ticker import PercentFormatter, MultipleLocator
from matplotlib import patheffects as pe
from pathlib import Path
import json,csv,os
work=Path('tmp/pdfs')
ink='#132f47';secondary='#405e74';light='#d5e1e7';teal='#00796e';blue='#285d9b';orange='#c24616';air='#9de3de';wall='#91afc7';ed='#294f72'
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'text.color':ink,'axes.labelcolor':ink,'xtick.color':secondary,'ytick.color':secondary,'axes.titleweight':'bold','axes.titlepad':9,'axes.titlesize':11,'axes.edgecolor':'#b8c9d4','axes.spines.top':False,'axes.spines.right':False,'xtick.labelsize':8.5,'ytick.labelsize':8.5,'axes.axisbelow':True,'grid.color':'#e1eaf0','pdf.fonttype':42,'lines.linewidth':1.7,'xtick.major.size':2,'ytick.major.size':2})
def fig(w,h):
 return plt.figure(figsize=(w/72,h/72))
def save(f,key):
 f.savefig(work/(key+'.pdf'),dpi=320)
 f.savefig(work/(key+'.png'),dpi=150)
 plt.close(f)
def transform_body(i):
    j,k=ii[i];out=np.array(loop)[::-1]
    out=out[np.where(out==j)[0][0]:np.where(out==k)[0][0]+1]
    q=[np.argmin(np.linalg.norm(X[seq]-[1.875-p*np.tan(np.deg2rad(.2)),p],axis=1)) for p in X[[j,k],1]]
    ins=seq[q[0]:q[1]+1]
    assert ins.size>10
    return out,ins
out,ins=transform_body(2)
R,H=points(2)
mem=ins[list(ins).index(R):list(ins).index(H)+1]
def body(s):
 u=s[ii[2,0],1];Y=(X+s)-[0,u+X[ii[2,0],1]]
 return Y[:,::-1]
def label(ax,x,y,tx,ty,t,co,align='center'):
 ax.annotate(t,(x,y),xytext=(tx,ty),va='center',ha=align,weight='bold',fontsize=8.6,color=co,arrowprops=dict(arrowstyle='-',lw=1.1,color=co,shrinkA=2,shrinkB=3),bbox=dict(fc='white',ec='none',pad=.65),zorder=9)
def drawone(ax,s,initial=False,annotate=True):
 Y=body(s)
 length=Y[ii[2,1],0]
 r=Y[R];h=Y[H]
 inn=Y[ins].copy()
 inn[0,0]=0;inn[-1,0]=length
 n=Y[out]
 p=np.vstack([inn,n[::-1]])
 for sign in [1,-1]:
    airq=np.vstack([inn,[length,0],[0,0]])
    ax.fill(airq[:,0],sign*airq[:,1],color=air,edgecolor='none',linewidth=0)
    ax.fill(p[:,0],sign*p[:,1],fc=wall,ec=ed,lw=.75)
    ax.plot(Y[mem,0],Y[mem,1]*sign,lw=2.5,color=orange,solid_capstyle='round')
 ax.plot([-1,length+1],[0,0],ls=(0,(3,3)),lw=.55,color=teal)
 ax.plot(*r,'o',ms=5.6,mec='white',mew=.8,mfc=ink,zorder=6)
 ax.plot(*h,'o',ms=5.6,mec='white',mew=.8,mfc=orange,zorder=6)
 if annotate:
    label(ax,*r,17.5 if initial else 19.1,12.2,'Rim',ink)
    label(ax,*h,19.6 if initial else 19.7,6.55,'Hub',orange)
    label(ax,3.5,0.65,-1.4,-7.45,'Air',teal)
    if not initial:
        ax.plot([17.19581,17.19581],[-3.7,-18.1],color=secondary,lw=.75,ls=(0,(3,2)))
        ax.annotate('',(length,-13.5),(17.19581,-13.5),arrowprops=dict(arrowstyle='<->',lw=1.2,color=orange,shrinkA=0,shrinkB=0))
        ax.text((17.19581+length)*.5,-11.5,'+6.86 mm',ha='center',color=orange,fontsize=8.4,weight='bold',bbox=dict(fc='white',ec='none',pad=1.0))
    for x in (0,length):ax.plot([x,x],[-3.55,-19.6],lw=.6,color=secondary)
    ax.annotate('',(0,-18.7),(length,-18.7),arrowprops=dict(arrowstyle='<->',lw=.82,color=secondary,shrinkA=0,shrinkB=0))
    ax.text(length/2,-18.7,f'{length:.2f} mm',color=ink,ha='center',va='center',size=9,weight='bold',bbox=dict(fc='white',ec='none',pad=1.3))
 ax.set_xlim(-5.5,29.5);ax.set_ylim(-20.65,17.1);ax.set_aspect('equal');ax.axis('off')
def diagram():
 f=fig(528,301)
 for k,(s,title) in enumerate([(X*0,'At rest   /   0 psi'),(a['U'][0],'Extended   /   23.45 psi')]):
    ax=f.add_axes([.005+k*.51,.018,.48,.892])
    drawone(ax,s,not k)
    f.text(.242+k*.51,.954,title,va='center',ha='center',size=10.4,weight='bold')
 f.add_artist(Line2D([.5,.5],[.03,.965],color=light,lw=.7))
 save(f,'body3')
def module():
 f=fig(528,205)
 paths=getpaths()
 ax=f.add_axes([.085,.197,.54,.75])
 ax.grid(axis='y')
 for k,co in [(11,blue),(2,teal)]:
    p,u,j,tip=paths[k];x=u[:,tip,1]
    ax.plot(x,p,'o-',ms=2.8,color=co,lw=1.6)
    if k==2:
        sl=slice(6,16)
        ax.plot(x[sl],p[sl],'o-',ms=3,lw=1.9,color=orange)
        for i,pos,t in [(6,(2.65,14.1),'10.6 psi'),(15,(3.56,1.35),'4.2 psi')]:
            ax.plot(x[i],p[i],'o',mfc='white',mec=orange,mew=1.35,ms=5,zorder=6)
            ax.annotate(t,(x[i],p[i]),xytext=pos,fontsize=8.5,ha='center',weight='bold',color=orange,arrowprops=dict(arrowstyle='-',color=orange,lw=.8))
 ax.set(xlim=(-.04,7.56),ylim=(0,30.2),yticks=range(0,31,5),xticks=range(8),xlabel='Imposed extension of one module (mm)',ylabel='Gauge pressure (psi)')
 ax.text(.15,26,'Body 12',fontsize=9,color=blue,weight='bold');ax.text(4.84,25,'Body 3',fontsize=9,color=teal,weight='bold')
 f.text(.677,.847,'Body 3',color=teal,size=11,weight='bold')
 f.text(.677,.761,'The required pressure falls\nas the module lengthens\nthrough the orange segment.',size=9.3,color=ink,va='top',linespacing=1.45)
 f.text(.677,.437,'Body 12',color=blue,size=11,weight='bold')
 f.text(.677,.357,'The smaller chamber extends\nmore gradually. No pressure\nreversal appears in its trace.',size=9.3,color=ink,va='top',linespacing=1.45)
 save(f,'branch')
def whole():
 f=fig(528,162)
 for y,u,txt in [(113,X*0,'At rest  /  268.30 mm'),(35,a['U'][0],'At 23.45 psi  /  335.37 mm')]:
    ax=f.add_axes([0,0,1,1],frame_on=False)
    ax.set(xlim=(0,528),ylim=(0,162));ax.axis('off')
    Y=(X+u)*1.5
    for s in (1,-1):
        ax.fill(Y[seq,1]+4,y+Y[seq,0]*s,fc=air,ec='none')
        ax.fill(Y[loop,1]+4,y+Y[loop,0]*s,fc=wall,ec=ed,lw=.335)
    ax.text(4,y+36,txt,fontsize=9.6,weight='bold')
    if not u.any():
        for i in [7,12,14,16,18]:
            ax.text(4+np.mean(links[i,[1,2],0])*1.5, y+np.max(links[i,:,1])*1.5+4,str(i+1),ha='center',size=7.6,color=secondary)
        ax.plot(4+np.full(2,L*1.5),[49,126],color=secondary,lw=.7,ls='--')
        ax.plot(4+np.full(2,L*1.875),[49,126],color=secondary,lw=.7,ls='--')
        ax.annotate('',(4+L*1.5,123),(4+L*1.875,123),arrowprops=dict(arrowstyle='<->',color=orange,shrinkA=0,shrinkB=0,lw=1))
        ax.text(4+L*1.6875,130,'+67.07 mm',fontsize=9.6,ha='center',weight='bold',color=orange)
 save(f,'arm')
def responsefig():
 f=fig(528,201)
 ax=f.add_axes([.080,.2,.389,.713]);bx=f.add_axes([.583,.20,.404,.713])
 x=np.r_[0,b['P']];y=np.r_[0,b['U'][:,ii[-1,1],1]/L*100]
 ax.grid(axis='y');ax.axvspan(10,15,fc='#fcebdd',ec='none')
 for sl in (slice(0,3),slice(3,None)):ax.plot(x[sl],y[sl],'o-',color=teal,ms=4)
 ax.plot(a['P'][0],25,'o',mec=orange,mfc='white',mew=1.7,ms=6,zorder=5)
 ax.annotate('25% at 23.45 psi',(23.445707,25),xytext=(20.7,15),ha='left',fontsize=8.2,color=orange,weight='bold',arrowprops=dict(arrowstyle='-',color=orange,lw=.9))
 ax.set(xticks=np.arange(0,41,10),xlim=(-.9,41),ylim=(-.5,32),yticks=np.arange(0,31,5),xlabel='Gauge pressure (psi)',ylabel='Whole-arm extension (%)')
 ax.set_title('Pressure response',loc='left',fontsize=10.6,pad=6)
 ext=strokes(a['U'][0])[0]
 bx.bar(np.arange(1,21),ext,color=[teal if i<8 else (blue if active[i] else '#b7c8d3') for i in range(20)],width=.78)
 bx.set(xticks=[1,4,8,12,16,20],ylim=(0,8.6),xlim=(.1,20.9),yticks=[0,2,4,6,8],xlabel='Body number from base',ylabel='Body extension (mm)')
 bx.grid(axis='y');bx.set_title('Stroke at 23.45 psi',loc='left',fontsize=10.6,pad=6)
 bx.text(10.2,7.43,'First eight bodies',color=teal,fontsize=8.5,weight='bold')
 bx.text(10.2,6.58,'49.11 mm combined',color=teal,fontsize=8.3)
 save(f,'stroke')
def fields():
 f=fig(528,190)
 cm=LinearSegmentedColormap.from_list('heat',['#172b4e','#26699d','#19a39b','#c5df75','#ffd65b','#f17b38','#bd2530'],512)
 data=np.load('../fields/states/comp-5.88399.npz')
 z0=data['Y'][0,ii[2,0],0]; t=data['t'];Y=data['Y'][0]-[z0,0]
 vals=data['V'][0]
 for j,(cap,title,unit) in enumerate([(50,'Maximum principal strain','%'),(10,'Von Mises stress',' MPa')]):
    k=vals[:,j].argmax()
    ax=f.add_axes([.005+j*.51,.238,.475,.61])
    ax.set_aspect('equal');ax.axis('off')
    window=(np.abs(Y[t,0].mean(1)-12)<10)&(np.abs(Y[t,1].mean(1)-8)<6.5)
    ax.add_collection(PolyCollection(Y[t[window]],array=vals[window,j],edgecolors='face',linewidths=.26,norm=Normalize(0,cap),cmap=cm,rasterized=True))
    ax.set(xlim=(3,22),ylim=(3.8,13.8))
    p=Y[t[k]].mean(0)
    ax.plot(*p,'o',ms=8,mec='white',mew=1.2,mfc='none',path_effects=[pe.Stroke(linewidth=2.4,foreground=ink),pe.Normal()])
    val=(f'{vals[k,j]:.1f}' if j==0 else f'{vals[k,j]:.2f}')+unit
    ax.annotate(val,p,xytext=(8.5,7.0),ha='center',weight='bold',color=ink,fontsize=10.8,bbox=dict(fc='white',ec='none',pad=1.6),arrowprops=dict(arrowstyle='-',shrinkB=5,color=ink,lw=1.1))
    cb=f.add_axes([.042+j*.51,.126,.402,.044])
    cb.imshow(np.arange(256)[None,:],extent=(0,cap,0,1),aspect='auto',cmap=cm)
    cb.set_xticks(np.linspace(0,cap,6));cb.set_yticks([])
    for sp in cb.spines.values():sp.set_visible(False)
    f.text(.245+.51*j,.919,title+(' (%)' if j==0 else ' (MPa)'),size=10.4,ha='center',weight='bold')
 save(f,'local')
if __name__=='__main__':
 diagram();module();whole();responsefig();fields()
