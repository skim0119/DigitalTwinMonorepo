from viz import *
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Rectangle,Patch
from matplotlib.collections import LineCollection
from matplotlib import ticker
from classify import arm,air as cavity, fold, bodies, get as readcase, locate
import csv
from textwrap import wrap
from pathlib import Path
# 936 x 612 pt landscape sheets.
W=936;H=612
mpl.rcParams.update({'font.size':10.5,'axes.titlesize':12.8,'axes.labelsize':10.4,'xtick.labelsize':9.2,'ytick.labelsize':9.2,'legend.fontsize':9.5,'axes.titlepad':8})
base=Path('out/records')
names=['fine','slow','baseline','lower','holds']
data={n:get(n) for n in names}
d,q=inputs('fine');dh,qh=inputs('holds');slow=data['slow']
pdf=PdfPages('output/pdf/SpiRob-R3-dynamics-and-slicing.pdf',metadata={'Title':'SpiRob R3 | Snap-through, hysteresis and QIDI support study','Author':'SpiRob design study'})
def tx(x,y,txt,size=11,col=ink,b=False,ha='left',va='center',**kw):
 return fig.text(x/W,1-y/H,txt,fontsize=size,ha=ha,va=va,weight='bold' if b else 'normal',color=col,linespacing=1.36,**kw)
def line(x,y,x2,y2,c=light,w=.8):
 fig.add_artist(Line2D([x/W,x2/W],[1-y/H,1-y2/H],color=c,lw=w,transform=fig.transFigure))
def box(x,y,w,h,c=grey):
 fig.add_artist(Rectangle((x/W,1-(y+h)/H),w/W,h/H,fc=c,ec='none',zorder=-4,transform=fig.transFigure))
def axes(x,y,w,h):
 return fig.add_axes([x/W,1-(y+h)/H,w/W,h/H])
def begin(n,section,title,lead):
 global fig,page
 page=n;fig=plt.figure(figsize=(W/72,H/72),dpi=110)
 tx(36,23,'SPIROB     /     R3      •      ENGINEERING STUDY',10,teal,True)
 tx(900,23,section.upper(),9.5,sub,True,'right')
 line(36,37,900,37)
 tx(35,64,title,21,ink,True)
 tx(36,94,lead,11.5,sub,va='top')
 line(36,579,900,579)
 tx(36,596,'12 DEC 2026     /     SIMULATION AND OFFLINE SLICING     /     NO PRINT OR PRESSURE TEST',8.4,sub,True)
 tx(900,596,'%02d    /    08'%n,9,sub,True,'right')
def end():
 fig.canvas.draw();rnd=fig.canvas.get_renderer()
 for t in fig.texts:
    b=t.get_window_extent(rnd)
    if b.x1>fig.bbox.x1-15 or b.x0<18:print('TEXT WIDTH',page,round(b.x1/fig.bbox.x1*W),t.get_text()[:40])
 fig.savefig('qa/sheet%d.png'%page,dpi=87)
 pdf.savefig(fig,dpi=220)
 plt.close(fig)
def cap(x,y,text,size=10.25,col=sub):tx(x,y,text,size,col,va='top')
def infoBox(y,head,s,h=68):
 box(36,y,864,h,'#eaf5f3');box(36,y,3,h,teal)
 tx(50,y+15,head,11,teal,True)
 cap(50,y+27,s,10.7,ink)
def chart(x,y,w,h,xlab,ylab):
 ax=axes(x,y,w,h);ax.grid(axis='y',lw=.8);ax.set(xlabel=xlab,ylabel=ylab);return ax
def table(x,y,w,cols,head,rows,rh=24,hl=[],fs=10.5):
 box(x,y,w,rh,ink)
 for j,row in enumerate([head]+rows):
    if j and (j in hl or j%2==0):box(x,y+rh*j,w,rh,'#e5f4f1' if j in hl else grey)
    for i,cell in enumerate(row):
        tx(x+cols[i],y+rh*(j+.5),str(cell),fs if j else fs-.25,'white' if j==0 else teal if j in hl else ink,j==0 or i==0 or j in hl,'left' if i==0 else 'right')
 line(x,y+rh*(len(rows)+1),x+w,y+rh*(len(rows)+1))
def loopchart(ax,D,colA,colB,**kw):
 i=np.argmax(D[:,4]);j=np.flatnonzero(D[:,4]>39.99999)[-1]
 ax.plot(D[:j+1,4],D[:j+1,5],c=colA,**kw)
 ax.plot(D[j:,4],D[j:,5],c=colB,**kw)
def pair():
 return [Line2D([],[],color=blue,label='Inflation'),Line2D([],[],color=orange,label='Return')]
begin(1,'01   /   The pressure cycle','The R3 model predicts snap-through and hysteresis',
'With slack tendons, the two 8 psi holds differ by 22.60 mm. A separate static check finds a third stable shape.\nDuring a 40 psi/s ramp, the widest separation reaches 30.40 mm as the arm lags behind the changing pressure.')
ax=chart(81,166,350,202,'Gauge pressure (psi)','Tip travel (mm)');ax.set_title('Full cycle at 40 psi/s',loc='left')
g,up,dn=branches(d)
ax.fill_between(g,up[0],dn[0],color='#e6eff6')
loopchart(ax,d,blue,orange,lw=2.2)
ax.set(xlim=(-1,41),ylim=(-10,91),xticks=range(0,41,5),yticks=[0,20,40,60,80])
ax.axhline(L*.25,lw=.9,c=teal,ls='--')
ax.text(1.5,70,'25% of rest length',color=teal,fontsize=9.3)
ax.annotate('',(10.28,44.09),(10.28,13.69),arrowprops=dict(arrowstyle='<->',color=ink,lw=1.3))
white(ax.text(16.7,25.6,'30.40 mm',fontsize=9.5,weight='bold',va='center'))
ax.legend(handles=pair(),loc='lower right',frameon=False)
ax=chart(540,166,349,202,'Time (s)','Whole-arm extension (%)');ax.set_title('Loading, hold, return and recoil',loc='left')
for a1,b1,c in [(0,1,blue),(1,1.16,teal),(1.16,2.16,orange),(2.16,2.48,ink)]:
 mask=(d[:,1]>=a1-1e-8)&(d[:,1]<=b1+1e-8)
 ax.plot(d[mask,1],d[mask,6],lw=2.2,color=c)
ax.set(xlim=(0,2.5),ylim=(-5,35));ax.axvspan(1,1.16,fc='#ddefeb',zorder=-2);ax.axvline(2.16,lw=1,ls=':',c=ink)
ax.text(1.08,32.15,'40 psi',color=teal,weight='bold',ha='center',fontsize=9)
ax.text(2.20,22,'0 psi',fontsize=9.5,weight='bold')
ax.annotate('Recoil',xy=(2.177,-2.85),xytext=(1.3,1.4),fontsize=9.6,arrowprops=dict(arrowstyle='->',lw=.9,color=ink))
table(36,417,864,[10,318,496,655,849],['Pressure rate','Max. separation','Loop area (psi mm)','Normalized area','Net pressure work'],[
 ['40 psi/s','30.40 mm at 10.28 psi','382.50','11.85%','438 mJ'],
 ['4 psi/s','26.27 mm at 10.58 psi','199.50','6.18%','246 mJ']],rh=24,hl=[1])
cap(36,504,'The 268.30 mm arm gains 80.66 mm (30.06%) at the 40 psi hold. It crosses 25% extension at 23.89 psi on the way up\nand 23.04 psi on the way down. When pressure first reaches zero, 7.77 mm of travel remains. The tip swings 7.65 mm\npast its rest position and ends 0.02 mm short after 320 ms. The model has no permanent set mechanism.',11,ink)
end()
begin(2,'02   /   Pressure holds','At least three stable shapes at 8 psi',
'The video shows the first and third states. The middle state comes from decreasing the pressure in small static steps from\nthe 11 psi hold. All three satisfy force balance and have positive tangent stiffness for axisymmetric perturbations.')
def statearm(Y,x,y,lab,colour):
 ax=axes(x,y,274,55);ax.set(xlim=(-1,313),ylim=(-22,22));ax.set_aspect('equal');ax.axis('off')
 for s in [1,-1]:
    v=Y[:,::-1]*[1,s]
    ax.fill(*np.vstack([v[seq],[0,0]]).T,fc=air,ec='none')
    ax.fill(*v[loop].T,fc=slate,ec=ink,lw=.35)
    ax.plot(*v[mem].T,c=orange,lw=1.6)
 ax.axvline(L,ls='--',lw=.85,c=sub);ax.axvline(Y[m.tip,1],lw=1.4,c=colour)
 tx(x,y-6,lab,11.1,colour,True)
for i,(tm,x,lab,subt) in enumerate([('0.65',36,'From rest   /   +9.55 mm','0 hubs past rims   •   24.5 Hz'),('intermediate',330,'From 11 psi   /   +24.32 mm','3 hubs past rims   •   23.8 Hz'),('2.77',624,'From 22 psi   /   +32.15 mm','5 hubs past rims   •   21.0 Hz')]):
 Y=X+np.load('holds/equilibrium-'+tm+'.npy').reshape(-1,2)
 statearm(Y,x,156,lab,[blue,teal,orange][i])
 tx(x,222,subt,10,sub)
tx(36,239,'Dashed line = resting tip. Frequencies refer to the lowest axisymmetric mode. Only body 3 is highlighted.',9.3,sub)
line(36,249,900,249)
es=np.loadtxt('holds/eig.csv',delimiter=',',skiprows=1)
for i,(a1,b1,ttl) in enumerate([(.80,1.02,'Hold at 11 psi   /   opening'),(2.97,3.38,'Hold at 3.6 psi   /   return')]):
 x=80+444*i;ax=chart(x,290,366,89,'','Travel (mm)');ax.set_title(ttl,loc='left',fontsize=12)
 t=(dh[:,1]-a1)*1000;ms=(b1-a1)*1000
 ax.plot(t,dh[:,5],color=colors(i),lw=2.15);ax.set(xlim=(0,ms),ylim=((14,32) if not i else (-2,24)))
 ax.tick_params(labelbottom=False)
 ax2=chart(x,395,366,68,'Time since hold began (ms)','Signed f (Hz)')
 e=es[(es[:,1]>=a1-1e-8)&(es[:,1]<=b1+1e-8)]
 txs=(e[:,1]-a1)*1000;f=e[:,4];ax2.axhline(0,color=sub,lw=.75)
 ax2.plot(txs,f,c=ink,marker='.',markersize=3.5,lw=1.2)
 ax2.fill_between(txs,f,0,where=f<0,fc='#ffd9c4',interpolate=True)
 ax2.set_xlim(0,ms);ax2.set_ylim(f.min()*1.18,45)
 if i==0:
    ax.text(7,29,'+13.22 mm at fixed pressure',size=9.2,weight='bold',color=blue)
 else:ax.text(395,20,'Staged return',size=9.6,weight='bold',ha='right',color=orange)
cap(36,511,'Shaded intervals indicate a negative stiffness direction, using the signed square root of the lowest eigenvalue divided by 2π.\nAt 11 psi the tip accelerates to 204 mm/s and the first three hubs pass their rims. At 3.6 psi, motion reverses in stages.\nThese observations support geometric snap-through. [3] The hold pressures are test inputs, not universal switching thresholds.'.replace('The hold pressures are test inputs, not universal switching thresholds.','Switching pressures depend on the pressure history.'),10.8,ink)
end()
begin(3,'03   /   Rate and damping','The first bodies drive most of the hysteresis',
'The hub in body 3 crosses its rim at 13.65 psi on inflation and 2.35 psi on return in the fast cycle. With a slower ramp, those\ncrossings move to 11.29 and 3.85 psi. A crossing measures geometry. Timing alone cannot establish instability.')
ax=chart(77,169,359,194,'Body number from base','Pressure at hub crossing (psi)');ax.set_title('Separation shrinks toward the tip',loc='left')
for D,off,c,lab in [(d,-.095,teal,'40 psi/s'),(slow,.095,blue,'4 psi/s')]:
 z=np.array([crossings(D,y)[:2,4] for y in D[:,38:51].T]);xx=np.arange(1,14)+off
 ax.vlines(xx,z[:,1],z[:,0],color=c,lw=1.9);ax.scatter(xx,z[:,0],fc=c,ec=c,s=22,label=lab);ax.scatter(xx,z[:,1],fc='white',ec=c,s=22,zorder=3)
ax.set(xlim=(.4,13.6),ylim=(0,38),xticks=[1,3,5,7,9,11,13]);ax.legend(frameon=False,ncol=2,loc='upper left')
ax.text(.9,28.5,'Filled = opening     Open = return',size=8.7,color=sub)
ax=chart(539,169,345,194,'Connected air volume (mL)','Gauge pressure (psi)');ax.set_title('Pressure work follows the volume loop',loc='left')
for D,color,lab in [(d,teal,'40 psi/s'),(slow,blue,'4 psi/s'),(data['lower'],orange,'Lower damping')]:
 ax.plot(D[:,8],D[:,4],lw=1.65,color=color,label=lab)
ax.legend(frameon=False,loc='upper left',fontsize=9);ax.set(xlim=(9.9,23.6),ylim=(-1,42))
table(36,412,864,[10,285,398,517,644,753,850],['Cycle','Δt max (ms)','Steps','Gap (mm)','Area (%)','Work (mJ)','End (mm)'],[
 ['40 psi/s','0.50','5,507','30.40','11.85','438','−0.022'],
 ['40 psi/s, coarser','1.00','2,753','30.40','11.85','438','−0.023'],
 ['40 psi/s, less damping','0.75','4,551','28.01','8.12','315','+0.859'],
 ['4 psi/s','2.00','10,779','26.27','6.18','246','0.000']],20,[1],10.1)
cap(36,524,'The two time resolutions differ by at most 0.10 mm in tip travel. Changing the assumed damping has a larger effect.\nThe normalized area divides the travel loop by 40 psi times peak travel. Only the pressure-volume integral measures work.\nBodies 1 to 5 supply 72% of the primary loop area. In bodies 15, 17 and 19, the hubs never cross their rims.',10.3,ink)
end()
begin(4,'04   /   Local deformation','Peak strain concentrates where the cone joins the rim',
'At the 40 psi hold, one small region of body 3 stretches about 51% while total length increases by 30%. As the arm vents,\nthe peak shifts to body 2. The maps show the deformed material in the upper half of each longitudinal section.')
def fmap(ax,pp,q,ds,i,cmaplo,cap,field,full=False):
 y=(X+q[i])[:,::-1]
 e=fields(q[i],slice(None))[field]
 centroid=X[tri,1].mean(1)
 if full:
    use=np.ones(len(e),bool);z=y
    ax.set_xlim(-1,352);ax.set_ylim(-19,19)
 else:
    left,right=ii[pp-1]
    use=(centroid>=X[left,1]-(1.25 if pp==5 else 0))&(centroid<=X[right,1])
    z=y-[y[left,0],0]
    ax.set_xlim(-1.9,28);ax.set_ylim(-.6,18.1)
 for s in ([1,-1] if full else [1]):
    c=PolyCollection(z[tri[use]]*[1,s],array=e[use],edgecolor='face',lw=.22,cmap=cl,clim=(cmaplo,cap),rasterized=True)
    ax.add_collection(c)
 if not full:
    loc=z[tri[e.argmax()]].mean(0)
    ax.plot(*loc,'o',mfc='none',mec='white',mew=1.3,ms=8)
    ax.plot(*loc,'o',mfc='none',mec=ink,mew=.6,ms=9.5)
 ax.axis('off');ax.set_aspect('equal')
def cb(x,y,w,cap,ticks):
 a=axes(x,y,w,6)
 a.imshow(np.arange(256)[None,:],extent=(0,cap,0,1),aspect='auto',cmap=cl)
 a.set_xticks(ticks);a.set_yticks([]);a.spines[:].set_visible(False);a.tick_params(labelsize=8.5,length=2)
for i,x in enumerate([182,425,668]):
 tm,bidx,head,col=[(1.16,3,'40 psi hold   /   Body 3',teal),(2.16,2,'First zero   /   Body 2',orange),(2.48,5,'320 ms   /   Neck 4 to 5',ink)][i]
 z=abs(d[:,1]-tm).argmin()
 tx(x+102,149,head,11.7,col,True,'center')
 for kf,y in enumerate([175,342]):
    val=d[z,12+kf];top=[[55,20,.012],[11,5,.003]][kf][i]
    ticks=[0,top/2,top]
    label=(f'{val:.2f}%' if kf==0 else f'{val:.2f} MPa') if i<2 else (f'{val:.3f}%' if kf==0 else f'{val:.4f} MPa')
    fmap(axes(x,y,205,119),bidx,q,d,z,0,top,kf)
    tx(x+102,y-8,label,10.6,ink,True,'center')
    cb(x+17,y+120,171,top,ticks)
tx(36,208,'Maximum\nprincipal strain',12,ink,True)
cap(36,236,'Local stretch\nminus one (%)',10)
tx(36,380,'Von Mises\nstress',12,ink,True)
cap(36,405,'Cauchy stress\n(MPa)',10)
infoBox(502,'Read each scale separately. Circles mark the largest value in the whole mesh.',
'The cycle peaks at 50.81% and 10.61 MPa near 1.013 s. Final values at 2.48 s are 0.011% and 0.0027 MPa.\nThe model omits layer separation, permanent set and fatigue. These peaks cannot establish an allowable pressure.',65)
end()
def zone(paths,case,x,y,w,h):
 ax=axes(x,y,w,h)
 aa=arm;vv=cavity
 for s in [1,-1]:
    P=np.array(aa.exterior.coords);ax.fill(P[:,0],P[:,1]*s,fc='#bfd0df',ec=ink,lw=.45)
    P=np.array(vv.exterior.coords);ax.fill(P[:,0],P[:,1]*s,fc='#d7f4ed',ec='none',zorder=.5)
 ax.set(xlim=(40.9,61.15),ylim=(-17.6,17.6));ax.axis('off');ax.set_aspect('equal')
 a=paths
 # Project all azimuths by the sign of the bed-normal component. No toolpath positions are inferred from contours.
 for mask,c in [(np.isin(a[:,6],[0,7]),'#6d899d'),(np.isin(a[:,6],[1,2]),red),(np.isin(a[:,6],[3,4]),orange)]:
    b=a[mask];ax.scatter(b[:,3],np.sign(b[:,2])*b[:,4],s=1.1,c=c,lw=0,rasterized=True,alpha=.78,zorder=4)
 ax.plot([40.9,61.15],[0,0],lw=.65,color=teal,ls='--')
def support(n,bidx=3):
 q=np.memmap('slices/'+n+'/samples.bin','f',mode='r').reshape(-1,14)
 return q[(q[:,7]<=3)&(q[:,5]==bidx)]
begin(5,'05   /   QIDI Studio','Automatic supports can lock the diaphragms',
'QIDI Studio put support in all 16 chambers with unrestricted normal support in every tested orientation. The side build with a\ncustom blocker kept the pneumatic circuit clear. Small amounts of support still reach the outer lips and the gaps between bodies.')
colors1=[(red,'Air circuit'),(orange,'Fold pocket'),('#6d899d','Other support'),('#bed0df','TPU wall')]
for pos,(col,ss) in enumerate(colors1):
 x=36+pos*155;box(x,132,12,9,col);tx(x+18,137,ss,10.1,sub,True)
tx(900,137,'BODY 3    /    SIDE BUILD',9.2,teal,True,'right')
for i,(n,lab,count,depth) in enumerate([('side-all','Normal, unrestricted','16 chambers','13.40 mm'),('side-bed','Normal, bed only','0 chambers','13.32 mm'),('side-tree','Tree, bed only','0 chambers','13.38 mm'),('side-b94','Tree + 94% blocker','0 chambers','0.74 mm')]):
 x=36+220*i
 pp=support(n)
 if i:line(x-8,158,x-8,441)
 tx(x+100,167,lab,11.2,teal if i==3 else ink,True,'center')
 zone(pp,n,x,184,202,201)
 tx(x+100,401,count,10.5,red if not i else teal,True,'center')
 tx(x+100,421,depth+' max. depth',10.3,ink,True,'center')
cap(36,447,'Dots are sampled QIDI extrusion centerlines projected into an axial section from all angles. The bed is below. Counts and\nmaximum radial penetration refer to the whole arm. The displayed walls omit off-axis tendon bores for clarity.',10.6)
infoBox(497,'Use the 94% blocker as the review candidate.',
'This nonprinting modifier follows the taper at 94% of each body radius. It keeps the inner fold free in this slice.\nThe remaining support reaches 0.74 mm inward at most, compared with 13.38 mm for the unmodified trees.',69)
end()
cases=list(csv.DictReader(open(base/'slice-audit.csv')))
begin(6,'06   /   Orientation and support','Fourteen QIDI slices favor a low diagonal build',
'The arm measures 268.30 mm. The Q1 Pro preset allows 240 mm in Z, so it cannot stand upright in one piece. The side build\nuses the bed diagonal and follows the taper with the tip 2.52° lower. It occupies about 201 × 201 × 37 mm before support.')
rows=[]
for c in cases:
 a1,a2=c['case'].split('-')
 t=float(c['h']);h=int(t);mn=round((t-h)*60)
 rows.append([{'side':'Side','tilt':'Base down 35°','tip':'Tip down 35°'}[a1],{'none':'Off','all':'Normal, all','bed':'Normal, bed','tree':'Tree, bed','b85':'Tree + 85%','b94':'Tree + 94%'}[a2],c['pneumatic_chambers_hit'],c['deep_folds_hit'],f"{float(c['fold_max_insertion_mm']):.2f}",f"{float(c['mass_g']):.1f}",f'{h}h {mn:02d}m'])
table(36,139,864,[10,270,386,492,644,747,850],['Orientation','Support','Air hits','Deep folds','Max. depth (mm)','TPU (g)','Estimate'],rows,20.6,[6],10)
cap(36,462,'Air hits count active chambers containing support centerlines. Deep folds count exterior recesses reached inside 72% of the\nlocal rim radius. Depth is measured from that radius toward the axis. Tilt angles are measured from the vertical. Times and\nmasses are slicer estimates. All three unsupported cases triggered floating-region warnings.',10.4)
cap(36,519,'The base-down tree case put support in 15 chambers despite the bed-only setting. The 85% blocker used less material,\nbut reached 1.74 mm into the folds. I chose 94% for the shallower reach. None of the slices demonstrates airtightness.',10.6,ink)
end()
begin(7,'07   /   QIDI layer inspection','Keep supports outside the pressure boundary',
'The 94% blocker cleared the air path in the toolpath audit. The remaining concerns are the first few rim layers, sag over the\ncentral bore and the tops of the chambers. The three views below use actual XY paths in the selected QIDI slice.')
path,dat,Rq=readcase('side-b94');a=np.load(path/'unbacked.npz');pp=a['p'];xy=a['xy'];wet=a['dist']
for i,(li,n,lab,rad) in enumerate([(2,3,'First rim on body 3',3.6),(130,1,'Air inlet roof',3.4),(137,7,'Body 7 chamber roof',3.4)]):
 v=(xy[:,2]==n)&(pp[:,7]==li)
 if li>3:v&=wet<.50
 mid=pp[v,:2].mean(0)
 x=36+295*i
 ax=axes(x+12,172,245,170)
 ax.set_aspect('equal');ax.set_xlim(mid[0]-rad*1.4,mid[0]+rad*1.4);ax.set_ylim(mid[1]-rad,mid[1]+rad)
 ax.set_facecolor('#f8fafc');ax.tick_params(labelsize=8);ax.spines[:].set_visible(False)
 ax.xaxis.set_major_locator(ticker.MultipleLocator(2));ax.yaxis.set_major_locator(ticker.MultipleLocator(2))
 for layer,col,typ in [(li-1,'#ccd7e2',True),(li-1,'#5eb89e',False),(li,ink,True)]:
    sel=dat[(dat[:,9]==layer)&((dat[:,7]>3)==typ)]
    ls=sel[:,:4].reshape(-1,2,2)
    ax.add_collection(LineCollection(ls,colors=col,linewidths=(sel[:,6]*170/(rad*2) if layer<li else 1.1),capstyle='round'))
 ax.scatter(*pp[v,:2].T,c=red,s=10,lw=0,zorder=10)
 tx(x+134,143,lab,11.6,ink,True,'center')
 tx(x+134,159,f'Layer {li}   /   Z {pp[v,2][0]+.08:.2f} mm',10,sub,False,'center')
for x,c,txt in [(36,'#ccd7e2','Prior model layer'),(242,'#5eb89e','Prior support layer'),(447,ink,'Current model path'),(669,red,'No prior model overlap')]:
 box(x,372,12,8,c);tx(x+17,376,txt,9.7,sub,True)
cap(36,394,'Red samples lack overlap with the previous model layer using the nominal bead widths. The longest highlighted runs at the\ninlet and chamber are 3.28 mm and 2.93 mm along the toolpath. They are curved paths, so these are not free-span widths.\nCheck layers 5 to 68 for support at the fold mouths and 4 to 113 for supports in the gaps between bodies.'.replace('They are curved paths, so these are not free-span widths.','Their straight-line spans can be shorter.'),10.5)
infoBox(451,'First prototype recommendation: a short witness section'.replace('First prototype recommendation: a short witness section','First prototype recommendation   /   Short witness section'),
'Replicate the inlet, a rim, and an active fold at the same tilt. Inspect sag, bore clearance and layer bonding.\nIf a rim needs help, add an external peel rail with accessible tabs on the rigid lip. Remove it before pressure testing.',62)
cap(36,524,'I would avoid pressure-broken webs. A web can stiffen a hinge, leave a loose fragment in a passage or tear a thin wall.\nThe blocker is a slicer modifier. It adds no printed material to the robot. TPU support removal and bridging merit a coupon test. [1, 2]',10.35,ink)
end()
begin(8,'08   /   Methods and limits','What these results can establish',
'The pressure cycle tests a geometric mechanism. The slicer study tests support placement. The printed material, air delivery\nsystem and available removal access still determine how a physical arm behaves.')
line(463,144,463,474)
def para(x,y,header,s):
 tx(x,y,header,12,ink,True)
 cap(x,y+15,s,10.4)
para(36,154,'Structural dynamics',
'The full-length, fixed-base model has 12,420 quadratic\ntriangles and 54,414 displacement degrees of freedom before\nconstraints. It uses the between-hole meridian, consistent mass\nand current-normal pressure. Tendons are slack. The meridian\nomits the six guide holes, lateral buckling and frictional contact.')
para(36,265,'Material and time stepping',
'Isotropic compressible neo-Hookean TPU with assumed E = 20 MPa,\nν = 0.47 and density 1,200 kg/m³. Rayleigh damping uses\nC = 35 M + 0.000060 K₀ in seconds. The lower-damping case uses\n12 and 0.000020. HHT-α integration uses α = −0.10 and Newton\niterations with smaller steps through rapid transitions.')
para(36,375,'Numerical checks',
'Primary time steps span 0.0625 to 0.50 ms, at most 0.020 psi\nper step. The slower cycle uses at most 0.008 psi. The primary\nenergy mismatch is 0.025% of net input work. The sampled\nsection stays free of crossings. Mesh convergence of the local\npeaks and non-axisymmetric stability remain open.')
para(484,154,'Pressure and hysteresis',
'Pressure is spatially uniform and prescribed. Gas dynamics,\nleakage, gravity, creep and damage are excluded. The shaded\nstability diagnostic uses Kₜ φ = λ M φ at sampled states.\nAll 8 psi equilibria have residuals below 4 × 10⁻⁹ N.\nNo tested TPU curve or measured damping was available.')
para(484,265,'Slicing and support classification',
'QIDI Studio 02.07.02.73, Q1 Pro, 0.4 mm nozzle and Generic\nTPU 95A. The 0.16 mm profile uses three walls, Arachne, 100%\ninfill, 25° support threshold and a 0.16 mm nominal top gap.\nThe Fusion STEP yielded one closed solid. I projected sampled\nextrusions back to CAD coordinates at intervals up to 0.18 mm.')
para(484,375,'Project handoff',
'Open the review 3MF in QIDI Studio as a project. Verify the\n94% part remains a support blocker. Other importers may treat\nit as solid. The CLI completed the slices and flagged the\nTIMELAPSE_TAKE_FRAME macro. The project carries no sliced\nG-code. Recheck preview settings before any future build.')
line(36,481,900,481)
tx(36,500,'Background reading',11,ink,True)
refs=[('[1] Prusa Research   /   Flexible materials, bridging and support removal','https://help.prusa3d.com/article/flexible-materials_2057'),('[2] UK Health and Safety Executive   /   Safety requirements for pressure testing, GS4','https://www.hse.gov.uk/pubns/gs4.pdf'),('[3] Electropneumatic Oscillators Using Nonlinear Inflatables   /   Pressure-driven switching','https://doi.org/10.1002/aisy.202400695')]
for i,(label,url) in enumerate(refs):tx(36,519+17*i,label,9.9,teal,url=url)
tx(898,534,'No validated pressure rating.\nNo printer commands sent.',10.2,red,True,'right')
end()
pdf.close()
