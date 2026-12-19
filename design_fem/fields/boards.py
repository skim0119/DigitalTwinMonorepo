from atlas import *
def overview():
    fig=plt.figure(figsize=(14,8.8))
    fig.text(.047,.933,'SpiRob   /   Where the peak moves as pressure rises',fontsize=22,weight='bold')
    fig.text(.048,.886,'16 cones    ·    One tendon at 0.15 kgf, five at 0.10 kgf each    ·    Deformed meridians at the same scale',color=muted,size=12.5)
    for k,(name,unit,cap) in enumerate([('Principal strain','%',55),('Von Mises stress','MPa',12)]):
        y=.448-.319*k
        fig.text(.047,y+.239,name,weight='bold',size=13)
        fig.text(.047,y+.204,'Maximum stretch − 1' if k==0 else 'Cauchy equivalent',fontsize=10.2,color=muted)
        cb=fig.add_axes([.05,y+.117,.174,.022])
        cb.imshow(np.linspace(0,1,256)[None,:],aspect='auto',extent=(0,1,0,1),cmap=cmap,interpolation='nearest')
        cb.set_yticks([]);cb.set_xticks(np.linspace(0,1,5))
        cb.set_xticklabels([f'{n:.2g}' for n in cap*np.linspace(0,1,5)**2]);cb.tick_params(pad=4,length=2,labelsize=10)
        for sp in cb.spines.values():sp.set_visible(False)
        fig.text(.047,y+.032,'Strain (%)' if k==0 else 'Stress (MPa)',color=muted,size=10.2)
        for j,p in enumerate([0,23.445707,40]):
            a=Map('ax-%g-0.15'%p)
            x0=.255+j*.24
            jpk,v,point=a.pick(k)
            if k==0:
                fig.text(x0+.108,.808,'%g psi'%round(p,2),ha='center',size=16,weight='bold')
                fig.text(x0+.108,.772,'%.0f° total turn'%a.turn,ha='center',size=11,color=muted)
            ax=fig.add_axes([x0,y+.077,.216,.226])
            ax.axis('off');ax.set_aspect('equal')
            # Same axial direction and base height in each view.
            poly=a.Y[:,a.t].reshape(-1,6,2)
            ax.set_xlim(-16,285);ax.set_ylim(-26,166)
            col=PolyCollection(poly,array=a.values[:,k],cmap=cmap,norm=PowerNorm(.5,0,cap,clip=True),edgecolors='face',lw=.23,rasterized=True)
            ax.add_collection(col,autolim=False)
            xx,yy=poly[jpk].mean(0)
            ax.plot(xx,yy,'o',mec='white',ms=10,mew=1.2,mfc='none',path_effects=[pe.Stroke(linewidth=2.8,foreground=ink),pe.Normal()])
            ax.plot([0,0],[-20,20],lw=2,c=ink)
            text=(f'{v:.1f}%' if k==0 else f'{v:.2f} MPa')+'   ·   '+a.location(jpk)
            fig.text(x0+.108,y+.02,text,weight='bold',ha='center',size=11.9)
    for y in [.854,.457,.121]:
        fig.add_artist(Line2D([.046,.954],[y,y],color=line,lw=.95))
    fig.text(.048,.073,'White circles mark peak elements. The joint peak lies on the pulled side. The body 3 peak lies on the opposite side of the fold.',size=11.3)
    fig.text(.048,.035,'Reduced bending on a nonlinear axial solution   /   Square-root scales   /   Isotropic TPU, E = 20 MPa and ν = 0.47   /   No failure limit inferred',color=muted,size=10.2)
    fig.savefig('Comparison.png',dpi=160);fig.savefig('Comparison.pdf',dpi=220);fig.savefig('Compare-sm.png',dpi=86)
    plt.close(fig)
def contacts():
    os.chdir(T);sys.path.insert(0,str(T))
    from contact import Arm
    from matplotlib.patches import Patch
    fig=plt.figure(figsize=(14,9.5))
    fig.text(.055,.937,'SpiRob   /   Contact at 4 kgf on the selected tendon',weight='bold',size=22)
    fig.text(.056,.891,'Five other tendons at 0.10 kgf each    ·    Guide stations and cable paths    ·    Reduced model at the end of the load sweep',size=12,color=muted)
    cols=['#90adbc','#ea832c','#4160a6','#91376d']
    labels=['No active stop','Closed guide span','Contact with a distant rim','Both constraints']
    fig.legend(handles=[Patch(color=c,label=l) for c,l in zip(cols,labels)]+[Line2D([],[],color='#b33121',label='Selected tendon')],loc='upper center',bbox_to_anchor=(.50,.876),ncol=5,frameon=False,fontsize=10.5)
    rows=[]
    for j,p in enumerate([0,10,15,23.445707,30,40]):
        a=Arm(p);d=np.load('run%g-0.1.npz'%p);q=d['q'][-1]
        assert d['data'][-1,1]==4
        x,z,al,tip=a.shape(q);pol=a.pose(q)
        pairs=np.array(np.triu_indices(a.N,2)).T
        close=pairs[a.sat(q,pairs)<.005]
        gap=a.route(q)[2].min(1)
        state=(gap<.001).astype(int)
        state[np.unique(close)]+=2
        assert (gap<.001).sum()==d['data'][-1,12] and len(close)==d['data'][-1,11]
        ax=fig.add_axes([.038+.316*(j%3),.508-.342*(j//3),.287,.242])
        ax.set_aspect('equal');ax.axis('off')
        ax.add_collection(PolyCollection(pol,facecolors=[cols[s] for s in state],edgecolors=ink,linewidths=.5))
        ax.plot(x,z,color=ink,lw=.8,alpha=.7)
        path=a.paths(q)[0]
        ax.plot(*path[:,:2].T,color='#b33121',lw=1.3)
        ax.plot([-21,21],[0,0],lw=2,c=ink)
        ax.scatter(*path[-1,:2],s=14,color='#b33121')
        ax.autoscale_view()
        fx=.181+.316*(j%3)
        fig.text(fx,.775-.342*(j//3),'%g psi'%round(p,2),size=14,weight='bold',ha='center')
        fig.text(fx,.484-.342*(j//3),f'{(gap<.001).sum()} closed spans   ·   {len(close)} rim pairs',ha='center',size=10.4,color=muted)
        for i in range(a.N):
            rows.append([p,i+1,a.link[i]+1,gap[i],labels[state[i]],sum((close==i).ravel())])
    fig.add_artist(Line2D([.055,.945],[.113,.113],color=line))
    fig.text(.056,.071,'These constraints locate possible contact. Quantitative stress at 4 kgf requires a model of tendon bearing, the anchor and deformable self-contact.',fontsize=10.6)
    fig.text(.056,.036,'Each panel fits its own view. Rim rectangles approximate guide stations. The model does not resolve local crushing or damage.',fontsize=10.3,color=muted)
    os.chdir(ROOT)
    with open('contact.csv','w') as f:
        wr=csv.writer(f);wr.writerow(['psi','station','body','min_projected_gap_mm','status','nonadjacent_pairs']);wr.writerows(rows)
    fig.savefig('Contact.pdf');fig.savefig('Contact.png',dpi=86)
    plt.close(fig)
if __name__=='__main__':overview();contacts()
