from viz import *
fps=24
def movie(part,sample):
 name='stressrun';d=get(name);uu=np.memmap(name+'/u.f32',dtype='f',mode='r').reshape(-1,len(X),2)
 # Time anchors set playback speed. Shapes come only from computed frames.
 if not part:
    # 31 seconds
    keys=[(0,0),(1.,0),(4,.25),(9.5,.465),(13,1),(14.5,1.16),(19,1.88),(23,2.08),(25.5,2.154),(28,2.197),(30,2.48),(32,2.48)]
    notes=[(0,'The colors show peak stress within each element. The dashed line marks the resting tip.'),(4,'The first three hubs pass their rims together near 13.65 psi.'),(9.5,'The wider bodies supply most of the stroke. Smaller chambers open later.'),(13,'Holding 40 psi brings the tip to about 80.66 mm of travel.'),(14.5,'The arm stays longer as pressure falls. The two paths separate.'),(19,'Near 10.28 psi the branch separation reaches 30.40 mm.'),(23,'Body 3 crosses back near 2.35 psi. The tip keeps moving after venting.'),(25.5,'Elastic recoil carries the tip beyond its resting position.'),(28,'The oscillation decays. The remaining displacement at 2.48 s is −0.02 mm.')]
    title='von Mises stress   /   R3 pressure cycle';subhead='40 psi/s ramp   /   160 ms peak hold';rev=1.16;marks=[(0,'Inflating'),(1,'Holding'),(1.16,'Deflating'),(2.16,'Vented')]
 else:
    keys=[(0,0),(2,.65),(3.5,.65),(4.5,.8),(9,.97),(10.5,1.36),(12,1.92),(14.5,2.77),(16.5,2.77),(18,2.97),(22,3.32),(24,4.1),(25,4.1)]
    notes=[(0,'First visit to 8 psi. The arm settles at 9.55 mm of travel.'),(3.5,'At 11 psi, watch the arm extend while the pressure stays fixed.'),(4.5,'The first three diaphragms turn outward at constant pressure.'),(9,'The tip settles at 29.33 mm. Now increase to 22 psi and return to 8 psi.'),(12,'Returning to 8 psi leaves five hubs ahead of their rims.'),(14.5,'Same pressure, different shape. The two stable lengths differ by 22.60 mm.'),(16.5,'Reducing the pressure to 3.6 psi triggers a sequence of returns.'),(18,'The chambers snap back in stages while pressure stays at 3.6 psi.'),(22,'After venting, the arm returns to its original length in this elastic model.')]
    title='Pressure holds';subhead='Same pressure   /   Different lengths';rev=1.92;marks=[(0,'Inflating'),(.25,'First hold'),(.65,'Inflating'),(.8,'Holding'),(1.36,'Inflating'),(1.72,'Holding'),(1.92,'Deflating'),(2.32,'Second hold'),(2.77,'Deflating'),(2.97,'Holding'),(3.52,'Deflating'),(3.68,'Vented')]
 def latest(s,t):return [label for a,label in s if t>=a-1e-8][-1]
 fig=plt.figure(figsize=(16,9),dpi=120)
 def ft(x,y,s,size=13,c=ink,b=False,ha='left'):
    return fig.text(x,y,s,fontsize=size,va='center',ha=ha,color=c,weight='bold' if b else 'normal')
 def rule(y,x=.04,r=.96):fig.add_artist(Line2D([x,r],[y,y],transform=fig.transFigure,color=light,lw=1))
 ft(.04,.955,'SPIROB    /    R3',14,teal,True);ft(.217,.955,f'0{part+1}    {title}',21,ink,True)
 ft(.96,.955,subhead,14,sub,False,'right');rule(.914)
 metrics=[]
 for x,h in zip([.04,.246,.42,.615,.80],['SIMULATION TIME','GAUGE PRESSURE','TIP TRAVEL','EXTENSION','MOTION']):
    ft(x,.883,h,10,sub,True);metrics.append(ft(x,.842,'',20,ink,True))
 ax=fig.add_axes([.044,.602,.91,.207]);ax.set_aspect('equal');ax.set_xlim(-2,356);ax.set_ylim(-19.7,19.7)
 ax.set_yticks([]);ax.set_xticks([0,50,100,150,200,250,300,350],['0','50','100','150','200','250','300','350 mm'])
 ax.spines['left'].set_visible(False);ax.grid(axis='x',lw=.6)
 ax.axvline(L,color=sub,ls=(0,(4,3)),lw=1.2)
 ax.text(L+2,15,'Rest tip',va='center',color=sub,size=10)
 tip=ax.axvline(0,color=teal,lw=1.7,zorder=5,ymin=.17,ymax=.82)
 mods=[]
 for sg in (1,-1):
    q=ax.fill([0,0,0],[0,0,0],fc=air,ec='none')[0]
    z=ax.fill([0,0,0],[0,0,0],fc='none',ec=ink,lw=.36,zorder=4)[0]
    e=ax.plot([],[],color=orange,lw=2.6)[0]
    whole=PolyCollection([],cmap=cl,clim=(0,11),edgecolors='face',linewidths=.34,antialiaseds=True,zorder=2)
    ax.add_collection(whole)
    mods.append((sg,q,z,e,whole))
 ft(.04,.522,'Tip travel vs pressure',15,ink,True)
 ft(.308,.522,'●  Loading',11.8,blue,True);ft(.411,.522,'●  Return',11.8,orange,True)
 ft(.544,.522,'Body 3',15,ink,True)
 ft(.96,.522,'von Mises stress (MPa)',12,sub,False,'right')
 axp=fig.add_axes([.08,.156,.409,.326]);axp.grid(axis='y')
 if part:axp.set(xlim=(-.6,23),ylim=(-2,72),xticks=[0,4,8,12,16,20],yticks=[0,15,30,45,60])
 else:axp.set(xlim=(-1,41),ylim=(-11,88),xticks=np.arange(0,41,5),yticks=[-10,0,20,40,60,80])
 axp.set(xlabel='Gauge pressure (psi)',ylabel='Tip travel (mm)')
 axp.plot(d[:,4],d[:,5],c='#d5e0e9',lw=2.0)
 load,=axp.plot([],[],c=blue,lw=2.5);dec,=axp.plot([],[],c=orange,lw=2.5);dot,=axp.plot([],[],'o',mec='white',mew=2,ms=12,zorder=8)
 tag=[]
 if part:
    for t,y,txt,col in [(.65,9.55,'9.55',blue),(2.77,32.15,'32.15',orange)]:
        o,=axp.plot(8,y,'o',color=col,mec='white',mew=1,ms=10,zorder=6)
        z=axp.text(6.9,y,txt,ha='right',va='center',fontsize=11.2,color=col,weight='bold');white(z)
        tag.append((t,o,z))
 axb=fig.add_axes([.509,.118,.257,.37]);axb.set_aspect('equal');axb.set_xlim(-1.0,27.5);axb.set_ylim(-17.5,17.5);axb.axis('off')
 body=[]
 for sg in (1,-1):
    aq=axb.fill([0,0,0],[0,0,0],fc=air,ec='none')[0]
    c=PolyCollection([],cmap=cl,clim=(0,11),edgecolors='face',linewidths=.62,antialiaseds=True)
    axb.add_collection(c)
    mm,=axb.plot([],[],color='#ff9542',lw=3.1,solid_capstyle='round')
    body.append((sg,aq,c,mm))
 dots=[axb.plot([],[],'o',color=clr,mec='white',mew=1.4,ms=8,zorder=7)[0] for clr in [ink,orange]]
 cb=fig.add_axes([.767,.449,.184,.018]);cb.imshow(np.arange(256)[None,:],aspect='auto',extent=(0,11,0,1),cmap=cl);cb.set_xticks([0,5.5,11],['0','5.5','11']);cb.set_yticks([]);cb.spines[:].set_visible(False)
 ft(.766,.359,'●  Rim',12,ink,True);ft(.861,.359,'●  Hub',12,orange,True)
 ft(.766,.302,'Hub minus rim',11.8,sub);gval=ft(.766,.257,'',18,ink,True)
 ft(.766,.196,'Whole arm peak',11.8,sub);bval=ft(.766,.153,'',18,ink,True)
 rule(.092)
 note=ft(.04,.057,'',13.6,ink,True)
 ft(.04,.020,'Axisymmetric FEM   /   Slack tendons   /   True deformation scale   /   Variable slow motion   /   Assumed TPU 95A properties',10.2,sub)
 ft(.96,.020,'SIMULATION ONLY',10.2,teal,True,'right')
 def frame(t):
    sim=np.interp(t,*np.asarray(keys).T)
    ix=np.argmin(abs(d[:,1]-sim));state=d[ix];dt=state[1]
    val=latest(marks,max(0,dt-1e-5));p=state[4];dx=state[5];cold=dt<rev-1e-8
    color=blue if cold else orange
    for text,val2 in zip(metrics,[f'{dt:0.3f} s',f'{p:0.2f} psi',f'{dx:0.2f} mm',f'{state[6]:.2f}%',val]):text.set_text(val2)
    metrics[-1].set_color(color);metrics[2].set_color(teal)
    tip.set_xdata([L+dx]*2)
    Y=(X+uu[ix])[:,::-1]
    stress=fields(uu[ix],slice(None))[1]
    assert abs(stress.max()-state[13])<.01,(ix,stress.max(),state[13])
    for sg,q,z,e,whole in mods:
        whole.set_verts(Y[tri]*[1,sg]);whole.set_array(stress)
        q.set_xy(np.vstack([Y[seq],[0,0]])*[1,sg]);z.set_xy(Y[loop]*[1,sg]);e.set_data(*((Y[mem]*[1,sg]).T))
    idx=np.searchsorted(d[:,1],rev-1e-9)
    load.set_data(d[:min(ix+1,idx+1),4],d[:min(ix+1,idx+1),5]);dec.set_data(d[idx:ix+1,4],d[idx:ix+1,5]);dot.set_data([p],[dx]);dot.set_mfc(color)
    for tt,o,z in tag:o.set_visible(dt>=tt-1e-6);z.set_visible(dt>=tt-1e-6)
    Y=Y-[Y[j,0],0]
    v=stress[elems]
    for sg,aq,c,mm in body:
        aq.set_xy(np.vstack([Y[inner],[Y[k,0],0],[0,0]])*[1,sg])
        c.set_verts(Y[tri[elems]]*[1,sg]);c.set_array(v)
        mm.set_visible(False)
    for o,i in zip(dots,[R,H]):o.set_data([Y[i,0]],[Y[i,1]])
    gval.set_text(f'{state[40]:+.2f} mm');bval.set_text(f'{state[13]:.2f} MPa')
    note.set_text(latest(notes,t))
    fig.canvas.draw()
    return fig.canvas.buffer_rgba()
 if sample:
    for k2,t in enumerate(([0,6.5,14,23.5,31] if not part else [2,7,15,20,24])):
        frame(t);fig.savefig(f'qa/stress-{part}-{k2}.png',dpi=78)
 else:
    chunk=int(sys.argv[1]);fn=f'stress{chunk}.mp4'
    proc=subprocess.Popen(['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgba','-s','1920x1080','-r',str(fps),'-i','-','-c:v','libx264','-threads','3','-preset','veryfast','-crf','15','-pix_fmt','yuv420p','-movflags','+faststart',fn],stdin=subprocess.PIPE)
    for k2 in range(120*chunk,120*(chunk+1)):
        proc.stdin.write(frame(k2/fps*1.6))
        if k2%150==0:print(fn,k2,flush=True)
    proc.stdin.close();assert proc.wait()==0
 plt.close(fig)
if __name__=='__main__':
 for part in [0]:movie(part,'sample' in sys.argv)
