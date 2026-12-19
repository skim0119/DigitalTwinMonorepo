from viz import *
import csv
from matplotlib.colors import Normalize
from scipy.integrate import cumulative_trapezoid
folder=Path('out/records')
def atlas():
 labels={'fine':'40 psi/s    /    0.50 ms limit','slow':'4 psi/s    /    2.00 ms limit','holds':'Pressure holds    /    1.00 ms limit','baseline':'40 psi/s    /    1.00 ms limit','lower':'40 psi/s    /    Lower damping'}
 for name,label in labels.items():
    dd,qq=inputs(name); ix=dd[:,12].argmax()
    instants={'peak':ix,'end':len(dd)-1}
    if name=='holds':
        for k,t in zip(('8up','11hold','8dn','3.6hold'),(.65,1.36,2.77,3.52)):
            instants[k]=np.argmin(abs(dd[:,1]-t))
    elif name=='fine':
        for k,t in zip(('peakHold','vent','recoil'),(1.16,2.16,2.1771875)):instants[k]=np.argmin(abs(dd[:,1]-t))
    dst=folder/name;dst.mkdir(exist_ok=True)
    arr={}
    for key,i in instants.items():
        e,s=fields(qq[i],slice(None));assert abs(e.max()-dd[i,12])<.01 and abs(s.max()-dd[i,13])<.01
        arr[key+'_u_rz_mm']=qq[i];arr[key+'_strain_pct']=e;arr[key+'_mises_MPa']=s;arr[key+'_row']=i
    np.savez_compressed(dst/'fields.npz',**arr)
    wf=6.894757293*cumulative_trapezoid(dd[:,4],dd[:,8],initial=0)
    diss=cumulative_trapezoid(dd[:,11],dd[:,1],initial=0)
    np.savetxt(dst/'energy.csv',np.c_[dd[:,1],wf,dd[:,9],dd[:,10],diss,wf-dd[:,9]-dd[:,10]-diss],delimiter=',',fmt='%.9g',header='time_s,pressure_work_mJ,elastic_mJ,kinetic_mJ,damping_mJ,imbalance_mJ',comments='')
    fig=plt.figure(figsize=(14,8.7),dpi=125)
    fig.text(.038,.942,'SpiRob R3   /   '+label,weight='bold',size=20)
    fig.text(.038,.895,'Axisymmetric FEM   •   Whole-arm fields in the deformed state   •   Each row uses its own color scale',size=12.2,color=sub)
    for i,(key,title) in enumerate([('peak','Maximum local stretch'),('end','Last time step')]):
        r=instants[key];Y=(X+qq[r])[:,::-1];x=.038;y=.821-.394*i
        fig.text(x,y,title,weight='bold',size=14.4,color=teal)
        fig.text(.96,y,f'{dd[r,1]:.4f} s     /     {dd[r,4]:.2f} psi     /     {dd[r,5]:+.4f} mm',ha='right',size=11.5,color=ink)
        for k,(field,text,u) in enumerate([('strain_pct','Maximum principal strain','%'),('mises_MPa','Von Mises stress',' MPa')]):
            yb=y-.152-.163*k;e=arr[key+'_'+field];cap=e.max()
            ax=fig.add_axes([.038,yb,.73,.14]);ax.set_aspect('equal');ax.set_xlim(-2,352);ax.set_ylim(-20,20);ax.axis('off')
            for s in [1,-1]:
                mac=PolyCollection(Y[tri]*[1,s],array=e,edgecolor='face',lw=.18,cmap=cl,clim=(0,cap))
                ax.add_collection(mac)
            peak=Y[tri[e.argmax()]].mean(0)
            ax.plot(*peak,'o',ms=7,mfc='none',mec=orange,mew=1.6)
            fig.text(.777,yb+.097,text,size=11.3,weight='bold')
            fig.text(.777,yb+.061,f'Peak   {cap:.4g}{u}',size=11)
            cb=fig.add_axes([.777,yb+.027,.17,.012]);cb.imshow(np.arange(256)[None,:],extent=(0,1,0,1),aspect='auto',cmap=cl)
            cb.set_xticks([0,.5,1],['0',f'{cap/2:.3g}',f'{cap:.3g}']);cb.set_yticks([]);cb.spines[:].set_visible(False);cb.tick_params(labelsize=8.1,length=2)
    fig.text(.038,.033,'Circles mark peak elements. Small end-state values are magnified by the color scale. Permanent set and damage are outside this model.',color=sub,size=10.7)
    fig.savefig(dst/'stress-strain.png',dpi=160);fig.savefig('qa/check-'+name+'.png',dpi=65);plt.close(fig)
 np.savez_compressed(folder/'mesh.npz',X_rz_mm=X,t6_perimeter=tri,wet=seq,boundary=loop,shoulders=ii)
if __name__=='__main__':atlas()
