from disk import *
from scipy.signal import find_peaks
from matplotlib import pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
def calc(key):
 D=np.loadtxt('transient/'+key+'.csv',delimiter=',',skiprows=1)
 Q=np.fromfile('transient/'+key+'.bin',dtype='f').reshape(-1,33,150,3)
 assert len(D)==len(Q)
 r=np.array([4.8]);t=np.linspace(0,np.pi*2,360,endpoint=False)
 R,T=basis(30,150,r,t)
 z=(R[0]@Q[:,:,:,2]@T[0].T)[:,0]
 modes=abs(np.fft.rfft(z,axis=1)[:,:10])*2/z.shape[1]
 peaks=[len(find_peaks(np.tile(v,3),prominence=.08)[0]) for v in z]
 peaks=np.rint(np.array(peaks)/3)
 print(key,len(D),D[-1,:3],peaks[-1],'maxima',D[:,4].max(),D[:,5].max(),D[:,6].max(),'min torque',D[:,2].min(),'crossover',D[np.where(modes[:,5]>modes[:,3])[0][0],0])
 print([(round(D[i,0],3),int(peaks[i])) for i in np.where(np.diff(peaks))[0]+1][:20])
 np.savetxt('transient/trace-'+key+'.csv',np.c_[D[:,:7],peaks,modes[:,1:]],delimiter=',',fmt='%.9g',header='time_ms,twist_deg,torque_Nmm,elastic_mJ,kinetic_mJ,scaled_grad,iterations,ring_crests,'+','.join(f'wave_{j}_mm' for j in range(1,10)),comments='')
 return D,modes,z
if __name__=='__main__':
 vals=[calc(k) for k in 'abd']
 D,M,z=vals[-1]
 ink='#16324b';blue='#145998';teal='#007765';red='#bd4e1f';gray='#4b6478'
 plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False,'text.color':ink,'axes.labelcolor':gray,'axes.edgecolor':'#bdced9','ytick.color':gray,'xtick.color':gray,'pdf.fonttype':42})
 f=plt.figure(figsize=(12.8,9))
 f.text(.055,.936,'SpiRob    /    What happens while the hub is held still?',size=21,weight='bold')
 f.text(.056,.893,'0.24 mm annulus   •   Hub rotates from 39° to 40° in 0.8 ms, then holds   •   No pressure   •   30 × 150 spline spans',size=12)
 a=f.add_axes([.084,.563,.836,.264]);a.pcolormesh(D[:,0],np.arange(360),z.T,cmap='RdBu_r',shading='auto',vmin=-.8,vmax=.8,rasterized=True)
 a.set(xlim=(0,2.4),ylim=(0,360),yticks=np.arange(0,361,90),ylabel='Material angle (°)',xlabel='Simulated time (ms)')
 a.set_title('Height along the 4.8 mm material ring    /    Crests in red, troughs in blue',loc='left',size=12,weight='bold')
 a.axvline(.8,color=ink,ls='--',lw=1.3)
 for j in range(2):
  ax=f.add_axes([.083+j*.474,.239,.38,.207]);ax.axvline(.8,color=ink,ls='--',lw=1)
  if j:
   for i,(E,m,w) in enumerate(vals):ax.plot(E[:,0],E[:,2],label=['8 µs','5 µs','3 µs'][i],c=[gray,red,blue][i],lw=1.6)
  else:
   for n,c in [(3,blue),(5,red),(6,teal)]:ax.plot(D[:,0],M[:,n],label=f'{n} waves',lw=2,c=c)
  ax.set(xlim=(0,2.4),xlabel='Simulated time (ms)',ylabel=['Wave amplitude (mm)','Hub torque (N mm)'][j])
  ax.set_title(['Competing wrinkles at r₀ = 4.8 mm','Time-step sensitivity'][j],weight='bold',loc='left',size=12)
  ax.grid(color='#e3edf2');ax.legend(loc='best',framealpha=.9,fontsize=9)
 f.text(.055,.139,'The dashed line marks the end of the imposed rotation. The movie follows the 3 µs run. A small random initial velocity breaks symmetry.',size=10.7)
 f.text(.055,.099,'Implicit Euler, consistent mass, density 1,200 kg/m³, assumed mass damping 1,200 s⁻¹, incompressible neo-Hookean TPU, E = 20 MPa.',size=10.7)
 f.text(.055,.059,'This is one simulated path. The wrinkle count and timing depend on imperfections, damping, and mesh. Contact and damage are omitted.',size=10.7)
 f.savefig('transient/transition.pdf',dpi=175);f.savefig('transient/trace.png',dpi=150)
