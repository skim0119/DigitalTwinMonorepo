from disk import *
import matplotlib.pyplot as plt,csv
from pathlib import Path
D=Path('pairs')
ink='#162f46';colors={0:'#455d77',3:'#007e72',5:'#c65014',1:'#8e5da5',33:'#988001'}
plt.rcParams.update({'font.family':'DejaVu Sans','axes.spines.top':False,'axes.spines.right':False,'text.color':ink,'axes.labelcolor':ink,'axes.titlecolor':ink,'xtick.color':ink,'ytick.color':ink,'axes.edgecolor':'#90a0b4','axes.titleweight':'bold','font.size':12,'pdf.fonttype':42})
names={0:'Flat',3:'Three crests',5:'Five crests',1:'Recessed cone',33:'Three shallow crests'}
def folder(j,h,mode='free'):
 n=20 if j==1 else 24 if h==.72 and j in (3,5) and mode=='free' else 18
 return D/f'{j}_{h}_{n}_{mode}'
def get(j,h,mode='free'):return np.loadtxt(folder(j,h,mode)/'data.csv',delimiter=',',skiprows=1)
fig,axs=plt.subplots(1,2,figsize=(12,6));fig.subplots_adjust(top=.74,bottom=.21,left=.072,right=.974,wspace=.14)
fig.text(.052,.9,'How far do two diaphragms extend together?',size=21,weight='bold')
fig.text(.052,.829,'Free hubs    /    Equal pressure on both faces of the chamber    /    Solid loading, dashed unloading',size=12)
for ax,h,title in zip(axs,[.32,.72],['0.32 mm   •   Original folds','0.72 mm   •   Rounded folds']):
 ax.set_title(title,loc='left',pad=10);ax.set(xlim=(0,5.05),ylim=(0,10),xlabel='Gauge pressure (psi)');ax.grid(color='#e0e7eb')
 for j in ([3,5,0] if h==.32 else [3,5,0,1]):
  a=get(j,h);k=a[:,0].argmax();assert len(a)==2*k+1
  ax.plot(a[:k+1,0],2*a[:k+1,1],'-',color=colors[j],lw=2.5,label=names[j],marker='o',ms=3 if j!=1 else 0)
  ax.plot(a[k:,0],2*a[k:,1],'--',color=colors[j],lw=1.65)
 ax.legend(loc='upper left',frameon=True,edgecolor='none',fontsize=10)
axs[0].set_ylabel('Total hub-to-hub extension (mm)')
fig.text(.052,.065,'Both panels use the same 10.70 mm outer radius and 2.65 mm hub. The recessed cone approximates the earlier R5 profile.',size=10)
for ext in ['png','pdf']:fig.savefig(D/f'extension.{ext}',dpi=175)
with open(D/'extension.csv','w') as f:
 w=csv.writer(f);w.writerow('shape wall_mm condition branch psi pair_mm single_hub_deg peak_strain_pct peak_vm_MPa'.split())
 for h,js in [(.32,[0,3,5]),(.72,[0,3,5,33,1])]:
  for j in js:
   for m in (['free','lock','reverse'] if j in [3,5] and h==.72 else ['free']):
    a=get(j,h,m);k=a[:,0].argmax()
    for i,r in enumerate(a):w.writerow([names[j],h,m,'loading' if i<k else 'peak' if i==k else 'unloading',round(r[0],4),2*r[1],r[2],*r[5:7]])
    print(j,h,m,np.round([*a[k,[1,2,5,6]],max(abs(a[:,11])),np.max(abs(a[:,1]-a[::-1,1]))*2 if m=='free' else 0],5))
for h,js in [(.32,[0,3,5]),(.72,[0,3,5,1])]:
 fig,axs=plt.subplots(2,len(js),figsize=(12,6.8));fig.subplots_adjust(top=.82,bottom=.095,left=.024,right=.876,wspace=.08,hspace=.16)
 fig.text(.04,.92,f'Paired diaphragms at 5 psi   /   {h} mm wall',size=20,weight='bold')
 fig.text(.04,.858,'Deformed plan view of one diaphragm per pair. Values are mid-surface peaks. The lower diaphragm mirrors the upper one.',size=11)
 for k,j in enumerate(js):
  obj=np.load(folder(j,h)/('%03d.npz'%get(j,h)[:,0].argmax()));r,t=obj['r'],obj['t'];Q=obj['q'];a,b=basis(Q.shape[0]-3,Q.shape[1],r,t)
  x,y=[a[0]@w@b[0].T for w in Q.transpose(2,0,1)[:2]]
  for i in range(2):
   ax=axs[i,k];ax.axis('off');ax.set_aspect('equal')
   if i==0:ax.set_title(names[j])
   close=lambda q:np.c_[q,q[:,0]]
   z=obj['out'][:,:,i]*[100,1][i]
   im=ax.pcolormesh(close(x),close(y),close(z),shading='gouraud',cmap=['inferno','viridis'][i],vmin=0,vmax=([16,4] if h==.32 else [5,1.2])[i])
   ax.add_patch(plt.Circle((0,0),2.66,color=ink));ax.text(.96,.03,f'{z.max():.2f}',transform=ax.transAxes,ha='right',size=10)
   if k==0:
    cb=fig.colorbar(im,cax=fig.add_axes([.9,.525-i*.394,.015,.29]));cb.set_label(['Principal strain (%)','von Mises stress (MPa)'][i])
 fig.savefig(D/f'fields-{h}.png',dpi=140)
