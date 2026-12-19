import numpy as np,matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter
from pathlib import Path
d=Path("patterns/review")
def projection(j):
 a=np.load(d/f'b{j}.npy')
 x,y,u,v,z,h,w,s=a.T
 q=(s==0)&(np.minimum(y,v)>1)&(np.maximum(y,v)<11)&(z>5)&(z<28)
 x,y,u,v,z,h,w,s=a[q].T
 n=np.ceil(np.abs(x-u)/.04).astype(int)+1
 i=np.repeat(np.arange(len(n)),n)
 t=(np.arange(len(i))-(n.cumsum()-n)[i]+.5)/n[i]
 xx=x[i]+(u-x)[i]*t
 wt=np.hypot(x-u,y-v)*h*(w-h*(1-np.pi/4))/n
 ar=np.histogram2d(16.37309-z[i]+h[i]/2,xx,bins=275,range=[[-11,11]]*2,weights=wt[i])[0]/.08**2
 return gaussian_filter(ar,.21/.08)
arr=np.stack([projection(j) for j in (3,5,7)])
xx=np.arange(-11,11,.08)+.04
r=np.hypot(xx,xx[:,None]);delta=arr-arr.mean(axis=0)
delta[:,(r<2.7)|(r>10.6)]=np.nan
fig,axes=plt.subplots(1,3,figsize=(11,4.55));fig.subplots_adjust(left=.03,bottom=.2,right=.97,top=.80,wspace=.05)
fig.text(.05,.923,'Where the QIDI toolpaths differ',weight='bold',fontsize=17,color='#18334e')
fig.text(.05,.86,'View along the hub axis   •   Red shows more TPU than the three-design average, blue shows less.',fontsize=11)
for a,dl,name in zip(axes,delta,['A    Spiral','B    Wavy','C    Chiral']):
 im=a.imshow(dl,origin='lower',extent=[-11,11]*2,cmap='RdBu_r',vmin=-.35,vmax=.35)
 for R in [2.7,10.6]:a.add_patch(plt.Circle((0,0),R,fill=False,color='.45',lw=.55))
 a.axis('off');a.set_title(name,weight='bold',color='#18334e',fontsize=12)
fig.colorbar(im,cax=fig.add_axes([.27,.13,.46,.031]),orientation='horizontal',extend='both',ticks=[-.3,-.15,0,.15,.3]).set_label('Projected TPU difference from sliced paths (mm)',fontsize=10)
fig.savefig(d/'difference.png',dpi=140)
