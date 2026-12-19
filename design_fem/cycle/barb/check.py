from classify import *
from scipy.ndimage import label
from PIL import Image,ImageDraw
d,p,R=get('side-fine')
print(R)
s=points(p[p[:,7]<=3],R)
for l,h in [(-9,-2.5),(-2.5,0)]:
 q=s[(s[:,1]>l)&(s[:,1]<h)];print(len(q),q[:,4].min() if len(q) else '')
print('fold',s[s[:,6]==3,11].min(),s[s[:,6]==3,11].max())
p=p[p[:,7]>=4]
z=np.unique(p[:,4]);scale=10
print(len(z),z[:6],z[-1],np.unique(p[:,6])[:5])
vol=np.zeros((len(z),400,540),bool)
for i,group in enumerate(np.split(p,np.where(np.diff(p[:,4])>0)[0]+1)):
 im=Image.new('1',(540,400));dr=ImageDraw.Draw(im)
 for a in group:
  x,y,b,c=np.rint((a[:4]-[96,100,96,100])*scale).astype(int)
  dr.line((x,y,b,c),fill=1,width=max(1,round(a[6]*scale)))
 vol[i]=np.asarray(im)
Z,Y,X=np.ogrid[:len(z),:400,:540]
ax=(X/scale+96-R[0,3])*R[0,1]+(z[:,None,None]-.06-R[2,3])*R[2,1]
rad=np.hypot(Y/scale-120,(z[:,None,None]-.06-R[2,3])*R[0,1]-(X/scale+96-R[0,3])*R[2,1])
vol[(abs(ax+8)<.2)&(rad<1.15)]=1
del rad,ax
a,n=label(~vol)
for y,r in [(-8.6,0),(-7,0),(0,0),(7,4),(21,0),(28,4),(38,0)]:
 x,b,h=R[:3,:3]@[r,y,0]+R[:3,3]
 print(y,r,a[np.argmin(abs(z-.06-h)),round((b-100)*scale),round((x-96)*scale)])
print('outside',a[0,0,0])
