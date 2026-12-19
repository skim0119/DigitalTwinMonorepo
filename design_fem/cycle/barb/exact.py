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
scale=12.5;vol=np.fromfile("vol.bin",bool).reshape(306,500,675)
Z,Y,X=np.ogrid[:len(z),:500,:675]
ax=(X/scale+96-R[0,3])*R[0,1]+(z[:,None,None]-.06-R[2,3])*R[2,1]
rad=np.hypot(Y/scale-20,(z[:,None,None]-.06-R[2,3])*R[0,1]-(X/scale+96-R[0,3])*R[2,1])
vol[(abs(ax+8)<.2)&(rad<1.7)]=1
del rad,ax
a,n=label(~vol)
for y,r in [(-8.6,0),(-7,0),(0,0),(7,4),(21,0),(28,4),(38,0)]:
 x,b,h=R[:3,:3]@[r,y,0]+R[:3,3]
 print(y,r,a[np.argmin(abs(z-.06-h)),round((b-100)*scale),round((x-96)*scale)])
print('outside',a[0,0,0])
