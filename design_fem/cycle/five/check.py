import numpy as np
from scipy.ndimage import label
v=np.fromfile('vol.bin',np.uint8).reshape(306,500,1375)
k,j,i=np.ogrid[:306,:500,:1375]
z=k*.12+.14-18.966575
x=i*.08+68-79.6134129
y=j*.08-20
ax=.99901*x-.044491*z
r2=(.044491*x+.99901*z)**2+y*y
v[(abs(ax+8)<.2)&(r2<1.1**2)]=1
w,n=label(v==0)
def at(a):return w[round((18.966575-.044491*a-.14)/.12),250,round((79.6134129+.99901*a-68)/.08)]
print('outside',w[0,0,0],'axis',[(a,at(a)) for a in [-8.6,-6,1,8,21,27,41,46,61,66,78,84,87.6,90]])
print('volume',np.sum(w==at(8))*.08**2*.12)
