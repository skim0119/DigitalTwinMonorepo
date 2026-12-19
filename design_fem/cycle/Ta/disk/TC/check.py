import numpy as np,glob
for f in sorted(glob.glob('TC/*iter*/data.csv')+glob.glob('TC/*ref*/data.csv')):
 d=np.loadtxt(f,delimiter=',',skiprows=1,ndmin=2);k=d[:,0].argmax();a=d[k];t=d[:,2];phi=a[2] 
 print(f.split('/')[1],len(d),np.round([a[1],phi,np.max(abs(t-phi*d[:,0]/5))/phi*100,a[5],a[3],max(d[:,12]),max(d[:,11])*1e6],4))
