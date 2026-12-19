import glob,numpy as np
for f in sorted(glob.glob('freeze/*/data.csv')):
 if 'test' in f:continue
 d=np.loadtxt(f,delimiter=',',skiprows=1,ndmin=2);print(f[7:-9],len(d),'max err %.1g'%d[:,-2].max(),'peak',d[d[:,0].argmax(),:7].round(3),'last',d[-1,:3].round(3))
