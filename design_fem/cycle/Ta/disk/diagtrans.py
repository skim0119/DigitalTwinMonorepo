import numpy as np,glob
for ff in sorted(glob.glob('transient/*.csv')):
 a=np.loadtxt(ff,skiprows=1,delimiter=',',ndmin=2)
 print(ff,len(a),np.round(a[-1,:7],6),a[-1,7:14].round(4))
 print('max KE',a[a[:,4].argmax(),:5].round(5),'residual',a[:,5].max())
