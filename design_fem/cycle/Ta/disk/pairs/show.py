from pathlib import Path
import numpy as np
for f in sorted(Path('pairs').glob('*/data.csv')):
 a=np.loadtxt(f,delimiter=',',skiprows=1,ndmin=2);b=a[a[:,0].argmax()]
 print(f.parent.name,len(a),np.round([b[0],b[1]*2,b[2],b[5],max(a[:,12]),a[-1,1]*2],3))
