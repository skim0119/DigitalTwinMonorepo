import sys,os;sys.path.insert(0,os.getcwd())
import numpy as np
from pathlib import Path
D=Path('twist')
def load(k,s='cycle21'):return np.loadtxt(D/'runs'/(k+s)/'data.csv',skiprows=1,delimiter=',',ndmin=2)
if __name__=='__main__':
 for k in 'TLKSH':
  d=load(k);print(k,len(d),'max grad',d[:,11].max(),'min z normal',d[:,7].min())
  print('rot',np.round(d[:,2],1),'\nz',np.round(d[:,1],1))
  if len(d)>=26:print('35',np.round(d[25],3))
  if (D/'runs'/(k+'mesh')/'data.csv').exists():print('mesh',np.round(load(k,'mesh')[-1,[0,1,2,5,6]],3))
