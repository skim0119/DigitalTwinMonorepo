from sweep import *
def collect(prefix):
 data=[]
 for f in Path('opt').glob(prefix+'_*/data.csv'):
  a=np.loadtxt(f,delimiter=',',skiprows=1,ndmin=2)
  if a.shape[0]<3:continue
  args=list(map(float,f.parent.name.split('_')[1:]))
  v=[a[np.argmin(abs(a[:,0]-p)),2] for p in (1,2,5)]
  data.append([*args[:4],*v,np.mean(v),max(a[:,5]),max(a[:,11]),*args[4:]])
 data=np.array(sorted(data,key=lambda p:-p[7]))
 np.savetxt('opt/'+prefix+'.csv',data,delimiter=',',header='freeze_deg,amplitude_mm,blend,wall_mm,deg1,deg2,deg5,score,peakstrain_pct,residual,dome_mm',comments='')
 return data
if __name__=='__main__':
 d=collect(sys.argv[1]);print(len(d));print(d[:10].round(3))
