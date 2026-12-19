from three import *
def rank(d='trio',stage='fine'):
 data=[]
 for f in Path(d).glob(stage+'_*/data.csv'):
  a=np.loadtxt(f,delimiter=',',skiprows=1,ndmin=2)
  if a.shape[0]!=3:continue
  p=list(map(float,f.parent.name.split('_')[1:]))
  data.append([*p,*a[:,2],a[:,2].mean(),a[-1,5],a[:,12].max()])
 if data:
  z=np.array(sorted(data,key=lambda x:-x[len(p)]));print(len(z));print(z[:5].round(3))
if __name__=='__main__':rank(*sys.argv[1:])
