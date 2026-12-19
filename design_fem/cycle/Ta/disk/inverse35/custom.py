from rank import *
k=sys.argv[1]
if k=='check':
 n=int(sys.argv[2]);ang=float(sys.argv[3])
 one([ang,0,1],f'reform{n}_{ang}',n,inc=5,steps=[2,8,20,35])
if k in ['cycle','mesh']:
 tag=sys.argv[2];Q=np.load(D/(tag+'.npz'))['Q'];n=21 if k=='cycle' else 27
 test(k+tag,Q,cycle if k=='cycle' else [1,2,5,10,20,27.5,35],n,6*round(n*5/6),verify=True,detail=True)
