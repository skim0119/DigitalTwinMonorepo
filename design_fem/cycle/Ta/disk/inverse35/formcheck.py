from trial import *
n=int(sys.argv[1]);angles=np.array([5,10,15,20,25,30,32,33,34,35,36,37,38,39,39.25])
m=6*round(n*5/6)
# Save continuous path at checkpoints
import inspect
code=inspect.getsource(form).replace('  prev=ang','  print(ang,*shape(Q),hist[-1][4],flush=True)\n  np.savez(Path("inverse35")/(f"path{n}_{ang:g}.npz"),Q=Q,hist=hist)\n  prev=ang')
exec(code)
form(.32,n,m,3,27,'path',angles,1.,0)
