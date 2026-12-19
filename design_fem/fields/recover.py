"""Recover previously unsaved displacement DOFs. No source data is overwritten."""
from pathlib import Path
import numpy as np,os,sys
base=Path(__file__).resolve().parent
dest=base/'data'
dest.mkdir(exist_ok=True)
def linear():
 os.chdir(base.parent)
 src=Path('full.py').read_text().split("np.savez('full'")[0]
 env={}
 sys.argv=['full.py','.23']
 exec(src,env)
 old=np.load('full0.23.npz')
 assert np.allclose(old['U'],env['U'],atol=1e-8)
 b=env['B']
 np.savez(dest/'fullp2',X=b.doflocs[:,::2].T,U=env['u'].reshape(-1,2),t=env['t'])
def comp():
 os.chdir(base.parent/'folds/tendon')
 sys.path.insert(0,str(Path.cwd()))
 src=Path('compensation.py').read_text().split("  np.savetxt")[0]
 exec(src+"  np.savez(dest/('comp-%g'%load),U=u.reshape(-1,2),psi=psi,force=load)\ncalc()",{'dest':dest})
def tendon():
 os.chdir(base.parent/'folds/tendon')
 sys.path.insert(0,str(Path.cwd()))
 src=Path('damage.py').read_text().split('  G=gradient(u)+np.eye')[0]
 exec(src+'''  np.savez(dest/('ax-%g-%g'%(psi,tt)),U=u)
  print("axial state",psi,tt,flush=True)
for p in [40,23.445707,0,10]:field(p)
''',{'dest':dest})
if __name__=="__main__":
 for mode in sys.argv[1:] or ['comp','linear','tendon']:
  globals()[mode]()
