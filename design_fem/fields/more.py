from recover import *
srcpath=base.parent/'folds/tendon'
sys.path.insert(0,str(srcpath))
os.chdir(dest)
from shutil import copyfile
for filename in ['plus.npz','run15-0.1.npz','run30-0.1.npz']:
 copyfile(srcpath/filename,dest/filename)
cond=(srcpath/'condense.py').read_text().replace('if psi in [0,10,23.445707,40]:','if True:').split("if __name__")[0]
br=(srcpath/'branch.py').read_text().split("for p in sys.argv")[0]
rec=(srcpath/'damage.py').read_text().split('  G=gradient(u)+np.eye')[0]
for p in [30,15]:
 if not Path('modes%g.npz'%p).exists():
  exec(cond+"\ncalc('plus',p)")
  assert np.allclose(np.load('C%g.npz'%p)['C'],np.load(srcpath/('C%g.npz'%p))['C'])
  exec(br+"\nrun(p)")
 try:
  exec(rec+'''  np.savez(dest/('ax-%g-%g'%(psi,tt)),U=u)
  print("axial state",psi,tt,flush=True)
field(p)''')
 except Exception as e:print('no state',p,e)
os.chdir(srcpath)
rec=rec.replace("run%g-0.1.npz","run%g-0.npz").replace('[.1,.11,.12,.13,.14,.15,.18,.2]','[.02,.04,.06,.08]').replace("loads=b['out'][:,1];states=b['U']","loads=np.r_[0,b['out'][:,1]];states=np.concatenate([(Y-X)[None],b['U']])")
exec(rec+'''  np.savez(dest/('slack-%g-%g'%(psi,tt)),U=u)
  print("slack state",psi,tt,flush=True)
for p in [0,10,23.445707,40]:field(p)''')
