from viz import *
import shutil
folder=Path('out/records')
dest=folder/'source';dest.mkdir(exist_ok=True)
for n in ['fine','holds','lower','baseline','slow']:
 for f in ('states.csv','eig.csv'):
    if Path(n,f).exists():shutil.copy2(Path(n,f),folder/n)
for f in ['cycle.py','hold.py','native.cpp','eiglib.cpp','checkeig.py','eig.py','equilibria.py','metrics.py','movie.py','field_atlas.py']:
 shutil.copyfile(f,dest/f)
for f in ['toolpath.cpp','backing.cpp','qs.py','block.py','classify.py','risk.py','surface.py']:
 shutil.copyfile(f,dest/f)
shutil.copyfile('../fusion16/profile.py',dest/'profile_r3.py')
shutil.copyfile('../folds/solver.py',dest/'solver.py')
shutil.copyfile('eq.log',folder/'holds/equilibrium.txt')
np.savez_compressed(dest/'r3.npz',X=X,t=m.t,links=np.load('../folds/target16.npz')['links'],seq=seq,loop=loop,active=active,ii=ii,L=L,ex=np.load('../folds/target16.npz')['U'][0],markers=np.array([points(i) if active[i] else [-1,-1] for i in range(20)]))
(dest/'geometry.py').write_text('''import numpy as np
from solver import Model
d=np.load('r3.npz')
X,t,seq,loop,links,active,ii,L,markers=(d[x] for x in 'X t seq loop links active ii L markers'.split())
def points(i):return tuple(markers[i])
wet=set(tuple(sorted((int(i),int(j)))) for i,j in zip(seq[::2],seq[2::2]))
m=Model(X[:t.max()+1],t,wet)
assert np.allclose(X,m.X)
''')
p=Path('solve.py').read_text().replace('sys.path[:0]=[\'../folds\',\'../mechanism\']','').replace('from observe import X','from geometry import m,X').replace("m,paths,links=pickle.load(open('../folds/target16.cache','rb'))",'').replace("np.load('../folds/target16.npz')['U'][0]","np.load('r3.npz')['ex']").replace('M[fixed,:] if False else None','')
(dest/'solve.py').write_text(p)
p=Path('viz.py').read_text().replace("m=pickle.load(open('../folds/target16.cache','rb'))[0]","from geometry import m").replace("sys.path.extend(['../mechanism','../folds'])",'')
(dest/'viz.py').write_text(p)
pp=Path('classify.py').read_text()
prep=Path('../fusion16/check_section.py').read_text()
p=pp[:pp.index("exec(Path")]+"""from profile_r3 import *
from shapely.geometry import Polygon
from shapely.validation import explain_validity
"""+prep[prep.index('def trace'):prep.index('g=None')]+"""active=np.array(ACTIVE);bodies=np.array(BODIES)
"""+pp[pp.index("blank,outer,inside"):];(dest/'classify.py').write_text(p)
(dest/'build.sh').write_text('set -e\n'+Path('build.sh').read_text()+Path('build.sh').read_text().replace('native.dylib native.cpp','eiglib.dylib eiglib.cpp')+'clang++ -std=c++17 -O3 toolpath.cpp -o toolpath\nclang++ -std=c++17 -O3 backing.cpp -o backing\n')
for k in ['side-b94','side-b85','side-tree','side-all','side-bed','side-none','tip-tree','tilt-tree','tip-bed','tilt-bed','tip-all','tilt-all','tip-none','tilt-none']:
 dest2=folder/'slicing'/k;dest2.mkdir(exist_ok=True,parents=True)
 for f in ['result.json','support.csv']:
    shutil.copyfile(Path('slices',k,f),dest2/f)
for n in ['side','tip','tilt']:
 np.savetxt(folder/'slicing'/(n+'-placement.csv'),np.load('slices/'+n+'.npy'),delimiter=',')
import importlib.metadata
(dest/'requirements.txt').write_text(''.join(k+'=='+importlib.metadata.version(k)+'\n' for k in ['numpy','scipy','scikit-fem','matplotlib','shapely','trimesh','gmsh']))
print('ready')
