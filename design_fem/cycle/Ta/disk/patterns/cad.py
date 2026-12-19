from model import *
name=sys.argv[1]
p=json.load(open(root/'selected.json'))[name] if name in 'ABC' else [name]
h,V,kmax=thickness(p,193,432);x,w,k,*_=surf[193,432]
print('thickness',h.min(),h.max(),V,kmax,flush=True)
import trimesh as tm
hi=x+w*h[:,:,None]/2;lo=x-w*h[:,:,None]/2
v=np.vstack([hi.reshape(-1,3),lo[::-1].reshape(-1,3)])
I=np.arange(len(v)).reshape(-1,432);J=np.roll(I,-1,1);K=np.roll(I,-1,0);L=np.roll(K,-1,1)
faces=np.concatenate([np.stack([I,K,L],2),np.stack([I,L,J],2)]).reshape(-1,3)
solid=tm.Trimesh(v,faces,process=False);assert solid.is_volume;print('diaphragm only',solid.volume,flush=True);solid.export(root/'cores'/f'{name}-membrane.stl')
s=Path('cad7.py').read_text().split("if __name__")[0]
s=s[:s.index(' geom=')]+''' hi,lo=skins
 bottom=-3.8
'''+s[s.index(' l=par'):]
s=s.replace('from solid3 import tm','import trimesh as tm').replace('seven/kit','patterns/cores').replace('assert cross[...,2].min()>0','pass').replace('-.16','-edge').replace('+.16','+edge').replace('m.volume-1)<.002','m.volume-1)<.003')
edge=float(h[0,0])/2;skins=(hi,lo)
exec(s)
make(name,[40,2.9,2.,.72,.65])
s=Path('link7.py').read_text()
s=s[:s.index('j=int')]+"""j=sys.argv[1];root=Path('patterns/CAD');name='Ta3-'+j;bed=3.8;z0=9.;rim=16.37309;neck=20.8
"""+s[s.index('gm.initialize'):]
s=s.replace('seven/kit','patterns/cores').replace('MeshSizeMax=.48','MeshSizeMax=.32')
exec(s)
