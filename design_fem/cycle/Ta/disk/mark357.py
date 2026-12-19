import trimesh as tm,numpy as np,zipfile,re
from pathlib import Path
D=Path('seven/labeled');D.mkdir(exist_ok=True)
glyph={'T':[7,2,2,2,2],'a':[0,6,1,7,7],'3':[7,1,7,1,7],'5':[7,4,7,1,7],'7':[7,1,3,2,2]}
glyph['a']=[7,5,7,5,5]
with zipfile.ZipFile('seven/lateral/Ta357-side.3mf') as src,zipfile.ZipFile(D/'Ta357-side.3mf','w',zipfile.ZIP_DEFLATED,compresslevel=2) as out:
 for f in src.namelist():
  b=src.read(f)
  if f.startswith('3D/Objects/object_'):
   i=int(f[-7])-1;j=3+i*2;t=np.deg2rad([30,0,15][i]);c,s=np.cos(t),np.sin(t)
   R=np.array([[c,s,0],[-s,c,0],[0,0,1]])
   m=tm.load(f'seven/links/SpiRob-Ta{j}.stl')
   boxes=[]
   for k,ch in enumerate('Ta'+str(j)):
    for row,mask in enumerate(glyph[ch]):
     for col in range(3):
      if not mask & (4>>col):continue
      a=tm.creation.box([.71,.96,.396]);x,y,z=a.vertices.T.copy()
      x+=(k*4+col-5)*.69;z+=15.96+(row-2)*.38
      y+=np.sqrt((16.37309-(z-13)*12.57309/7.8)**2-x*x)+.21
      a.vertices=np.c_[x,y,z]@R.T;boxes.append(a)
   body=tm.boolean.union([m,tm.boolean.union(boxes)])
   print(j,body.is_volume,body.body_count,body.volume-m.volume,flush=True);assert body.is_volume and body.body_count==1
   body.export(D/f'Ta{j}.stl')
   body.apply_translation(-m.bounds.mean(0))
   mesh='<mesh><vertices>'+''.join('<vertex x="%.9g" y="%.9g" z="%.9g"/>\n'%tuple(v) for v in body.vertices)+'</vertices><triangles>'+''.join('<triangle v1="%d" v2="%d" v3="%d"/>\n'%tuple(v) for v in body.faces)+'</triangles></mesh>'
   b=re.sub(b'<mesh>.*?</mesh>',mesh.encode(),b,count=1,flags=re.S)
  out.writestr(f,b)
