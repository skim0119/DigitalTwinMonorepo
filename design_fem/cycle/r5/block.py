from classify import *
import zipfile,trimesh as tm,uuid
def blocker(pct):
    path=Path('slices')/('side-b%d'%pct)
    path.mkdir(exist_ok=True)
    # Tapered solid support exclusion volume. Its radius follows each body, with a short transition between shoulders.
    pts=[ [0.,-11.],[1.1,-11.],[1.1,-2.55],[2.4,-2.4],[2.4,1.2] ]
    for a,b,c,d in bodies:pts.extend([[b[1]*pct/100,a[0]],[b[1]*pct/100,d[0]]])
    pts.extend([[0,bodies[-1,-1,0]],[0,0]])
    m=tm.creation.revolve(np.array(pts),sections=72)
    R=np.load('slices/side.npy')
    m.apply_transform(R@tm.transformations.rotation_matrix(-np.pi/2,[1,0,0]))
    off=m.bounds.mean(0);m.apply_translation(-off)
    assert m.is_volume
    verts=''.join('     <vertex x="%.7f" y="%.7f" z="%.7f"/>\n'%tuple(v) for v in m.vertices)
    faces=''.join('     <triangle v1="%d" v2="%d" v3="%d"/>\n'%tuple(x) for x in m.faces)
    obj=f'''  <object id="3" p:UUID="{uuid.uuid4()}" type="model">
   <mesh>
    <vertices>
{verts}    </vertices>
    <triangles>
{faces}    </triangles>
   </mesh>
  </object>
 '''
    a,b,c=off
    comp=f'''    <component p:path="/3D/Objects/object_1.model" objectid="3" p:UUID="{uuid.uuid4()}" transform="1 0 0 0 1 0 0 0 1 {a} {b} {c}"/>
   '''
    part=f'''    <part id="3" subtype="support_blocker">
      <metadata key="name" value="Exclude supports from core and inner folds - {pct} percent"/>
      <metadata key="matrix" value="1 0 0 {a} 0 1 0 {b} 0 0 1 {c} 0 0 0 1"/>
      <mesh_stat face_count="{len(m.faces)}" edges_fixed="0" degenerate_facets="0" facets_removed="0" facets_reversed="0" backwards_edges="0"/>
    </part>
  '''
    with zipfile.ZipFile('slices/side-tree/review.3mf') as old,zipfile.ZipFile(path/'block.3mf','w',zipfile.ZIP_DEFLATED,compresslevel=2) as new:
        for k in old.namelist():
            v=old.read(k)
            if k=='3D/Objects/object_1.model':v=v.replace(b'</resources>',obj.encode()+b'</resources>')
            if k=='3D/3dmodel.model':v=v.replace(b'</components>',comp.encode()+b'</components>')
            if k=='Metadata/model_settings.config':
                v=v.replace(b'</object>',part.encode()+b'</object>').replace(b'<metadata key="name" value="side.stl"/>',b'<metadata key="name" value="R5 Five flat diaphragms"/>')
            if k=='Metadata/project_settings.config':
                from desktop_project import register_process
                v=register_process(v)
            new.writestr(k,v)
    np.save(path.with_suffix('.npy'),R)
    print(path,m.volume,off,len(m.faces),flush=True)
for x in sys.argv[1:]:blocker(int(x))
