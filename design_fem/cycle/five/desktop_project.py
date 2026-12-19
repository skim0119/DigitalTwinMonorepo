"""Preserve the process changes the QIDI Studio desktop loader reads."""
from pathlib import Path
import json,zipfile,hashlib
keys = dict(enable_support="1",support_type="tree(auto)",support_on_build_plate_only="1",
            wall_loops="3",wall_generator="arachne",sparse_infill_density="100%",
            sparse_infill_pattern="alignedrectilinear",enable_arc_fitting="0",brim_type="no_brim",
            support_threshold_angle="25",support_top_z_distance="0.16")
def register_process(v):
    c=json.loads(v)
    assert all(c.get(k)==v for k,v in keys.items())
    assert c['print_settings_id']=='0.16mm Optimal @Q1 Pro'
    c['different_settings_to_system'][0]=';'.join(sorted(set(keys)|set(filter(None,c['different_settings_to_system'][0].split(';')))))
    return (json.dumps(c,indent=4,ensure_ascii=False)+'\n').encode()
def write_project(src,dst):
    key='Metadata/project_settings.config'
    with zipfile.ZipFile(src) as a, zipfile.ZipFile(dst,'w',zipfile.ZIP_DEFLATED,compresslevel=2) as b:
        for name in a.namelist():
            v=a.read(name)
            if name==key:v=register_process(v)
            b.writestr(name,v)
    with zipfile.ZipFile(src) as a,zipfile.ZipFile(dst) as b:
        assert a.namelist()==b.namelist()
        assert b.testzip() is None
        assert not any(n.endswith('.gcode') for n in b.namelist())
        for n in a.namelist():
            if n==key:
                s,t=json.loads(a.read(n)),json.loads(b.read(n))
                assert t.pop('different_settings_to_system')[0].split(';')==sorted(keys)
                s.pop('different_settings_to_system')
                assert s==t
            else:
                assert a.getinfo(n).CRC==b.getinfo(n).CRC
    print(dst,hashlib.sha256(dst.read_bytes()).hexdigest())
if __name__=='__main__':
    write_project(Path('slices/side-b94/block.3mf'),Path('out/SpiRob-R3-QIDI-Supports.3mf'))
