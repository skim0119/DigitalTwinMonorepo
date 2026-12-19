import zipfile as z,json
from pathlib import Path
with z.ZipFile('R4-Five.3mf') as a,z.ZipFile('R4-Five-no-timelapse.3mf','w',z.ZIP_DEFLATED) as b:
 for n in a.namelist():
    v=a.read(n)
    if n=='Metadata/project_settings.config':
        c=json.loads(v)
        assert c['layer_change_gcode'].strip().startswith('{if timelapse_type') and c['layer_change_gcode'].strip().endswith('{endif}\nG92 E0')
        c['layer_change_gcode']='G92 E0'
        c['different_settings_to_system'][-1]='layer_change_gcode'
        v=json.dumps(c,indent=4).encode()
    b.writestr(n,v)
