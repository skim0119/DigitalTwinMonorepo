from pathlib import Path
import zipfile,hashlib
root=Path.cwd()
assert root.name=='cycle' and (root/'out').exists()
owned=[]
with zipfile.ZipFile('out/SpiRob-R3-records.zip') as z:
 assert z.testzip() is None
 for n in ['fine','baseline','slow','lower','holds']:
    assert z.read(n+'/states.csv')==Path(n,'states.csv').read_bytes()
    assert len(z.read(n+'/fields.npz'))>1000
    owned.extend([Path(n,'u.f32'),Path(n,'slice.f32')])
 assert z.read('slicing/SpiRob-R3-Fusion.step')==Path('../fusion16/SpiRob-R3-Fusion.step').read_bytes()
assert Path('out/SpiRob-R3-QIDI-review.3mf').read_bytes()==Path('slices/side-b94/block.3mf').read_bytes()
assert Path('out/SpiRob-R3-cycle.mp4').stat().st_size>10000000
for folder in ['side-all','side-tree','side-bed','side-none','side-b94','side-b85','tip-all','tip-tree','tip-bed','tip-none','tilt-all','tilt-tree','tilt-bed','tilt-none']:
 for item in ['samples.bin','tool.bin','unbacked.bin','plate_1.gcode']:
    owned.append(Path('slices',folder,item))
for stl in ['side','tilt','tip','arm']:owned.append(Path('slices',stl+'.stl'))
assert all(p.resolve().is_relative_to(root) and not p.is_symlink() for p in owned)
files=[p for p in owned if p.is_file()]
print('Generated intermediate solver and toolpath files',len(files),'GB',sum(p.stat().st_size for p in files)/1.e9)
import sys
if sys.argv[1:]==['--clear']:
 for p in files:p.unlink()
