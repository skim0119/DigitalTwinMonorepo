import numpy as np, sys, json,subprocess,trimesh as tm,time
from pathlib import Path
base=Path.home()/'Library/Application Support/QIDIStudio/system/Q Series'
q='/Applications/QIDIStudio.app/Contents/MacOS/QIDIStudio'
sd=Path('slices').resolve()
def preset(k,n):
    allp={}
    for f in (base/k).glob('*.json'):
        d=json.load(open(f))
        allp[d.get('name',f.stem)]=d
    def read(n):
        d=allp[n].copy()
        if 'inherits' in d:d=read(d.pop('inherits'))|d
        return d
    return read(n)
def poses(name):
    t=tm.transformations.rotation_matrix
    deg,az,roll={'side':(92.518,-45,0),'tilt':(35,0,0),'tip':(145,0,0),'mid':(60,0,0),'steep':(40,0,0),'steeptip':(140,0,0),'side30':(92.518,-45,30),'tilt30':(35,0,30),'tip30':(145,0,30)}[name]
    return t(np.radians(az),[0,0,1])@t(np.radians(deg),[0,1,0])@t(np.deg2rad(-90),[0,1,0])@t(-np.pi/2,[0,0,1])@t(np.radians(roll),[0,1,0])
def mesh(name):
    f=sd/(name+'.stl')
    if not f.exists():
        m=tm.load(sd/'arm.stl',process=False)
        R=poses(name)
        m.apply_transform(R)
        off=np.r_[np.array([122.5,120.])-m.bounds.mean(0)[:2],-m.bounds[0,2]]
        R[:3,3]=off
        np.save(sd/(name+'.npy'),R)
        m.apply_translation(off)
        print(name,'bounds',m.bounds,'axis',R[:3,1],flush=True)
        assert m.extents[2]<240 and max(m.extents[:2])<240
        m.export(f)
    return f
def sliceit(case):
    name,mode=case.split('-')
    folder=sd/case;folder.mkdir(exist_ok=True)
    machine=preset('machine','Q1 Pro 0.4 nozzle')
    filament=preset('filament','Generic TPU 95A @Qidi Q1 Pro 0.4 nozzle')
    process=preset('process','0.16mm Optimal @Q1 Pro')
    process.update(enable_support=str(int(mode!='none')),support_on_build_plate_only=str(int(mode in ['bed','tree','wide'])),support_type='tree(auto)' if mode=='tree' else 'normal(auto)',wall_loops='3',wall_generator='arachne',sparse_infill_density='100%',sparse_infill_pattern='alignedrectilinear',enable_arc_fitting='0',brim_type='no_brim')
    if mode=='wide':process['support_threshold_angle']='40'
    for k,v in [('machine',machine),('filament',filament),('process',process)]:
        json.dump(v,open(folder/(k+'.json'),'w'))
    f=mesh(name)
    args=[q,'--load-settings','machine.json;process.json','--load-filaments','filament.json','--orient','0','--arrange','0','--slice','0','--outputdir',str(folder),str(f)]
    with open(folder/'run.log','w') as log:
        r=subprocess.run(args,cwd=folder,stdout=log,stderr=subprocess.STDOUT)
    print(case,r.returncode,'result',(folder/'plate_1.gcode').exists(),flush=True)
    if r.returncode: print((folder/'run.log').read_text()[-1050:],flush=True)
if __name__=='__main__':
 for case in sys.argv[1:]:sliceit(case)
