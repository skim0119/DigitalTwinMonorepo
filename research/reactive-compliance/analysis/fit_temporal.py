"""Offline replay. Scene labels are used for scoring only, never by the neuron."""
import sys, json, csv, math
from pathlib import Path
project = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(project/'experiment'))
from temporal_gate import TemporalGate
root=project.parents[1]
data=root/'data/reactive-compliance/derived'
out=data/'temporal-lif-v1'
out.mkdir(exist_ok=True)
sources={'free':'reactive-lobes-free-20261223T041309Z','x':'reactive-lobes-sphere-20261223T043945Z','y':'reactive-lobes-moved-20261223T045148Z'}

def read(name):
    files=sorted({r['file'] for r in csv.DictReader((data/sources[name]/'summary.csv').open())})
    assert len(files)==4
    blocks=[]
    for file in files:
        rows=[]
        with (root/file).open() as f:
            for line in f:
                if '"neural": {' not in line: continue
                r=json.loads(line)
                rows.append((40*r['phase']/math.tau,r['neural']['sensory'],r['neural']['event']))
        assert rows[-1][0]>79.8
        blocks.append(rows)
    return blocks

def replay(blocks,decay,threshold):
    events=[]
    for block in blocks:
        gate=TemporalGate(decay,threshold)
        events.append([round(t,3) for t,s,_ in block if gate.step(s)])
    return events

def score(name,events):
    start={'x':5,'y':15}.get(name)
    good=[];extra=0
    for b in events:
        for i in range(2):
            hits=[t%40 for t in b if int(t//40)==i and start is not None and start<=t%40<start+10]
            if hits:good.append(hits[0]-start)
        extra+=len(b)
    return len(good),extra-len(good),round(sum(good)/max(len(good),1),3)

if __name__=='__main__':
    free,x=read('free'),read('x')
    results=[]
    for tau in (.25,.4,.6,.8,1,1.25,1.5,2,2.5,3,4,5):
        decay=round(4096*math.exp(-.05/tau))
        peak=0
        for block in free:
            gate=TemporalGate(decay,10**7)
            for _,s,_ in block:
                gate.step(s);peak=max(peak,gate.pre_reset)
        for threshold in range(1280,6657,128):
            if threshold<peak*1.10:continue
            hits,extra,offset=score('x',replay(x,decay,threshold))
            results.append((extra,-hits,offset,tau,decay,threshold,peak))
    results.sort()
    with (out/'selection.csv').open('w') as f:
        w=csv.writer(f);w.writerow(['extra','negative_hits','sector_offset_s','nominal_tau_s','decay','threshold','free_peak']);w.writerows(results)
    print(results[:5])
    _,_,_,tau,decay,threshold,peak=results[0]
    (out/'frozen.json').write_text(json.dumps(dict(decay=decay,threshold=threshold,warmup=40,lockout=120)))
    for name,blocks in [('free',free),('x',x),('y',read('y'))]:
        events=replay(blocks,decay,threshold)
        print(name,score(name,events),events)
        print('old',[[round(t,2) for t,_,e in b if e] for b in blocks])
