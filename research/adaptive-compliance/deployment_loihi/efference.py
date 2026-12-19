"""Efference copy for spirob_dual_add_v1. CPU predictor, Loihi sensory neurons."""
import numpy as np
import json, sys
from pathlib import Path

class Copy:
    def __init__(self, weights=None):
        self.weights=weights
        self.history=[]

    def predict(self,phase,cmd):
        # cmd is the already issued command, not the next controller target.
        c=np.asarray(cmd)*9.80665
        past=self.history
        v=np.zeros(6)
        features=[np.ones(1),c]
        for lag in (1,4,10):
            u,r=past[-lag] if len(past)>=lag else (c,v)
            features.extend((c-u,r))
        h=phase*np.arange(1,4)
        self.x=np.concatenate(features+[np.cos(h),np.sin(h)])
        if self.weights is None:
            return v
        return np.clip(self.x@self.weights,-1.,1.)

    def update(self,cmd,residual):
        self.history=(self.history+[(np.array(cmd)*9.80665,np.array(residual))])[-10:]

def fit(block):
    X,Y=[],[]
    for cycle in block:
        model=Copy()
        for t,p,r,l,c,a in cycle:
            model.predict(p,c)
            X.append(model.x)
            Y.append(r)
            model.update(c,r)
    x=np.array(X)
    return np.linalg.solve(x.T@x+np.eye(x.shape[1]),x.T@Y)

class Sensor:
    def __init__(self,weights=None):
        self.model=Copy(weights)
        self.v=np.zeros(6,int)
        self.d=self.v.copy()
        self.last=self.v-100
        self.until=self.hit=-np.inf
        self.loads=[]
        self.i=0

    def tick(self,t,p,r,l,c,step=None):
        error=r-self.model.predict(p,c)
        q=np.clip(np.rint(100*abs(error)).astype(int)-28,0,32)
        q*=self.i-self.last>4
        self.d=3*self.d//4+32*q
        self.v=self.v//8+144*q+self.d
        bits=self.v>2048
        self.v[bits]=0
        if step is not None:
            hw=step(q.tolist())
            if hw is None or list(hw)!=bits.astype(int).tolist():
                raise RuntimeError(('chip disagreement',self.i,hw,bits))
            bits=np.array(hw,bool)
        self.last[bits]=self.i
        self.loads=(self.loads+[sum(l)])[-11:]
        if self.loads[-1]-self.loads[0]>=1:
            self.until=t+2.5
        hit=bool(bits.any() and sum(self.i-self.last<2)>=2 and t<=self.until and t-self.hit>=6)
        if hit:
            self.hit=t
        self.model.update(c,r)
        self.i+=1
        return bits,hit

def run(data,w=None,inject=None,step=None):
    net=Sensor(w)
    events=[]
    spikes=0
    for i,(t,p,r,l,c,a) in enumerate(data):
        if inject is not None and inject<=i<inject+6:
            pulse=np.array([.65,.65,0,0,0,0])
            r=r+pulse
            l=l+pulse
        bits,hit=net.tick(t,p,r,l,c,step)
        if w is None and inject is None and (bits.tolist()!=a['sensory'] or hit!=a['event']):
            raise AssertionError(i)
        spikes+=int(bits.sum())
        if hit:
            events.append(i)
    return spikes,events

def load(root):
    from circuit import rows, TAU
    return [rows(root.parent/x.split(':')[1]) for x in (root/'blocks.txt').read_text().split()]

def study(root):
    blocks=load(root)
    clear=blocks[0]
    cycles=[[x for x in clear if int(x[1]/(2*np.pi))==k] for k in range(3)]
    w=fit(cycles)
    np.save('copy.npy',w)
    for b in blocks:
        run(b)
    report=[]
    for j,data in enumerate(cycles+blocks[1:]):
        weights=fit(cycles[:j]+cycles[j+1:]) if j<3 else w
        row=[]
        for m in [None,weights]:
            n,h=run(data,m)
            result=dict(spikes=n,events=[round(float(np.degrees(data[i][1])),1) for i in h])
            if j<3:
                detected=0
                for i in range(60,661,100):
                    _,ev=run(data[:i+7],m,i)
                    detected+=any(i<=k<i+6 for k in ev)
                result['pulse_hits_of_7']=detected
            row.append(result)
        report.append(row)
        print(j,row,flush=True)
    Path('comparison.json').write_text(json.dumps(report,indent=2))

if __name__=='__main__':
    study(Path(sys.argv[1]).resolve())
