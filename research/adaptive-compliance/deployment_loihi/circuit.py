"""Read-only sensory ablation. No connection to the server or motors."""
import sys
import json
from pathlib import Path
import numpy as np

TAU = 2*np.pi
GRID = np.arange(120)*TAU/120


class Circuit:
    """Phase prediction, integer dendrite/soma, local inhibition and phase credit."""
    def __init__(self, template):
        self.template = template
        self.d = np.zeros(6, dtype=int)
        self.v = self.d.copy()
        self.last = self.d - 100
        self.hit = self.until = -np.inf
        self.loads = []
        self.weights = np.zeros((120, 6))
        self.previous = -1

    def step(self, i, t, phase, residual, load, cmd):
        cell = int(phase*120/TAU)
        if cell < self.previous:
            raise ValueError("Expected unwrapped phase")
        if cell != self.previous:
            self.learned = self.weights[cell%120].copy()
            self.weights[cell%120] *= .8
            self.previous = cell
        expected = np.array([np.interp(phase%TAU, GRID, col, period=TAU)
                             for col in self.template.T])
        q = np.clip(np.rint(100*abs(residual-expected)).astype(int)-28, 0, 32)
        q *= i-self.last > 4
        self.d = 3*self.d//4 + 32*q
        self.v = self.v//8 + 144*q + self.d
        spikes = self.v > 2048
        self.v[spikes] = 0
        self.last[spikes] = i
        self.loads = (self.loads+[sum(load)])[-11:]
        if self.loads[-1]-self.loads[0] >= 1:
            self.until = t + 2.5
        event = bool(spikes.any() and sum(i-self.last < 2) >= 2
                     and t <= self.until and t-self.hit >= 6)
        if event:
            self.hit = t
            active = np.maximum(cmd-.1, 0)
            active /= max(.15, active.max())
            for j in range(min(6, cell)+1):
                k = (cell-j)%120
                self.weights[k] = np.minimum(120, self.weights[k]+48*np.exp(-j/3)*active)
        return spikes, event, self.learned*.018/120


def rows(folder):
    p, = folder.glob('adaptive-*.jsonl')
    last = np.full(6,.1)
    out = []
    with p.open() as stream:
        for x in map(json.loads,stream):
            if x.get('neural'):
                a = x['neural']
                out.append((x['t'], x['phase'], np.array(a['residual_N']),
                            np.array(x['load'])*9.80665, last, a))
            if x['kind']=='sample':
                last = np.array(x['command'])
    return out


def profile(data, cycles):
    phases = [x[1] for x in data]
    residual = np.array([x[2] for x in data])
    return np.mean([np.array([np.interp(GRID+k*TAU, phases, y)
                              for y in residual.T]).T for k in cycles], axis=0)


def replay(data, template, cycle, check=False):
    net = Circuit(template)
    count = 0
    hits = []
    for i,(t,p,r,l,c,a) in enumerate(data):
        bits,event,relief = net.step(i,t,p,r,l,c)
        if check and (bits.tolist()!=a['sensory'] or event!=a['event']):
            raise AssertionError(('reference mismatch',i))
        if int(p/TAU)==cycle:
            count += int(bits.sum())
            if event:
                hits.append(round(float(np.degrees(p)%360),1))
    return [count,hits]


def study(root):
    clear = None
    for item in (root/'blocks.txt').read_text().split():
        start,folder = item.split(':')
        data = rows(root.parent/folder)
        if start=='1':
            clear = data
        n = int(data[-1][1]/TAU)
        for k in range(n):
            train = [j for j in range(3) if start!='1' or j!=k]
            template = profile(clear, train)
            print(int(start)+k, replay(data, np.zeros_like(template), k, True),
                  replay(data, template, k))


def test():
    net = Circuit(np.zeros((120,6)))
    for i in range(241):
        q = np.array([1.,1.,0,0,0,0]) if i==30 else np.zeros(6)
        s,event,request = net.step(i,i/3,(i+.01)*TAU/120,q,q,np.full(6,.4))
        assert event == (i==30)
        if i<120:
            assert not request.any()
        if i==150:
            assert 0 < request.max() <= .018
    print('Synthetic spike, one-cycle memory and bound checks passed')


if __name__=='__main__':
    if len(sys.argv)==1:
        test()
    else:
        study(Path(sys.argv[1]))
