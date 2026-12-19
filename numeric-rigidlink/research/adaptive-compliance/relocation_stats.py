"""Summarize paired outcomes by layout."""

import numpy as np

d = np.genfromtxt(
    "relocation.csv", delimiter=",", names=True, dtype=None, encoding="utf8"
)


def get(task, mode, key="impulse"):
    return d[key][(d["task"] == task) & (d["mode"] == mode)].reshape(64, -1)


if __name__ == "__main__":
    for task in ["move", "three"]:
        for m in ["passive", "fixed", "original", "forget"]:
            y = get(task, m)
            print(task, m, y.mean(0).round(4))
            print(
                "final peak xy radius turns(min) variation, improved",
                *[
                    round(get(task, m, k)[:, -1].mean(), 3)
                    for k in ["peak", "xy", "radius"]
                ],
                get(task, m, "turns").min(),
                round(get(task, m, "variation")[:, -1].mean()),
                sum(y[:, -1] < y[:, 6 if task == "move" else 0]),
            )
            if task == "move" and m in ("original", "forget"):
                for key in ["weight_gap", "tip_gap"]:
                    a = get(task, m, key)
                    print(key, a.mean(0).round(3), "exact", sum(a[:, -1] == 0))
            if task == "three":
                print(
                    [round(get(task, m, k)[:, -1].mean(), 4) for k in "ABC"],
                    get(task, m, "max_contacts").max(),
                )
        y = get(task, "forget")
        print("demo", y[0].round(4), "vs passive", get(task, "passive")[0].round(3))
        print("below fixed", sum(y[:, -1] < get(task, "fixed")[:, -1]))

pairs=np.genfromtxt('cluster.csv',delimiter=',',names=True,dtype=None,encoding='utf8')
def pair(mode,key='impulse'):
    return pairs[key][pairs['mode']==mode].reshape(64,10)
if __name__=='__main__':
    for m in ['passive','fixed','original','forget']:
        print('pair',m,pair(m).mean(0),pair(m,'joint_steps')[:,-1].mean())
    for task in ['move','three','pair']:
        read=pair if task=='pair' else lambda m,k='impulse':get(task,m,k)
        last=read('forget')[:,-1]
        a=read('forget')[:,6 if task=='move' else 0:]
        print(task,'strict',sum((np.diff(a,axis=1)<0).all(1)), 'worse',np.flatnonzero(last>a[:,0]))
        for m in ['passive','fixed','original']:
            y=read(m)[:,-1]
            print(m, 'reduction',100*(1-last.mean()/y.mean()),'wins',sum(last<y))
