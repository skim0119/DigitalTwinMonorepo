from efference import *
blocks=load(Path(sys.argv[1]).resolve())
cycles=[[x for x in blocks[0] if int(x[1]/(2*np.pi))==k] for k in range(3)]
def variant(block):
    return [(t,p,r,l,np.zeros(6),a) for t,p,r,l,c,a in block]
for i,b in enumerate(cycles+blocks[1:]):
    w=fit([variant(c) for j,c in enumerate(cycles) if j!=i])
    sample=variant(b)
    n,h=run(sample,w)
    detected=0
    if i<3:
        for t in range(60,661,100):
            _,hits=run(sample[:t+7],w,t)
            detected+=any(t<=j<t+6 for j in hits)
    print(i,n,len(h),detected)
