import three,sweep,sys
j=int(sys.argv[1]);m=three if j==3 else sweep
m.param=(40,3.3,2.95,.65) if j==3 else (20,3.3,2.5,.65)
m.detail=True
m.steps=list(range(0,21))
s=m.s.split('if __name__')[0].replace(' for psi in loads:', ' for deg in loads:\n  prescribed=np.deg2rad(deg);psi=0.').replace('np.degrees(last[1]/25)','deg')
exec(s,m.__dict__)
m.run(str(m.Path('trio/pure%d'%j).resolve()),0,'P',24,120,h=.32,free=False,verify=False)
