from pathlib import Path
exec(Path('r5/run.py').read_text().split('name=sys.argv')[0])
u=np.zeros(nd)
with open(sys.argv[1]+'.csv','w') as log:
 print('pressure_psi,extension_mm,max_strain_pct,max_stress_MPa',file=log)
 ps=np.r_[0:1.5:.01,1.5:4:.05,4:40.01:.5]
 for p0 in ps[ps<=20]:
    for it in range(30):
        evaluate(u,p0,1)
        factor(K+hold)
        if np.linalg.norm(f)<1e-7:break
        r=f.copy();solve(r);u-=r
    else:raise RuntimeError(p0)
    evaluate(u,p0,0)
    if p0 in [0,5,10,15,20]:np.save(sys.argv[1]+str(int(p0)),u)
    print(p0,u[m.tip*2+1],out[2]*100,out[3],sep=',',file=log,flush=True)
