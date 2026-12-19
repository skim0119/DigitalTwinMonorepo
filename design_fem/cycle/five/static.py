from pathlib import Path
exec(Path('five/run.py').read_text().split('name=sys.argv')[0])
u=np.zeros(nd)
with open('five/equilibrium.csv','w') as log:
 print('pressure_psi,extension_mm,max_strain_pct,max_stress_MPa',file=log)
 ps=np.r_[0:.5:.025,.5:3:.1,3:40.01:.5]
 for p0 in np.r_[ps,ps[-2::-1]]:
    for it in range(30):
        evaluate(u,p0,1)
        factor(K+hold)
        if np.linalg.norm(f)<1e-7:break
        r=f.copy();solve(r);u-=r
    else:raise RuntimeError(p0)
    print(p0,u[m.tip*2+1],out[2]*100,out[3],sep=',',file=log,flush=True)
