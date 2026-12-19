"""Export final stress and strain maps after an axial P2 FEM run."""
import argparse
from atlas import Map,Meridian,O,np,Path,plt
def export(filename,title='SpiRob  /  Final pressure state',step=-1,pressure_limit=40.0):
    path=Path(filename)
    a=np.load(path)
    if step==-1:
        good=np.where(a['P']<=pressure_limit+1e-6)[0]
        if len(good)==0:raise ValueError('No saved frame within requested pressure range')
        step=good[-1]
    psi=a['P'][step]
    X=a['X'];t=a['t'];u=a['U'][step]
    M=Meridian(X,t)
    name='final-'+path.stem
    expected=100*a['S'][step] if 'S' in a and a['S'][step].shape==(len(t),) else None
    M.straight(u,name,'Pressure',title,f'{psi:.3f} psi   /   pressure only','Nonlinear axial FEM',
               expected=expected,full=abs(np.ptp(X[:,1])-268.29943)<.01,
               comment='Saved pressure equilibrium. The field uses the original quadratic element ordering.')
    a=Map(name);f=a.page()
    for ext in ['pdf','png']:f.savefig(name+'.'+ext,dpi=195)
    plt.close(f)
    return O/(name+'.npz')
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source');p.add_argument('--step',type=int,default=-1);p.add_argument('--title',default='SpiRob  /  Final pressure state')
    p.add_argument('--ceiling',type=float,default=40.)
    args=p.parse_args()
    print(export(args.source,args.title,args.step,args.ceiling))
