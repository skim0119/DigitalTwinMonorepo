import csv,numpy as np
from pathlib import Path
from fields import invariants,mu,la
I=np.eye(3)
R=np.array([[.8,-.6,0],[.6,.8,0],[0,0,1]])
assert np.max(np.abs(invariants(R[None,None])))<1.e-10
A=np.diag([1.25,1/np.sqrt(1.25),1/np.sqrt(1.25)])
assert np.allclose(invariants((R@A)[None,None])[0,:2],[25,mu*(1.25**2-.8)])
assert np.allclose(invariants((I*1.05)[None,None])[0,1],0,atol=1e-10)
assert np.allclose(invariants((R@A)[None,None]),invariants(A[None,None]))
rows=list(csv.DictReader(open('peaks.csv')))
assert len(rows)==len(list(Path('states').glob('*.npz')))
counts=0
for row in rows:
    a=np.load('states/'+row['case']+'.npz')
    t=a['t']; V=a['V'];Y=a['Y'];counts+=int(a['expected_checked'])
    assert t.min()>=0 and t.max()<Y.shape[1]
    assert np.isfinite(Y).all() and np.isfinite(V).all() and V.shape==(2,len(t),4)
    assert V[:,:,1].min()>=0
    assert np.isclose(V[:,:,0].max(),float(row['principal_strain_pct']))
    assert np.isclose(V[:,:,1].max(),float(row['von_Mises_MPa']))
print(len(rows),'sheets checked against numeric data,',counts,'fields checked against saved element strains during export')
print('Constitutive checks passed for rigid rotation, left frame rotation, isochoric uniaxial stretch and hydrostatic dilation.')
