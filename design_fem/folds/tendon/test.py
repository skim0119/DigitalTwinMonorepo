from contact import *
m=Arm(23.445707);q=None
for T in [.1,.12,.16,.18,.2,.22,.24,.26,.28,.3,.32,.34,.36,.38,.4,.42,.44,.46,.48,.50,.55,.6,.65,.7,.75,.8,.9,1,1.2,1.5,2,2.5,3,4]:
 q,Q,c=m.solve(kg*np.r_[T,np.full(5,.1)],q)
 lens,G,z=m.route(q);pos=m.paths(q)
 assert np.max(abs(lens-np.linalg.norm(np.diff(pos,axis=1),axis=2).sum(axis=1)))<1e-5
 print(T,'deg',round(np.rad2deg(q[:m.N].sum())),'xy',m.shape(q)[-1].round(1),'s',c,'stops',sum(z[:,0]<.001),'pull',round(lens[0]-m.straight,2),flush=True)
