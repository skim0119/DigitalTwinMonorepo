from pathlib import Path
s=Path('torque.py').read_text().split('if __name__')[0]
s=s.replace('prev=0;start',"""prev=40
 q[:]=np.memmap('transient/d.bin',dtype='f',mode='r').reshape(-1,33,150,3)[270].reshape(-1,3)
 Z=q.reshape(-1,3,50,3);w=np.exp(2j*np.pi*np.arange(3)/3)[None,:,None]
 z=((Z[...,0]+1j*Z[...,1])/w).mean(1,keepdims=True)*w
 Z[...,0]=z.real;Z[...,1]=z.imag;Z[...,2]=Z[...,2].mean(1,keepdims=True)
 start""").replace('q[iz,2]+=np.random.randn(len(iz))*.001','')
exec(s)
for angs in [[40,35,30,25,20],[45,50,55,60,65,70]]:
 run(.24,30,150,3,7,'trio/a',angs)
