from pathlib import Path
s=Path('torque.py').read_text().split('if __name__')[0].replace('q[iz,2]+=np.random.randn(len(iz))*.001',"""if not prev:
   x=(rr-ri)/(ro-ri)
   q[:,2]=(.22*np.sin(np.pi*x[:,None])**2*np.cos(7*U[None,:]-6*x[:,None])).ravel()
   q[:2*m,2]=0;q[-2*m:,2]=0""")
exec(s)
run(.24,30,154,3,7,'seven/a',[20,25,30,35,40,45,50,55,60,65])
