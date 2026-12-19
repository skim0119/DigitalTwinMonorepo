s=open('animate.py').read()
s=s[:s.index(" text(50,652")].replace("['basefine','balancedfine','widefine']","['bellfine','guarded','extra']").replace("['R2 baseline','Thicker fold','High stroke']","['Bellows  /  10','Cones  /  10','Cones  /  14']").replace("idx=outline(bd)","idx=outline(bd)\n tab=np.vstack([np.zeros(6),tab]);U=np.concatenate([U[:1]*0,U])").replace("SpiRob-40psi","Deformation").replace("np.linspace(0,40,120),np.full(42,40),np.linspace(40,0,120),np.zeros(10)","np.linspace(0,10,72),np.full(16,10),np.full(20,15),np.linspace(15,40,132),np.full(50,40)").replace('x0=238;scale=3.86','x0=244;scale=3.33').replace('268.29943]:','268.29943,335.374]:').replace("if x<268 else 'Rest tip'","if x<268 else ('Rest tip' if x<300 else '+25%')").replace('Pressure-controlled, quasi-static sweep','Interpolated equilibria, with a cut from 10 to 15 psi').replace('text(45,y+35', 'text(45,y+35').replace('  tx=x0','  text(45,y+61,f"Peak strain {val[5]:.1f}%",17)\n  tx=x0')
s+="""
 for j,(label,col,tab,X,U) in enumerate(cases):
  x0=60+470*j
  text(x0,645,label+'   •   L1 section',21,col)
  area=(X[:,1]>=41.4)&(X[:,1]<=60.4)
  start=np.argmin(abs(X[:,1]-42.39))
  for z in [X,X+(1-f)*U[i]+f*U[i+1]]:
   for seg in np.split(np.where(area)[0],np.flatnonzero(np.diff(np.where(area)[0])>1)+1):
    if len(seg)>1:line(np.c_[x0+30+10.6*(z[seg,1]-z[start,1]+1),844-z[seg,0]*10.6],col if z is not X else '#bbc5ce',3)
 text(50,878,'Gray = unloaded. Pressure steps are illustrative. The simulation does not resolve snap speed, impact or material failure.',19)
 im=im.resize((1440,900),Image.Resampling.LANCZOS)
 if k==260:im.save('side-by-side.png');im.resize((720,450)).save('preview.png')
 proc.stdin.write(im.tobytes())
proc.stdin.close()
assert proc.wait()==0
"""
open('movie.py','w').write(s)
