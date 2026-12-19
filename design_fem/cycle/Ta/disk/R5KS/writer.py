from pathlib import Path
s=Path('KC3/trace.cpp').read_text().replace('X=701,Y=1341,Z=410','X=761,Y=1441,Z=465').replace('350','380').replace('670','720').replace('+351','+381').replace('+671','+721')
s=s[:s.index(' // Temporary')]+''' for(int i=350;i<=410;i++)for(int j=213;j<252;j++)for(int k=1392;k<=1412;k++){
 double v=j*.08+.16-18.966575,y=(k-720)*.05-25.3;
 double h=.999009776*v-.044491205*y,z=-.999009776*y-.044491205*v;
 if(hypot((i-380)*.05,h)<1.16 && abs(z+8.72)<.055)b[B*j+i*Y+k]|=1;
 }
 int start=B*231+380*Y+720+int((25.30-7)*20),q[6]={-1,1,-Y,Y,-B,B};
'''+s[s.index(' if(b[start]'):]
Path('R5KS/trace.cpp').write_text(s)
s=Path('KC3/check.py').read_text().replace('KC3','R5KS').replace('410,701,1341','465,761,1441')
s=s[:s.index(' x=np.arange')]+''' x=np.arange(-380,381)*.05;y=np.arange(465)*.08+.16-18.966575;z=25.3-np.arange(-720,721)*.05
 c=np.cos(np.radians(2.55));s=np.sin(np.radians(2.55))
 print(k,f,'leak status',status,'support inside',np.count_nonzero(b==6),flush=True)
 q=np.arange(-8.58,50.1,.025);core=b[np.rint((18.966575-s*q-.16)/.08).astype(int),380,np.rint((25.3-c*q)*20+720).astype(int)]
 print('axis obstruction excluding test plug',np.round(q[core!=4][:10],3),'three chambers',[core[np.argmin(abs(q-h))] for h in [7,27,47]],flush=True)
 if f!=1:return
 def xyz(i):
  v=a[:,4]-a[:,5]/2-18.966575; u=25.3-a[:,i+1]
  return np.c_[a[:,i],c*v+s*u,c*u-s*v]
 p=xyz(0);q=xyz(2)
 for g in np.arange(6)*np.pi/3:
  b0=np.array([15*np.cos(g),15*np.sin(g),0])
  w=np.array([-np.cos(g)/27,-np.sin(g)/27,1]);w=w/np.linalg.norm(w)
  x0=p-b0;u=q-p
  x0=x0-(x0@w)[:,None]*w;u=u-(u@w)[:,None]*w
  t=np.clip(-(u*x0).sum(1)/np.maximum((u*u).sum(1),1e-12),0,1)
  dist=np.linalg.norm(x0+t[:,None]*u,axis=1)-np.hypot(a[:,6]/2,a[:,5]/2)
  print('guide',round(np.degrees(g)),'diameter model / supports',*[round(2*dist[a[:,7]==j].min(),4) for j in [0,1]],flush=True)
 np.savez_compressed(D/f'{k}-section.npz',ax=b[:,380],side=b[222],cut=b[:,:,np.argmin(abs(z-9.5))],x=x,y=y,z=z)
'''+s[s.index(' islands=[]'):]
s=s.replace('range(1,404)','range(1,465)')
Path('R5KS/check.py').write_text(s)
