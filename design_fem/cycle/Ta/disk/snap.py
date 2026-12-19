src=open('films.py').read()
exec(src[:src.index('def fields')])
exec('def fields(Q):\n'+src[src.index(' def ev(i,j)'):src.index('def frame(')])
prep(True)
name=sys.argv[1] if len(sys.argv)>1 else 'd'
D=np.loadtxt('transient/'+name+'.csv',delimiter=',',skiprows=1)
Q=np.fromfile('transient/'+name+'.bin',dtype='f').reshape(-1,33,150,3)
tone=np.ascontiguousarray(mpl.colormaps['RdBu_r'](np.linspace(0,1,1024))[:,:3]*255)
p0=fields(Q[0])[0][track,:,2]
def frame(j):
 global draw
 data,vm=fields(Q[j])
 height=data.copy();height[:,:,3]=.5+data[:,:,2]/1.6
 t,theta,tr=D[j,:3]
 im=np.full((H*S,W*S,3),255,dtype='uint8')
 for x,y,size,el,azim,mag,g,field,colors in [(496,403,40.6,24,13,2.5,.70,data,cmap),(1231,391,18.4,90,0,1,-1,height,tone)]:
  view.render(W*S,H*S,*ptr(im),len(rr),len(tt),*ptr(field,colors),*map(ct.c_double,[np.deg2rad(el),np.deg2rad(azim),size*S,x*S,y*S,mag,np.deg2rad(theta),g]))
 canvas=Image.fromarray(im);draw=ImageDraw.Draw(canvas)
 txt(50,48,'SpiRob    /    Wrinkle transition',36,ink,True)
 txt(51,96,'0.24 mm annulus    •    Fixed rim    •    No pressure    •    Transient shell FEM',21,gray)
 txt(1450,47,f'{t:.3f} ms     /     {theta:.2f}°     /     {tr:.2f} N·mm',28,ink,True,'rm')
 stage='Rotating hub' if t<.8 else 'Hub held at 40°'
 txt(1450,96,stage,22,orange if t>=.8 else teal,True,'rm')
 line([(50,125),(1450,125)])
 txt(495,162,'Midsurface stress   ·   30 × 150 mesh   ·   Height ×2.5',21,ink,True,'mm')
 txt(1231,162,'Height   ·   Top view',21,ink,True,'mm')
 line([(987,147),(987,681)])
 txt(50,633,'von Mises (MPa)',20,ink,True)
 for col,x,y,w in [(cmap,270,625,655),(tone,1050,625,360)]:
  grad=np.repeat(col[np.linspace(0,1023,w*S).astype(int)][None,:,:].astype('uint8'),14*S,0)
  canvas.paste(Image.fromarray(grad),(x*S,y*S))
 for a in [0,1,3,6,10,14,18]:txt(270+655*np.sqrt(a/18),660,str(a),17,gray,a='mm')
 for a in [-.8,0,.8]:txt(1230+225*a,660,f'{a:g} mm',17,gray,a='mm')
 line([(50,697),(1450,697)])
 txt(53,729,'Wrinkle profile   /   4.8 mm material radius',20,ink,True)
 txt(808,729,'Hub torque (N·mm)',20,ink,True)
 z=data[track,:,2];x=np.rad2deg(tt)
 px,py=plot(105,768,610,126,0,360,-1,1,[0,90,180,270,360],[-1,-.5,0,.5,1],x,p0,'#b1bdc6')
 line(zip(px(x),py(z)),blue,3)
 txt(407,941,'Angle (°)      •      Gray = starting profile',17,gray,a='mm')
 px,py=plot(861,768,562,126,0,2.4,74,82,[0,.4,.8,1.2,1.6,2,2.4],[74,76,78,80,82],D[:,0],D[:,2],'#c3cfd6')
 line(zip(px(D[:j+1,0]),py(D[:j+1,2])),orange,3);dot(px(t),py(tr),orange,6)
 txt(1145,941,'Simulated time (ms)',17,gray,a='mm')
 txt(750,977,'Slow motion    •    Fixed camera    •    Assumed TPU and damping    •    Mesh-sensitive folds    •    No contact model',17,gray,a='mm')
 return canvas.resize((W,H),Image.Resampling.LANCZOS)
if __name__=='__main__':
 if len(sys.argv)>2:
  frame(int(sys.argv[2])).resize((900,600)).save('sn.png');sys.exit()
 out='transient/transition-'+name+'.mp4'
 proc=subprocess.Popen(['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1500x1000','-r','30','-i','-','-c:v','libx264','-crf','15','-pix_fmt','yuv420p','-movflags','+faststart','-threads','4',out],stdin=subprocess.PIPE)
 assert len(D)==len(Q)
 seq=np.r_[np.arange(0,300,4),np.arange(300,570),np.arange(570,len(D),2)] if name=='d' else np.arange(len(D))
 for j in seq:
  image=frame(j)
  if j in (0,365,390,425,490,len(D)-1):image.save('transient/'+name+str(j)+'.png')
  proc.stdin.write(image.tobytes())
 for j in range(28):proc.stdin.write(image.tobytes())
 proc.stdin.close();assert proc.wait()==0
