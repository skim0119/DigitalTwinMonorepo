from data import *
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt,subprocess
ink='#162e47';teal='#007e79';gold='#c26b0b';red='#ae2943';grey='#526678'
colors=[teal,'#5465b3','#cb6922','#ac4079','#63902a','#488fac']
mpl.rcParams.update({'font.family':'Times New Roman','font.size':15,'xtick.direction':'in','ytick.direction':'in','xtick.top':True,'ytick.right':True,'text.color':ink,'axes.edgecolor':ink,'axes.labelcolor':ink,'xtick.color':ink,'ytick.color':ink,'pdf.fonttype':42})
def axis(rect,title,x,y):
 a=f.add_axes(rect);a.set(xlim=x,ylim=y);a.set_title(title,loc='left',weight='bold',pad=11);a.grid(color='#e7edf2');a.set_axisbelow(True);return a
if __name__=='__main__':
 p=subprocess.Popen('ffmpeg -loglevel error -y -f rawvideo -pix_fmt rgba -s 1600x900 -r 24 -i - -c:v libx264 -preset veryfast -crf 17 -pix_fmt yuv420p -movflags +faststart SpiRob-15-laps.mp4'.split(),stdin=subprocess.PIPE)
 total=events=0; W=np.zeros((6,120))
 for k,b in enumerate(blocks):
  f=plt.figure(figsize=(16,9),dpi=100,facecolor='#f6f9fb')
  f.text(.04,.925,'SpiRob   /   Adaptive compliance on Loihi 1',size=26,weight='bold')
  f.text(.96,.93,'BLOCK   %d / 5      •      10× speed'%(k+1),ha='right',weight='bold',color=grey)
  A=axis([.052,.318,.28,.498],'Top view   /   Y (mm)',(-75,75),(-75,75));A.set_xlabel('X (mm)');A.axhline(0,color=grey,lw=.9);A.axvline(0,color=grey,lw=.9)
  tmask=b['t']<40;A.plot(*b['ref'][tmask].T,'--',color=gold,lw=1,alpha=.7);A.plot(0,0,'+',color=ink,ms=12)
  B=axis([.38,.318,.106,.498],'Side   /   Z (mm)',(-75,75),(-330,65));B.set_xlabel('X (mm)')
  t=b['t'];end=t[-1]
  C=axis([.55,.625,.41,.209],'Tension (N)',(0,126),(0,8.5))
  D=axis([.55,.433,.41,.108],'Movement CPG   /   neuron',(0,126),(-4,123))
  E=axis([.55,.236,.41,.104],'Loihi sensory spikes   /   channel',(0,126),(.45,6.55));E.set_yticks([1,3,6]);E.set_xlabel('Block time (s)    ·    Dotted lines mark lap crossings')
  for j,c in enumerate(colors):f.text(.745+j*.037,.85,'T%d'%(j+1),color=c,weight='bold')
  for a in C,D,E:
   for g in b['gates']:a.axvline(g,color='#9baebb',ls=':',lw=1)
  f.text(.052,.217,'Tracked tip',color=teal,weight='bold');f.text(.145,.217,'Target',color=gold,weight='bold');f.text(.21,.217,'Lines connect measured markers',color=grey)
  f.text(.052,.163,'Latest applied weights   /   120 phase cells × 6 tendons',weight='bold')
  M=f.add_axes([.052,.058,.434,.088]);M.set_yticks([0,5],labels=['T1','T6']);M.set_xticks([])
  heat=M.imshow(W,cmap='YlGnBu',vmin=0,vmax=45,aspect='auto',interpolation='nearest',animated=True)
  f.text(.052,.021,'0',color=grey);f.text(.452,.021,'45',color=ink)
  bar=f.add_axes([.077,.024,.36,.012]);bar.imshow(np.arange(46)[None,:],cmap='YlGnBu',aspect='auto');bar.axis('off')
  wi=0
  f.text(.55,.023,'Obstacle position was not recorded. Only validated laps are shown.',size=14,color=grey)
  arts=[heat]
  def line(a,c,**kw):
   l,=a.plot([],[],color=c,**kw);arts.append(l);return l
  trail=line(A,teal,lw=2);arm=[line(a,ink,lw=4,marker='o') for a in (A,B)];tips=[line(a,teal,marker='o',ms=12) for a in (A,B)]
  ref=line(A,gold,marker='D',ms=9);loads=[line(C,c,lw=1.6) for c in colors]
  ras=[line(D,teal,ls='',marker='|',ms=6),line(E,red,ls='',marker='|',ms=14,mew=3)]
  curs=[line(a,ink,lw=1) for a in (C,D,E)]
  status=f.text(.052,.871,'',weight='bold',color=teal,size=18);foot=f.text(.55,.097,'',weight='bold',size=17);arts.extend([status,foot])
  msg=f.text(.55,.059,'',size=15,color=red);arts.append(msg)
  teaching=line(E,gold,ls='',marker='v',ms=9)
  if k in (2,4):
   notice='Free marker lost' if k==2 else 'HX711 feedback overrun'
   card=plt.figure(figsize=(16,9),dpi=100,facecolor=ink)
   card.text(.1,.64,'RESTART    /    LAP %02d'%(3*k+1),color='#79d6ce',size=24,weight='bold')
   card.text(.1,.49,notice,color='white',size=40,weight='bold')
   card.text(.1,.36,'Preload restored. Resuming from the lap %d weight checkpoint.'%(3*k),color='white',size=24)
   card.canvas.draw()
   for _ in range(68):p.stdin.write(card.canvas.buffer_rgba())
   plt.close(card)
  f.canvas.draw();bg=f.canvas.copy_from_bbox(f.bbox)
  for u in np.r_[np.arange(0,end,10/24),end]:
   i=t.searchsorted(u,side='right')-1;h=slice(0,i+1,4);xyz=b['xyz'][i];pts=np.vstack([[0,0,0],b['body'][i],xyz])
   trail.set_data(*b['xyz'][h,:2].T);ref.set_data(*b['ref'][i,:,None])
   for j,y in enumerate([1,2]):arm[j].set_data(pts[:,0],pts[:,y]);tips[j].set_data([xyz[0]],[xyz[y]])
   for l,v in zip(loads,b['load'].T):l.set_data(t[h],v[h]*9.80665)
   for l,key in zip(ras,['cpg','sp']):
    s=b[key];x,y=s[s[:,0]<=u].T;l.set_data(x,y+(key=='sp'))
   for l,a in zip(curs,[C,D,E]):l.set_data([u,u],a.get_ylim())
   g=np.searchsorted(b['gates'],u);label='Lead-in' if not g else ('Run-out' if g==4 else 'Lap %d'%(3*k+g))
   status.set_text(f'{label}    /    {u:.1f} s')
   while wi<len(b['weights']) and b['weights'][wi][0]<=u:
    _,cell,w=b['weights'][wi];W[:,cell]=w;wi+=1
   heat.set_data(W)
   teach=b['teach'][b['teach']<=u];teaching.set_data(teach,np.full(len(teach),6.2))
   foot.set_text(f'{total+len(x)} sensory spikes     /     {events+len(teach)} teaching events')
   msg.set_text('Teaching event received' if len(teach) and u-teach[-1]<8 else 'Gold triangles mark teaching events')
   f.canvas.restore_region(bg)
   for l in arts:f.draw_artist(l)
   for _ in range(14 if u==end else 1):p.stdin.write(f.canvas.buffer_rgba())
  total+=len(x);events+=len(teach);plt.close(f)
 f=plt.figure(figsize=(16,9),dpi=100,facecolor='#f6f9fb')
 f.text(.06,.89,'Tracking improved slightly, but tension changed faster',size=31,weight='bold')
 f.text(.06,.815,'15 validated laps    /    86 sensory spikes    /    7 teaching events    /    2 interrupted attempts excluded',size=20,color=teal)
 for pos,label in zip([.06,.55,.72,.87],['Mean per lap','Laps 1–5','Laps 11–15','Change']):
  f.text(pos,.704,label,size=19,weight='bold',ha='left' if pos==.06 else 'center')
 for j,(key,name) in enumerate([('load_slew_rms_N_s','Tension slew RMS (N/s)'),('command_slew_rms_N_s','Command slew RMS (N/s)'),('xy_rms_mm','Tip tracking RMS error (mm)'),('peak_N','Peak tendon tension (N)'),('lap_s','Lap time (s)'),('peak_learned_relief_request_N','Peak learned relief request (N)')]):
  y=.62-j*.085
  a,z=[np.mean([float(l[key]) for l in rows]) for rows in [laps[:5],laps[-5:]]]
  f.text(.06,y,name,size=20)
  for pos,v in [(.55,a),(.72,z)]:f.text(pos,y,f'{v:.3f}',size=20,ha='center')
  f.text(.87,y,f'{100*(z/a-1):+.1f}%',size=20,ha='center',weight='bold',color=red if j<2 else ink)
 f.text(.06,.075,'Tendon tension is an indirect measure of contact. This run does not establish smoother compliance.',size=19,color=grey)
 f.canvas.draw();f.savefig('comparison.png')
 for _ in range(216):p.stdin.write(f.canvas.buffer_rgba())
 p.stdin.close();assert p.wait()==0
