from pathlib import Path
code=Path('r5/run.py').read_text()
exec(code.split('blank,outer,inner,vent=section()')[0])
def section():
 shell=[(0.,0.),(0.,3.75)]
 ext=[]
 air=[(-.5,0.),(-.5,1.75),(0.,1.75),(1.,1.35)]
 for n,(a,b,c,d) in enumerate(BODIES,1):
  shell.extend((a,b,c,d))
  sy=(d[0]-a[0])/17.19581;sr=b[1]/16.37309
  def P(y,r,fil=0,offset=0):
   return (a[0]+sy*y+offset,r*sr)+((fil,) if fil else ())
  def leaf(i,side,rev=False):
   pts=[P(y,r,.29,side*.361) for y,r in zip([(6.85,7.25),(9.48,9.12),(11.58,11.94),(14.14,13.78)][i],[2.6,9.8])]
   return pts[::-1] if rev else pts
  op=[P(5.8,17.5),P(5.8,16.37309),P(8.25,11.6,.36)]+leaf(0,1,True)+leaf(1,-1)+[P(8.76,10.85,.28),P(12.30,10.85,.28)]+leaf(2,1,True)+leaf(3,-1)+[P(13.52,11.6,.28),P(14.25,16.37309),P(14.25,17.5)]
  for k in (4,5,10,11):op[k]=op[k][:2]+(.42,)
  for k in (6,9,12):op[k]=op[k][:2]
  ext.append(op)
  air.extend([P(.75,1.35/sr),P(.75,2.25),P(5.9,9.8,.28)]+leaf(0,-1,True)+[P(6.85,1.35/sr,.28,-.361),P(9.48,1.35/sr,.28,.361)]+leaf(1,1)+leaf(2,-1,True)+[P(11.58,1.35/sr,.28,-.361),P(14.14,1.35/sr,.28,.361)]+leaf(3,1)+[P(14.98,9.8,.28),P(16.36,2.25),P(16.36,1.35/sr if n<5 else 0)])
  for k in (-13,-10,-7,-4):air[k]=air[k][:2]
 shell.append((LENGTH,0.))
 vent=[(LENGTH+1,0.),(LENGTH+2,0.),(LENGTH+2,1.),(LENGTH+1,1.)]
 return [[rounded(p+[p[0]]) for p in loops] for loops in [[shell],ext,[air],[vent]]]
exec(code[code.index('blank,outer,inner,vent=section()'):].replace('(9.35,10.95+.45*(4-i)/4/sr),(9.35-DEP*sr/sy,HUB)','(7.25,9.8),(6.85,2.6)'))
