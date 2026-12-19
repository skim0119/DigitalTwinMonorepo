s=open('test.py').read()
s=s[:s.index('outer=')]+'''
single=sys.argv[3]=='cell'
shift,depth,thick,span=map(float,sys.argv[4:8])
outer=[(41.4,3.75-41.4*np.tan(np.deg2rad(.5)))] if single else [(0,3.75)]
inner=[(outer[0][0],bore(outer[0][0]))]
'''+s[s.index('for i,(a,'):]
s=s.replace(' outer.extend([a,b])',' if single and i!=2:continue\n outer.extend([a,b])')
s=s.replace('  def R(*ps):return [T(p) for p in ps]','''  def R(*ps):
   out=[]
   for yy,rr in ps:
    v=T((yy,rr))
    if 5<rr<14:
     delta=max(thick,.8/S[1])-1.
     v[1]+=S[1]*(shift+depth*(rr-8.6)+(-delta*1.48 if wall else 0))
     v[0]+=S[0]*(span-1)*(yy-49.2)
    out.append(v)
   return out
  wall=False''')
s=s.replace('  inner+=R','  wall=True\n  inner+=R').replace('if i==18:', 'if i==18 or single:')
s=s.replace('g.initialize()',"""if single:
 outer.append((60.5,3.75-60.5*np.tan(np.deg2rad(.5))))
 inner.append((60.5,bore(60.5)))
g.initialize()""")
s=s.replace('model.solve([.01,5,10,15,20,25,30,35,40])','model.solve([10,20,30,40] if single else [.01,5,10,15,20,25,30,35,40])')
s=s.replace(' np.savez',' if not single:np.savez')
open('shape.py','w').write(s)
