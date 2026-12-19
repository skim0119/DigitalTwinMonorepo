import glob,json
def read(globpat):
 return [json.loads(l) for f in glob.glob('TC/'+globpat) for l in open(f) if l.startswith('["')]
def score(row):
 _,p,tw,er,st,s,g=row
 return tw-4*er-6*st-10*max(0,st-.4)-max(0,s-15)-1000*g
if __name__=='__main__':
 for f in ['scan?','follow?','fine?']:
  a=read(f)
  print(len(a))
  for r in sorted(a,key=score,reverse=True)[:5]:print(r)
