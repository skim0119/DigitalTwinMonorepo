from ref import *
sel={k:top(get('final?'),k)[0][1] for k in 'ABC'}
if len(sys.argv)==1:
 json.dump(sel,open(root/'selected.json','w'),indent=2)
else:
 k=sys.argv[1];p=sel.get(k,[k])
 if len(sys.argv)==2:cycle(k,p,21)
 else:print(trial(k+'mesh',p,30))
