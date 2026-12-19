from search import *
tag=sys.argv[1]
p=json.load(open(D/'best.json'))[tag[0]]
if tag=='Hfree':
 p[-1]=0
 steps=[0,1,1.25,1.5,2,2.5,5,10,20,35,10,5,2.5,2,1.5,1.25,1,0]
else:
 steps=[0,1,2,3,5,10,20,35,20,10,5,3,2,1,.5,.25,.125,.0625,.03125,.015625,0]
d=evalrun(p,tag,21 if tag=='Hfree' else 18,steps,True);print(d[:,[0,1,2,5,11]])
