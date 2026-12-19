from rank import *
if sys.argv[1]=='pick':
 allrows=sum([data(f+'?') for f in ('scan','zoom','fine','check')],[])
 import csv
 with open(D/'search.csv','w') as f:
  w=csv.writer(f);w.writerow('trial family depth winding rise bias width_or_warp shape eta theta2 theta8 theta20 theta35 z2 z8 z20 z35 strain2 strain8 strain20 strain35 max_gradient'.split())
  for tag,p,eta,ang,z,eps,res in allrows:w.writerow([tag,*p,eta,*ang,*z,*eps,res])
 rows=data('check?');assert len(rows)==20
 sel={k:best(rows,k)[0][1] for k in 'LKSH'}
 print(sel);json.dump(dict(T=T,**sel),open(D/'best.json','w'),indent=2)
else:
 k=sys.argv[1];p=json.load(open(D/'best.json'))[k]
 evalrun(p,k+'mesh',27,[1,2,5,10,20,27.5,35],True)
