from search import *
p=json.load(open(D/'best.json'))['H'];p[0]='H';p[-1]=0
n=int(sys.argv[1])
evalrun(p,'Ccycle21' if n==21 else 'Cmesh',n,up+up[-2::-1] if n==21 else [1,2,5,10,20,27.5,35],True)
