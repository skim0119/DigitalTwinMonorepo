import itertools,subprocess,sys,concurrent.futures as cf
def go(a):
 p=subprocess.run([sys.executable,'shape.py','x','.58','cell',*map(str,a)],capture_output=True,text=True,timeout=25)
 if p.returncode:return [*a,'nan','nan']
 return [*a,*p.stdout.splitlines()[-1].split()[1:3]]
if __name__=='__main__':
 cases=[a for a in itertools.product([0,.8,1.6,2.1],[-.18,0,.18],[.8,1.,1.2],[.9,1.1]) if a[0]+a[1]*2.4<=2.2]
 with cf.ThreadPoolExecutor(3) as pool,open('scan.csv','w') as f:
  print('shift,depth,thick,span,mm,peak',file=f)
  for row in pool.map(go,cases):print(*row,sep=',',file=f,flush=True)
