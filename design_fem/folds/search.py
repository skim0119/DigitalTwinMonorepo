import subprocess,sys,numpy as np,concurrent.futures as cf,itertools
def run(s):
 kind,*p=s
 args=[sys.executable,'run.py','x','.64','cell',kind,*map(str,p)]
 if kind=='cone':args+=['.35']
 x=subprocess.run(args,text=True,capture_output=True,timeout=35)
 if x.returncode:return [*s,'fail']
 arr=np.array([list(map(float,l.split())) for l in x.stdout.splitlines()])
 if arr[-1,0]<39.999:return [*s,'fail']
 f=(40-arr[-2,0])/(arr[-1,0]-arr[-2,0])
 _,stroke,peak,_=arr[-2]+f*(arr[-1]-arr[-2])
 loc=np.where(np.diff(arr[:,0])<0)[0]
 return [*s,stroke,peak,*([arr[loc[0],0],arr[loc[-1]+1,0]] if len(loc) else [0,0])]
cases=list(itertools.product(['cone'],[3.5,4.25,4.9,5.25],[9.5,10,10.5],[.8,1.,1.2]))+list(itertools.product(['bell'],[.9,1.25,1.65],[8.3,8.7,9.],[.8,1.,1.2]))
with cf.ThreadPoolExecutor(3) as pool,open('grid.csv','w') as f:
 print('family,depth,radius,wall,stroke_mm,peak_strain,limit1_psi,limit2_psi',file=f)
 for row in pool.map(run,cases):print(*row,sep=',',file=f,flush=True)
