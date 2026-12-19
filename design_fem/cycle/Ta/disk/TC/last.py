from refine import *
def physical():
 # Neo-Hookean bar under tension and twist, shear modulus 20/3
 code=src.replace("""   en+=.5*(kz*dh**2+kt*ang**2)
   force+=kz*dh;torque+=kt*ang""","""   lam=1+dh/length
   if lam<=0:return 1e30,np.zeros_like(x)
   en+=kz*length**2/6*(lam**2+2/lam-3)+.5*kt*ang**2/lam
   force+=kz*length/3*(lam-1/lam**2)-.5*kt*ang**2/(length*lam**2);torque+=kt*ang/lam""")
 m.length=8;exec(code,m.__dict__)
physical()
cases['F']=[40,2.37,2.41,.86,1.95,1.67,8,6.59,.51,.17]
cases['G']=[40,2.35,2.40,.7,1.9,1.78,8,6.25,.52,.32]
cases['H']=[40,2.22,2.40,.45,1.85,1.85,8,7.1,.45,.4]
cases['J']=[40,2.40,2.40,.75,1.75,1.8,8,6.5,.5,.45]
cases['K']=[40,2.4,2.4,.65,1.8,1.7,8,6.5,.5,.2]
cases['Ta']=base
if __name__=='__main__':
 name=sys.argv[2];p=cases[name].copy()
 if len(sys.argv)>3:p[5]=float(sys.argv[3])
 full(p,'iterNH'+name+str(i)+('_'+sys.argv[3] if len(sys.argv)>3 else ''),i,True,10 if i>=21 else 5)
