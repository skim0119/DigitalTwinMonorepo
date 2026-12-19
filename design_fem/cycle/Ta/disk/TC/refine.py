from detail import *
exec(Path("TC/rank.py").read_text().split("if __name__")[0])
cases=dict((r[0],r[1]) for r in read('scan?')+read('follow?'))
cases['C']=[40,2.55,2.46,.23,1.65,1.60,8,6.72,.61,.38]
cases['D']=[40,2.25,2.45,.20,1.40,1.60,8,7.35,.59,.51]
cases['E']=[40,2.37,2.41,.86,1.63,1.67,8,6.59,.51,.17]
if __name__=='__main__':
 name=sys.argv[2];p=cases[name].copy()
 if len(sys.argv)>3:p[5]=float(sys.argv[3])
 full(p,'iter'+name+str(i)+('_'+sys.argv[3] if len(sys.argv)>3 else ''),i,True,10 if i<=24 else 5)
