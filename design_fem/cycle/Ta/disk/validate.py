import sys
import three,sweep
m,n,a,b=sys.argv[1:5]
if m=='3':mod=three
else:mod=sweep
mod.param=(int(a),3.3,float(b),.65);mod.detail=True
mod.steps=[0,.25,.5,1,2,3,4,5,4,3,2,1,.5,.25,0] if n=='40' else [0,.5,1,1.5,2,2.5,3,4,5]
if len(sys.argv)>5:mod.steps=list(map(float,sys.argv[6:]))
tag='trio/'+('s'+m+'_'+n+'_'+a+'_'+b+('_'+sys.argv[5] if len(sys.argv)>5 else ''))
mod.run(str(__import__('pathlib').Path(tag).resolve()),0,'P',int(n),int(n)*5,h=.32,verify=False)
