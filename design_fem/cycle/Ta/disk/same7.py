import three,sweep,sevenf,sys
m=int(sys.argv[1]);mod={3:three,5:sweep,7:sevenf}[m]
mod.param=(20,1.95,2.3,1.);mod.steps=[0,.25,.5,1,2,3,4,5];mod.detail=True
mod.run(str(mod.Path('seven/same'+str(m)).resolve()),0,'P',28,140,h=.32,verify=False)
