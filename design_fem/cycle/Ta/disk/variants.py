from revised import *
for off in [0,.85,1.7,2.5]:
 x=run(str(off),3,1.85,120,offset=off,loads=[0,1,2,5,10,15,20],stiff=True)
 print(off,x[:,[1,2,-1]].round(2))
