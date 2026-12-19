import numpy as np
for run in ['base','fine']:
 d=np.genfromtxt('pair/'+run+'/states.csv',delimiter=',',skip_header=1)
 t,p,x,v=d[:,[1,4,5,7]].T
 print(run,len(d),d[:,17].min(),d[:,14].min(),d[:,15].max(),x.min(),x[-1])
 for j in [v.argmax(),v.argmin(),np.argmax(x>=40.55723/4),np.argmin(abs(t-1.16))]:print(d[j,[1,4,5,6,7,12,13]])
 for i in range(0,41,5):print(i,*np.round(np.interp([i/40,2.16-i/40],t,x),3))
