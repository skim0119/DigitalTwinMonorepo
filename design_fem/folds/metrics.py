import numpy as np,sys
def data(name):
 a=np.load(name+'.npz')
 X=a['X'];U=a['U'];P=a['P'];links=a['links'];S=a['S']
 j=np.argmin(np.linalg.norm(X[:,None,None,:]-links[None,:,[0,3],::-1],axis=-1),axis=0)
 ext=np.diff(U[:,j,1],axis=2)[:,:,0]
 tip=U[:,X[:,1].argmax(),1]
 active=list(range(0,20,2))+([1,3,5,7,9,11] if name.startswith(('target16','plus')) else [1,3,5,7] if name.startswith(('target','extra')) else [])
 act=100*ext[:,active].sum(1)/np.diff(links[active][:,[0,3],0],axis=1).sum()
 return np.c_[P,P*6.894757,tip,100*tip/268.29943,act,S.max(1)*100],X,U,a['bd'],links
if __name__=='__main__':
 for name in sys.argv[1:]:
  tab,X,U,bd,links=data(name)
  print(name,tab[-1],np.max(U[-1,:,0]))
  np.savetxt(name+'.csv',tab,delimiter=',',header='psi,kPa,travel_mm,robot_pct,active_pct,peak_principal_pct',comments='',fmt='%.6f')
