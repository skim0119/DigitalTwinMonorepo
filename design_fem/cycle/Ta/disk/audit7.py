from seal import *
folder=Path('seven')/sys.argv[1];S=paths(folder/'plate_1.gcode')
for j in [3,5,7]:
 label='../'+str(folder)+f'/t{j}';Path('opt/'+label).mkdir(exist_ok=True)
 x=(j-5)*18;R=S[abs(S[:,0]-x)<16].copy();R[:,[0,2]]-=x
 print(j,len(R),len(np.unique(R[R[:,7]==0,4])),np.max(abs(R[:,:4])),flush=True)
 np.savez('opt/'+label+'/path.npz',S=R)
 for f in [1.,.95]:audit(label,f,.025)
