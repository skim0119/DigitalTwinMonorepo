from classify import *
from scipy.spatial import cKDTree
import shapely
def samples(line):
 return shapely.get_coordinates(shapely.segmentize(line.boundary,.025))
wet=samples(air)
wet=wet[(wet[:,1]>.1)&(wet[:,0]>0)]
tree=cKDTree(wet)
under=cKDTree(samples(fold))
for name in sys.argv[1:]:
 d,dat,R=get(name);fp=d/'unbacked.bin'
 if not fp.exists():subprocess.check_call(['./backing',d/'tool.bin',fp])
 p=np.fromfile(fp,'f').reshape(-1,8)
 q=(p[:,:3]-R[:3,3])@R[:3,:3]
 xy=locate(q);dist,idx=tree.query(xy[:,:2]);fd=under.query(xy[:,:2])[0]
 np.savez(d/'unbacked',p=p,xy=xy,dist=dist,fd=fd)
 print(name,len(p),'total L mm',round(p[:,3].sum()),'near air, fold, body 3 air',flush=True)
 for mask in [dist<=.50,fd<=.5,(dist<=.5)&(xy[:,2]==3)]:
    if not mask.any():print('no hits');continue
    counts=np.bincount(p[mask,5].astype(int),weights=p[mask,3])
    k=counts.argmax();jj=mask&(p[:,5]==k)
    print('L %.2f, max contour %.2f, layer %.0f, Z %.2f, body %.0f, # bodies %d, # layers %d coords'%(counts.sum(),counts[k],p[jj,7][0],p[jj,2][0]+.08,xy[jj,2][0],len(set(xy[mask,2])),len(set(p[mask,7]))),xy[jj,:2].mean(0).round(2),flush=True)
