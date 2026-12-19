exec(open('paths.py').read().split('for name in sys.argv')[0])
import shapely
cav=shapely.Polygon(np.vstack([wet,[0,0]]))
print(cav.is_valid)
for n in sys.argv[1:]:
 a=np.load(n+'-paths.npz');q=a['q'];p=a['p'];l=a['length']
 hit=shapely.contains_xy(cav,np.linalg.norm(q[:,:2],axis=1),q[:,2])&(p[:,5]==3)
 print(n,hit.sum(),l[hit].sum(),q[hit][:3])
