from viz import *
from matplotlib.collections import LineCollection
from matplotlib.patches import Rectangle
d,u=inputs("stressrun")
i=np.argmin(abs(d[:,1]-1.16))
Y=X+u[i]
T=m.ids[:,::2]//2
assert np.allclose(X[T[:,3:]],(X[T[:,[0,1,2]]]+X[T[:,[1,2,0]]])/2)
fig=plt.figure(figsize=(14,7.6))
fig.text(.06,.94,'SpiRob R3   /   Axisymmetric finite element mesh',fontsize=21,weight='bold')
fig.text(.06,.89,'20 bodies    •    16 active diaphragms    •    12,420 quadratic triangles    •    27,207 nodes',fontsize=14,color=sub)
for n,(P,limits,title) in enumerate([(X,(-2,271),'Full arm at rest'),(X,(38,65),'Body 3   /   0 psi'),(Y,(58,85),'Body 3   /   40 psi hold')]):
 ax=fig.add_axes([.06,.645,.91,.20] if not n else [.06+.47*(n-1),.135,.43,.43])
 ax.set_aspect('equal',adjustable='box')
 ax.set_xlim(*limits);ax.set_ylim(-.4,20)
 ax.set_title(title,loc='left',fontsize=13,pad=6)
 ax.set_ylabel('Radius (mm)' if n!=2 else '')
 if n:ax.set_xlabel('Axial position (mm)')
 ax.axhline(0,color=slate,ls='--',lw=1)
 pts=P[T[:,[0,3,1,4,2,5]],::-1]
 ax.add_collection(PolyCollection(pts,fc='#deedf8',ec='#284763',lw=.34 if n else .13))
 ax.add_collection(LineCollection(P[m.edges,::-1],colors=orange,lw=2 if n else 1))
 if not n:ax.add_patch(Rectangle((38,0),27,19.6,ec=teal,fc='none',lw=1.6))
fig.legend([Line2D([],[],color=orange),Line2D([],[],color=slate,ls='--')],['Pressure boundary','Axis of revolution'],loc='lower center',ncol=2,frameon=False)
for ext in ['png','pdf']:fig.savefig('out/R3-mesh.'+ext,dpi=180)
fig.savefig('/private/tmp/r3m.png',dpi=75)
np.savez_compressed('out/R3-mesh.npz',rz_mm=X,tri6=T,pressure_edges3=m.edges,free_dofs=m.free,displacement_rz_mm_40psi=u[i],time_s=d[i,1])
