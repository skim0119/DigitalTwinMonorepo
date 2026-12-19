import numpy as np,sys
from PIL import Image
s=sys.argv[1]
out=[]
for j in [3,5,7]:
 p=np.load('seven/'+s+'/section%d.npz'%j)
 m=p['m']+2*p['s']
 a=np.array([[255,255,255],[0,90,139],[240,148,21],[251,0,0]],dtype='uint8')[m[:205]][::-1]
 out.append(np.array(Image.fromarray(a).resize((590,280))))
Image.fromarray(np.vstack(out)).save('seven/'+s+'/check.png')
