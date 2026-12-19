s=open('verify7.py').read().replace('seven/fill','seven/side/f').replace('371,w','430,w').replace(' prev=None',''' # close only inlet
 u=np.arange(w)-h
 m[:,:,h-round(14.6/dx)][:,:] |= (((np.arange(430)[:,None]*.08+.16-16.373)**2+(u*dx)**2)<1.65**2)
 prev=None''').replace('ids.append(lab[h,h])','ids.append(lab[h,h+round(2/dx)])').replace('core=L[ids[165]]','core=L[ids[203]]').replace('np.all(L[ids[135:]]==core)','np.all(m[203,h,h-round(14.35/dx):h+round(2/dx)]==0)').replace("if i and f==1:", "if i and f==1:").replace('bad[:12]','bad[:2]')
exec(s.replace("for j in [7,5,3]:\n  R=np.load","for j in [int(sys.argv[3])]:\n  R=np.load").replace("len(sys.argv)==3","True"))
