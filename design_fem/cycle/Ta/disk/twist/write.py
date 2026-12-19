s=open('energy.cpp').read().replace('double D){','double D,double P,double* out){').replace('d+=80','d+=99').replace('V u={},','double Z=0;V u={},').replace('V t=q[idx[k]];','V t=q[idx[k]];Z+=t.z*d[80+k];').replace('l=N.dot(a),m=N.dot(b),o=N.dot(c)','l=N.dot(a)-d[96],m=N.dot(b)-d[97],o=N.dot(c)-d[98]').replace('  h=d;', '''  E-=P*w*Z*N.z/r;
  V ez={0,0,1};
  fu=fu-v.cross(ez)*(P*w*Z);
  fv=fv-ez.cross(u)*(P*w*Z);
  double l1=.5*(e+g+sqrt((e-g)*(e-g)+4*s*s)),l2=j/l1,l3=1/j;
  *out++=sqrt(fmax(l1,l3))-1;
  *out++=(20./3)*sqrt(.5*((l1-l2)*(l1-l2)+(l2-l3)*(l2-l3)+(l3-l1)*(l3-l1)));
  *out++=N.z;
  *out++=sqrt(l*l+o*o+2*m*m);
  *out++=w*(l*l+l*o+o*o+m*m)*D*.5;
  *out++=w*(e+g+1/j-3)*A*.5;
  h=d;''').replace('f[idx[k]]+fu','f[idx[k]]-ez*(w*P*N.z/r*d[80+k])+fu')
open('twist/press.cpp','w').write(s)
