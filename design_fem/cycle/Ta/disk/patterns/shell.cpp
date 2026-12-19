#include <cmath>
struct V{
 double x,y,z;
 V operator+(V a)const{return {x+a.x,y+a.y,z+a.z};}
 V operator-(V a)const{return {x-a.x,y-a.y,z-a.z};}
 V operator*(double a)const{return {x*a,y*a,z*a};}
 double dot(V a)const{return x*a.x+y*a.y+z*a.z;}
 V cross(V a)const{return {y*a.z-z*a.y,z*a.x-x*a.z,x*a.y-y*a.x};}
};
extern "C" double shell(int n,int* idx,double* d,double* W,V* q,V* f,double A,double D,double P,double F,double* out,double* H){
 double E=0.;
 for(int p=0;p<n;p++,idx+=16,d+=99){
  double A=20.*H[p]/3.,D=A*H[p]*H[p]/3.; V X={};double Z=0;V u={},v={},a={},b={},c={};double* h=d;
  for(int k=0;k<16;k++,h+=5){
   V t=q[idx[k]];Z+=t.z*d[80+k];X=X+t*d[80+k];u=u+t*h[0];v=v+t*h[1];a=a+t*h[2];b=b+t*h[3];c=c+t*h[4];
  }
  V N=u.cross(v);double j=N.dot(N),r=1./sqrt(j);N=N*r;
  double e=u.dot(u),g=v.dot(v),s=u.dot(v);
  double l=N.dot(a)-d[96],m=N.dot(b)-d[97],o=N.dot(c)-d[98],w=W[p];
  E+=.5*w*(A*(e+g+1/j-3)+D*(l*l+l*o+o*o+m*m));
  double L=D*w*(l+.5*o),O=D*w*(o+.5*l),M=D*w*m;
  V gn=a*L+b*M+c*O;
  V t=(gn-N*gn.dot(N))*r;
  V fu=(u-(u*g-v*s)*(1/(j*j)))*(A*w)+v.cross(t);
  V fv=(v-(v*e-u*s)*(1/(j*j)))*(A*w)+t.cross(u);
  E-=P*w*Z*N.z/r;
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
  double R=sqrt(X.x*X.x+X.y*X.y);
  E-=F*w*R;
  V grad={F*w*X.x/R,F*w*X.y/R,w*P*N.z/r};
  h=d;
  for(int k=0;k<16;k++,h+=5)f[idx[k]]=f[idx[k]]-grad*d[80+k]+fu*h[0]+fv*h[1]+N*(L*h[2]+M*h[3]+O*h[4]);
 }
 return E;
}
extern "C" void sub(int n,int* p,int* j,double* a,double* x,int rev){
 if(rev){for(int i=n-1;i>=0;i--){double y=x[i];for(int k=p[i]+1;k<p[i+1];k++)y-=a[k]*x[j[k]];x[i]=y/a[p[i]];}}
 else for(int i=0;i<n;i++){double y=x[i]/a[p[i]];x[i]=y;for(int k=p[i]+1;k<p[i+1];k++)x[j[k]]-=a[k]*y;}
}
