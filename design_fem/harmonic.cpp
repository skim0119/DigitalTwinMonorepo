// Fourier solid elements. Components and derivative columns ordered r,z,theta.
// Per node: mean radial and axial, cosine radial and axial, sine tangential.
#include <cmath>
#include <algorithm>
struct V {
    double x,y,z;
    V operator+(V b)const{return {x+b.x,y+b.y,z+b.z};}
    V operator-(V b)const{return {x-b.x,y-b.y,z-b.z};}
    V operator*(double s)const{return {x*s,y*s,z*s};}
    double dot(V b)const{return x*b.x+y*b.y+z*b.z;}
    V cross(V b)const{return {y*b.z-z*b.y,z*b.x-x*b.z,x*b.y-y*b.x};}
};
struct Mat {
    V a,b,c;
    double dot(Mat m)const{return a.dot(m.a)+b.dot(m.b)+c.dot(m.c);}
    V mul(V v)const{return a*v.x+b*v.y+c*v.z;}
    V trans(V v)const{return {a.dot(v),b.dot(v),c.dot(v)};}
    Mat operator*(Mat m)const{return {mul(m.a),mul(m.b),mul(m.c)};}
    Mat operator+(Mat m)const{return {a+m.a,b+m.b,c+m.c};}
    Mat operator*(double s)const{return {a*s,b*s,c*s};}
    Mat cof()const{return {b.cross(c),c.cross(a),a.cross(b)};}
    Mat T()const{return {{a.x,b.x,c.x},{a.y,b.y,c.y},{a.z,b.z,c.z}};}
};
const Mat I={{1,0,0},{0,1,0},{0,0,1}};
#ifndef ORDER
#define ORDER 1
#endif
constexpr int dof=2+3*ORDER, vol=6*dof, face=3*dof;
extern "C" double assemble(int ne,int nb,int mode,int nq,int* ids,double* grad,double* wt,
 int* edge,double* X,double* warp,double* u,double p,double* f,double* K,int tan,int probe){
 double mu=20/2.94,la=2*mu*.47/.06,minj=1;
 for(int q=0;q<nq;q++){
  double angle=(q+.5)*M_PI/nq*(probe?mode:1);
  V basis[dof]={{1,0,0},{0,1,0}},deriv[dof]={{0,0,1},{}};
  V test[dof]={},gradtest[dof]={};
  auto define=[](V* v,V* d,int l,int m,double angle){
   double c=cos(angle),s=sin(angle);
   v[l]={c,0,0};v[l+1]={0,c,0};v[l+2]={0,0,s};
   d[l]={-m*s,0,c};d[l+1]={0,-m*s,0};d[l+2]={-s,0,m*c};
  };
  for(int h=1;h<=ORDER;h++){
   define(basis,deriv,3*h-1,mode*h,h*angle);
   if(probe){
    int freq=std::abs(probe)*(2*h-1);
    define(test,gradtest,3*h-1,freq,angle*freq/mode+(probe<0?M_PI/2:0));
   }
  }
  for(int e=0;e<ne;e++)for(int g=0;g<3;g++){
   Mat D[vol],B=I,A=I;
   for(int i=0;i<6;i++){
    int j=ids[e*6+i]; double *h=grad+((e*3+g)*6+i)*3;
    double a=h[0],b=h[1],d=h[2];
    Mat* L=D+dof*i;
    for(int k=0;k<dof;k++)L[k]={basis[k]*a,basis[k]*b,deriv[k]*d};
#ifdef SHAPES
    for(int k=0;k<dof;k++)B=B+L[k]*warp[dof*j+k];
#else
    B=B+L[3]*warp[j];
#endif
    for(int k=0;k<dof;k++)A=A+L[k]*u[dof*j+k];
   }
   // Optional second variation in a different angular subspace.
   if(probe)for(int k=0;k<vol;k++){
    double *v=grad+((e*3+g)*6+k/dof)*3;
    D[k]={test[k%dof]*v[0],test[k%dof]*v[1],gradtest[k%dof]*v[2]};
   }
   double det=B.a.dot(B.b.cross(B.c));
   if(det<=0)return -1;
   Mat inv=B.cof().T()*(1/det);
   Mat F=(A+B+I*(-1))*inv;
   double J=F.a.dot(F.b.cross(F.c)); if(!(J>0))return -1;
   minj=std::min(minj,J);
   Mat H=F.cof()*(1/J);
   double k=la*log(J)-mu,w=wt[3*e+g]*det/nq;
   Mat P=F*mu+H*k;
   for(auto &v:D)v=v*inv;
   for(int i=0;i<vol;i++){
    f[ids[6*e+i/dof]*dof+i%dof]+=w*P.dot(D[i]);
    if(!tan)continue;
    Mat Y=(D[i]*mu+H*(la*H.dot(D[i]))+(H*D[i].T()*H)*(-k))*w;
    for(int j=0;j<=i;j++){
     double a=Y.dot(D[j]);K[e*(vol*vol)+i*vol+j]+=a;
     if(i!=j)K[e*(vol*vol)+j*vol+i]+=a;
    }
   }
  }
  const double xi[]={-.7745966692414834,0,.7745966692414834},wg[]={5./9,8./9,5./9};
  for(int e=0;e<nb;e++)for(int l=0;l<3;l++){
   double v=xi[l],N[]={v*(v-1)/2,1-v*v,v*(v+1)/2},D[]={v-.5,-2*v,v+.5};
   V y[face],ds[face],dt[face],a={},b={};
   for(int i=0;i<3;i++){
    int j=edge[e*3+i];
    for(int k=0;k<dof;k++){
     int h=dof*i+k;
#ifdef SHAPES
     double t=u[dof*j+k]+(k<2?X[2*j+k]:0)+warp[dof*j+k];
#else
     double t=u[dof*j+k]+(k<2?X[2*j+k]:(k==3?warp[j]:0));
#endif
     y[h]=basis[k]*N[i];ds[h]=basis[k]*D[i];dt[h]=deriv[k]*N[i];
     a=a+ds[h]*t;b=b+dt[h]*t;
     if(probe){y[h]=test[k]*N[i];ds[h]=test[k]*D[i];dt[h]=gradtest[k]*N[i];}
    }
   }
   double w=-p*wg[l]/nq;
   for(int i=0;i<face;i++){
    f[edge[3*e+i/dof]*dof+i%dof]+=w*y[i].dot(a.cross(b));
    if(tan)for(int j=0;j<face;j++)
      K[ne*(vol*vol)+(face*face)*e+face*i+j]+=w*y[i].dot(ds[j].cross(b)+a.cross(dt[j]));
   }
  }
 }
 return minj;
}

extern "C" int width(){return dof;}
