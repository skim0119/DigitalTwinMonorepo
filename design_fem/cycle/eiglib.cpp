#include <Accelerate/Accelerate.h>
#include <cmath>
#include <algorithm>
#include <cstring>
using namespace std;
static SparseMatrix_Double A;
static SparseOpaqueFactorization_Double F;
static int n;
static bool ready=false;
extern "C" int factor(int nd, long* cols, int* rows, double* val){
 n=nd;
 SparseAttributes_t attr={};attr.kind=SparseSymmetric;attr.triangle=SparseLowerTriangle;
 A={{n,n,cols,rows,attr,1},val};
 static SparseOpaqueSymbolicFactorization symbolic=SparseFactor(SparseFactorizationCholesky,A.structure);
 if(!ready){F=SparseFactor(symbolic,A);ready=true;}
 else SparseRefactor(A,&F);
 if(F.status!=0){SparseCleanup(F);ready=false;return -1;}return 0;
}
extern "C" void solve(double* rhs){DenseVector_Double b={n,rhs};SparseSolve(F,b);}
extern "C" int build(int ne,int nb,const int* ids,const int* at,const double* G,const double* W,const int* bd,const int* bt,const double* x,const double* u,double p,double mu,double la,double* f,double* K,double* out,int tan){
 double U=0.,V=0.,peak=0.,vm=0.,minj=1.;
 for(int i=0;i<ne;i++){
  const int* d=ids+12*i;
  double v[12],q[12]={},k[12][12]={};
  for(int a=0;a<12;a++)v[a]=u[d[a]];
  for(int z=0;z<3;z++){
   const double (*g)[12]=(const double(*)[12])(G+(i*3+z)*60);
   double w=W[i*3+z],H[5]={1.,0.,0.,1.,1.};
   for(int m=0;m<5;m++)for(int a=0;a<12;a++) H[m]+=v[a]*g[m][a];
   double a=H[0],b=H[1],c=H[2],e=H[3],h=H[4],D=a*e-b*c,J=D*h;
   if(!(D>0.&&h>0.))return -1;
   double L=log(J),kk=la*L-mu;
   minj=min(minj,J);
   double l[]={e/D,-c/D,-b/D,a/D,1./h};
   double I=a*a+b*b+c*c+e*e+h*h;
   U+=w*(mu*(.5*(I-3.)-L)+.5*la*L*L);
   if(!tan){
    double m=sqrt((a+e)*(a+e)+(b-c)*(b-c))*.5,nn=sqrt((a-e)*(a-e)+(b+c)*(b+c))*.5;
    peak=max(peak,max(h,m+nn)-1.);
    double r=(m+nn)*(m+nn),s=(m-nn)*(m-nn),t=h*h;
    vm=max(vm,mu/J*sqrt(.5*((r-s)*(r-s)+(s-t)*(s-t)+(r-t)*(r-t))));
   }
   for(int m=0;m<5;m++){
    double stress=w*(mu*H[m]+kk*l[m]);
    for(int j=0;j<12;j++)q[j]+=g[m][j]*stress;
   }
   if(tan){
    double gh[5][12];
    for(int j=0;j<12;j++){
     double dot=0;
     for(int m=0;m<4;m++)dot+=l[m]*g[m][j];
     double all=la*(dot+l[4]*g[4][j]),plane=all-kk*dot;
     for(int m=0;m<4;m++)
       gh[m][j]=w*(mu*g[m][j]+plane*l[m]+(m==0||m==3?kk:-kk)*g[3-m][j]/D);
     gh[4][j]=w*(mu*g[4][j]+all*l[4]-kk*l[4]*l[4]*g[4][j]);
    }
    for(int m=0;m<5;m++)for(int j=0;j<12;j++)for(int h=0;h<12;h++)k[j][h]+=g[m][j]*gh[m][h];
   }
  }
  for(int a=0;a<12;a++){
   f[d[a]]+=q[a];
   if(tan)for(int b=0;b<12;b++){
    int j=at[(i*12+a)*12+b];if(j>=0)K[j]+=k[a][b];
   }
  }
 }
 const double gs[]={-.7745966692414834,0,.7745966692414834},gw[]={5./9,8./9,5./9};
 for(int i=0;i<nb;i++){
  const int* d=bd+i*6;
  double y[6];
  for(int j=0;j<6;j++)y[j]=x[d[j]]+u[d[j]];
  for(int m=0;m<3;m++){
    double s=gs[m],w=gw[m];
    double N[]={s*(s-1)/2,1-s*s,s*(s+1)/2},D[]={s-.5,-2*s,s+.5};
    double r=0.,dr=0.,dz=0.;
    for(int a=0;a<3;a++){r+=N[a]*y[2*a];dr+=D[a]*y[2*a];dz+=D[a]*y[2*a+1];}
    V+=w*r*r*dz*.5;
    for(int a=0;a<3;a++){
     double t=-p*w*N[a];
     f[d[2*a]]+=t*r*dz;f[d[2*a+1]]-=t*r*dr;
     if(tan)for(int b=0;b<3;b++){
      const int* j=bt+i*36+a*12+b*2;
      if(j[0]>=0)K[j[0]]+=t*N[b]*dz;
      if(j[1]>=0)K[j[1]]+=t*r*D[b];
      if(j[6]>=0)K[j[6]]-=t*(N[b]*dr+r*D[b]);
     }
    }
  }
 }
 out[0]=U;out[1]=V;out[2]=peak;out[3]=vm;out[4]=minj;
 return 0;
}
