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
 if(!ready){F=SparseFactor(SparseFactorizationCholesky,A);ready=true;}
 else SparseRefactor(A,&F);
 if(F.status!=0){SparseCleanup(F);ready=false;return -1;}return 0;
}
extern "C" void solve(double* rhs){DenseVector_Double b={n,rhs};SparseSolve(F,b);}
inline double dot(double*a,double*b){return a[0]*b[0]+a[1]*b[1]+a[2]*b[2];}
extern "C" int assemble(int ne,int* id,int* at,double* G,double* W,double*q,double*f,double*K,double*out,int nt){
const double mu=20/2.94,la=2*mu*.47/.06;
int l[30];for(int i=0;i<30;i++)l[i]=i%5==4?2:i%2; // corrected below
for(int i=0;i<30;i++)if(i%5!=4)l[i]=(i%5)%2;
for(int e=0;e<ne;e++,id+=30,at+=900){
double ke[30][30]={},fe[30]={};
for(int a=0;a<=nt;a++){
double c=cos(M_PI*a/nt),s=sin(M_PI*a/nt),h[]={1,1,c,c,s},d[]={0,0,-s,-s,c};
double vm=0,eps=0;
for(int b=0;b<3;b++){
double w=W[e*3+b]*M_PI/nt*((a==0||a==nt)?1:2);
double *D=G+(e*3+b)*18,g[30][3],F[3][3]={},I[3][3],L[30][3];
for(int i=0;i<30;i++){
 int j=i/5,k=i%5;g[i][0]=D[j]*h[k];g[i][1]=D[j+6]*h[k];g[i][2]=D[j+12]*d[k];
 for(int r=0;r<3;r++) F[l[i]][r]+=q[id[i]]*g[i][r];
}
for(int i=0;i<3;i++)for(int j=0;j<3;j++){
 int u=(i+1)%3,v=(i+2)%3,r=(j+1)%3,t=(j+2)%3;
 I[i][j]=F[u][r]*F[v][t]-F[u][t]*F[v][r];
}
double J=dot(I[0],F[0]);if(!(J>.05))return 1;
double k=la*log(J)-mu;
for(int i=0;i<30;i++){
 for(int j=0;j<3;j++)L[i][j]=dot(I[j],g[i])/J;
 fe[i]+=w*(mu*dot(F[l[i]],g[i])+k*L[i][l[i]]);
 for(int j=0;j<=i;j++)ke[i][j]+=w*((l[i]==l[j]?mu*dot(g[i],g[j]):0)+la*L[i][l[i]]*L[j][l[j]]-k*L[i][l[j]]*L[j][l[i]]);
}
double T=0,S=0,B[3][3];
for(int i=0;i<3;i++)for(int j=0;j<3;j++){double z=B[i][j]=dot(F[i],F[j]);S+=z*z;if(i==j)T+=z;}
vm=max(vm,mu/J*sqrt(max(0.,1.5*S-.5*T*T)));
double p=sqrt(max(0.,(S-T*T/3)/6));
for(int i=0;i<3;i++)B[i][i]-=T/3;
double det=B[0][0]*(B[1][1]*B[2][2]-B[1][2]*B[1][2])-B[0][1]*(B[0][1]*B[2][2]-B[1][2]*B[0][2])+B[0][2]*(B[0][1]*B[1][2]-B[1][1]*B[0][2]);
eps=max(eps,sqrt(T/3+2*p*cos(acos(clamp(det/(2*p*p*p+1e-35),-1.,1.))/3))-1);
}
*out++=vm;*out++=eps;
}
for(int i=0;i<30;i++){f[id[i]]+=fe[i];for(int j=0;j<=i;j++)K[at[i*30+j]]+=ke[i][j];}
}return 0;}
