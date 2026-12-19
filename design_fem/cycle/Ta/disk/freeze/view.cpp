#include <algorithm>
#include <cmath>
#include <vector>
using namespace std;
struct P{double x,y,z,i,j,v,s;};
extern "C" void render(int w,int h,unsigned char* im,int nr,int nt,double* fields,double* colors,double elev,double phi,double scale,double cx,double cy,double magnify,double angle,double grid,double spans,double az){
 vector<float> buf(w*h,-1e5);
 vector<P> pts(nr*nt);
 double A=cos(phi),B=sin(phi),C=cos(elev),D=sin(elev);
 double lift=fields[2]*magnify,hy=cy-C*scale*lift;
 for(int i=int(hy-2.68*scale);i<=int(hy+2.68*scale);i++)
 for(int j=int(cx-2.68*scale);j<=int(cx+2.68*scale);j++){
   double x=(j-cx)/scale,y=(hy-i)/D/scale,r=hypot(x,y);
   if(r>2.65)continue;
   double an=atan2(y,x)-phi+angle;
   double m=abs(remainder(an,2*M_PI));
   unsigned char *u=im+3*(i*w+j);buf[i*w+j]=-y*C+D*lift;
   bool stripe=m*r<.082&&r<2.41;
   bool rim=r>2.54 || r<.24;
   u[0]=stripe?255:rim?163:37;u[1]=stripe?255:rim?183:51;u[2]=stripe?255:rim?197:68;
 }
 for(int i=0;i<nr;i++)for(int j=0;j<nt;j++){
  auto v=fields+7*(i*nt+j);double x=A*v[0]-B*v[1],y=B*v[0]+A*v[1],z=magnify*v[2];
  double nx=A*v[4]-B*v[5],ny=B*v[4]+A*v[5],nz=v[6]/magnify;
  double light=(-.36*nx-.52*ny+.78*nz)/sqrt(nx*nx+ny*ny+nz*nz);
  pts[i*nt+j]={cx+scale*x,cy-scale*(D*y+C*z),-C*y+D*z,spans*i/(nr-1),az*j/(nt-1),v[3],elev>1.56?1.:.80+.26*light};
 }
 auto tri=[&](P a,P b,P c){
  double ux=b.x-a.x,uy=b.y-a.y,vx=c.x-a.x,vy=c.y-a.y,det=ux*vy-uy*vx;
  if(abs(det)<1.e-8)return;
  int x0=max(0,int(ceil(min({a.x,b.x,c.x})))),x1=min(w-1,int(floor(max({a.x,b.x,c.x}))));
  int y0=max(0,int(ceil(min({a.y,b.y,c.y})))),y1=min(h-1,int(floor(max({a.y,b.y,c.y}))));
  auto distance=[&](double x,double y){return abs(det)/(hypot(x*vy-y*uy,y*ux-x*vx)+1e-9);};
  double di=distance(b.i-a.i,c.i-a.i),dj=distance(b.j-a.j,c.j-a.j);
  for(int i=y0;i<=y1;i++)for(int j=x0;j<=x1;j++){
   double l=((j-a.x)*vy-(i-a.y)*vx)/det,m=((i-a.y)*ux-(j-a.x)*uy)/det,k=1-l-m;
   if(min({l,m,k})< -1e-7)continue;
   int n=i*w+j;
   double z=a.z*k+b.z*l+c.z*m;if(z<buf[n])continue;buf[n]=z;
   double p=a.i*k+b.i*l+c.i*m,q=a.j*k+b.j*l+c.j*m;
   double dist=min(abs(p-round(p))*di,abs(q-round(q))*dj);
   double opacity=min(1.,max(0.,grid+.50-dist))*.68;
   double shade=a.s*k+b.s*l+c.s*m;
   int color=clamp(int(1023*(a.v*k+b.v*l+c.v*m)),0,1023);
   for(int ch=0;ch<3;ch++){
    double base=colors[color*3+ch]*shade;
    im[3*n+ch]=min(255.,base*(1-opacity)+opacity*(10+ch*8));
   }
  }
 };
 for(int i=0;i<nr-1;i++)for(int j=0;j<nt-1;j++){
  auto p=&pts[i*nt+j];tri(p[0],p[1],p[nt]);tri(p[nt],p[1],p[nt+1]);
 }
}
