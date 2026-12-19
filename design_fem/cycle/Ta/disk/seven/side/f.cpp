#include <cmath>
#include <algorithm>
using namespace std;
extern "C" void paint(int n,double* a,int w,double s,unsigned char* buf,double f){
for(int j=0;j<n;j++,a+=8){
 double x=a[0],y=a[1],u=a[2]-x,v=a[3]-y,z=u*u+v*v,r=a[6]*f/2;
 int l=lround((a[4]-.2)/.08);
 if(l<0||l>429)continue;
 for(int i=max(0,int((min(x,x+u)-r)/s+w/2));i<min(w,int((max(x,x+u)+r)/s+w/2+1));i++)
 for(int k=max(0,int((min(y,y+v)-r)/s+w/2));k<min(w,int((max(y,y+v)+r)/s+w/2+1));k++){
 double X=(i-w/2)*s-x,Y=(k-w/2)*s-y,t=clamp((X*u+Y*v)/z,0.,1.);
 if(pow(X-t*u,2)+pow(Y-t*v,2)<=r*r)buf[(l*w+i)*w+k]=1;
 }
}}
