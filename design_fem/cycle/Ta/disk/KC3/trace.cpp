#include <cmath>
#include <algorithm>
#include <vector>
using namespace std;
const int X=701,Y=1341,Z=410,B=X*Y;
extern "C" int trace(int n,double* a,unsigned char* b,double factor,int fill){
 for(int j=0;j<n;j++,a+=8){
  double x=a[0],y=a[1],u=a[2]-x,v=a[3]-y,z=u*u+v*v,r=a[6]*(a[7]?1.:factor)*.5;
  int l=lround((a[4]-.2)/.08);
  if(l<0||l>=Z||z<1.e-12)continue;
  for(int i=max(0,int((min(x,x+u)-r)*20+350));i<min(X,int((max(x,x+u)+r)*20+351));i++)
   for(int k=max(0,int((min(y,y+v)-r)*20+670));k<min(Y,int((max(y,y+v)+r)*20+671));k++){
    double dx=(i-350)*.05-x,dy=(k-670)*.05-y,t=clamp((dx*u+dy*v)/z,0.,1.);
    if(pow(dx-t*u,2)+pow(dy-t*v,2)<=r*r)b[l*B+i*Y+k]|=(a[7]?2:1);
   }
 }
 if(!fill)return 0;
 // Temporary seal in the last 0.25 mm of the inlet.
 for(int i=320;i<=380;i++)for(int j=175;j<222;j++)if(hypot((i-350)*.05,j*.08+.16-16)<1.1)b[B*j+i*Y+29]|=1;
 int start=B*198+350*Y+670+int((32.30-12)*20),q[6]={-1,1,-Y,Y,-B,B};
 if(b[start]&1)return -1;
 vector<int> v={start};b[start]|=4;
 for(size_t i=0;i<v.size();i++){
  int h=v[i];
  if(h%Y==0||h%Y==Y-1||h%B/Y==0||h%B/Y==X-1||h<B||h>=(Z-1)*B)return 1;
  for(int s:q)if(!(b[h+s]&5)){b[h+s]|=4;v.push_back(h+s);}
 }
 return 0;
}
