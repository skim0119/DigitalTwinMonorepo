#include <cmath>
#include <algorithm>
#include <vector>
using namespace std;
const int X=761,Y=1441,Z=465,B=X*Y;
extern "C" int trace(int n,double* a,unsigned char* b,double factor,int fill){
 for(int j=0;j<n;j++,a+=8){
  double x=a[0],y=a[1],u=a[2]-x,v=a[3]-y,z=u*u+v*v,r=a[6]*(a[7]?1.:factor)*.5;
  int l=lround((a[4]-.2)/.08);
  if(l<0||l>=Z||z<1.e-12)continue;
  int bottom=a[7]?max(0,(int)floor((a[4]-a[5]-.12+1.e-5)/.08)) : l;
  int top=a[7]?min(Z-1,(int)ceil((a[4]-.2-1.e-5)/.08)) : l;
  
  for(int i=max(0,int((min(x,x+u)-r)*20+380));i<min(X,int((max(x,x+u)+r)*20+381));i++)
   for(int k=max(0,int((min(y,y+v)-r)*20+720));k<min(Y,int((max(y,y+v)+r)*20+721));k++){
    double dx=(i-380)*.05-x,dy=(k-720)*.05-y,t=clamp((dx*u+dy*v)/z,0.,1.);
    if(pow(dx-t*u,2)+pow(dy-t*v,2)<=r*r)for(int m=bottom;m<=top;m++)b[m*B+i*Y+k]|=(a[7]?2:1);
   }
 }
 if(!fill)return 0;
 for(int i=350;i<=410;i++)for(int j=213;j<252;j++)for(int k=1392;k<=1412;k++){
 double v=j*.08+.16-18.966575,y=(k-720)*.05-25.3;
 double h=.999009776*v-.044491205*y,z=-.999009776*y-.044491205*v;
 if(hypot((i-380)*.05,h)<1.16 && abs(z+8.72)<.055)b[B*j+i*Y+k]|=1;
 }
 int start=B*231+380*Y+720+int((25.30-7)*20),q[6]={-1,1,-Y,Y,-B,B};
 if(b[start]&1)return -1;
 vector<int> v={start};b[start]|=4;
 for(size_t i=0;i<v.size();i++){
  int h=v[i];
  if(h%Y==0||h%Y==Y-1||h%B/Y==0||h%B/Y==X-1||h<B||h>=(Z-1)*B)return 1;
  for(int s:q)if(!(b[h+s]&5)){b[h+s]|=4;v.push_back(h+s);}
 }
 return 0;
}
