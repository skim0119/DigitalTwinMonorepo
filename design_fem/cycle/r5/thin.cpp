#include <cmath>
#include <cstdio>
#include <algorithm>
using namespace std;
int main(){float a[10];static unsigned char v[306][500][1375];while(fread(a,4,10,stdin)==10){if(a[7]<4)continue;
double x=a[0]-68,y=a[1]-100,b=a[2]-68,c=a[3]-100,w=a[6]*.475,u=b-x,t=c-y;int k=a[9]-1;
for(int j=max(0,int((min(y,c)-w)*12.5));j<=min(499,int((max(y,c)+w)*12.5));j++)
for(int i=max(0,int((min(x,b)-w)*12.5));i<=min(1374,int((max(x,b)+w)*12.5));i++){
double dx=i*.08-x,dy=j*.08-y,l=clamp((dx*u+dy*t)/(u*u+t*t),0.,1.);
if(hypot(dx-l*u,dy-l*t)<=w)v[k][j][i]=1;}}
fwrite(v,1,sizeof(v),stdout);}
