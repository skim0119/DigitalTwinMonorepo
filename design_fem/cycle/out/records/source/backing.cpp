#include<cstdio>
#include<cmath>
#include<algorithm>
#include<vector>
using namespace std;
// Spatial hash of model extrusion samples on previous model layer.
struct bead{float x,y,w;int next;};
struct rec{float x,y,b,c,z,h,w,k,e,l;};
constexpr int W=1024;
int head[W*W],head2[W*W];
vector<bead> last,now;
int main(int argc,char**argv){
 FILE* fp=fopen(argv[1],"rb");if(!fp)return 2;
 FILE* fo=fopen(argv[2],"wb");
 fill(head,head+W*W,-1);fill(head2,head2+W*W,-1);
 rec a;float l=0,xx=0,yy=0;int chain=0;bool open=false;
 double step=.09;
 while(fread(&a,sizeof(a),1,fp)){
  if(a.k<4)continue;
  if(a.l!=l){
   last.swap(now);now.clear();for(auto &b:last){int ij=int(b.x*4)+W*int(b.y*4);head[ij]=head2[ij];}
   // Reset map for the new layer and invalidate old locations.
   fill(head,head+W*W,-1);for(int i=0;i<last.size();i++){auto &b=last[i];head[int(b.x*4)+W*int(b.y*4)]=i;}
   fill(head2,head2+W*W,-1);
   l=a.l;open=false;
  }
  if(hypot(a.x-xx,a.y-yy)>.0005)open=false;
  xx=a.b;yy=a.c;
  float len=hypot(xx-a.x,yy-a.y);
  int n=max(1,int(ceil(len/step)));
  for(int i=0;i<n;i++){
   float r=(i+.5)/n,x=a.x+(xx-a.x)*r,y=a.y+(yy-a.y)*r,w=a.w;
   int id=int(x*4)+W*int(y*4);
   now.push_back({x,y,w,head2[id]});head2[id]=now.size()-1;
   if(a.z<.21)continue;
   bool ok=false;
   for(int j=-4;j<=4&&!ok;j++)for(int k=-4;k<=4&&!ok;k++){
    for(int idx=head[id+k+W*j];idx>=0;idx=last[idx].next){
     auto &bb=last[idx];float rad=.5*(w+bb.w);float d=(x-bb.x)*(x-bb.x)+(y-bb.y)*(y-bb.y);
     if(d<rad*rad){ok=true;break;}
    }
   }
   if(ok){open=false;continue;}
   if(!open){chain++;open=true;}
   float row[]={x,y,a.z-a.h/2,len/n,a.k,float(chain),w,l};
   fwrite(row,4,8,fo);
  }
 }
 fclose(fo);
}
