// Orthographic depth buffer for swept finite-element boundary faces and cuts.
#include <cmath>
#include <algorithm>
#include <vector>
using namespace std;
struct P { float x,y,z; };
extern "C" void paint(int w,int h,int n,int nf,int* faces,float* points,float* stress,unsigned char* colors,unsigned char* image){
    auto v=reinterpret_cast<P*>(points);
    vector<float> depth(w*h,-1.e9f);
    for(int f=0;f<nf;f++){
        auto a=v[faces[3*f]],b=v[faces[3*f+1]],c=v[faces[3*f+2]];
        int i0=max(0,int(ceil(min({a.x,b.x,c.x})))),i1=min(w-1,int(floor(max({a.x,b.x,c.x}))));
        int j0=max(0,int(ceil(min({a.y,b.y,c.y})))),j1=min(h-1,int(floor(max({a.y,b.y,c.y}))));
        if(i1<i0||j1<j0)continue;
        float dx=b.x-a.x,dy=b.y-a.y,dz=b.z-a.z,ex=c.x-a.x,ey=c.y-a.y,ez=c.z-a.z;
        float D=dx*ey-ex*dy;
        if(abs(D)<1e-8f)continue;
        float nx=(dy*ez-ey*dz)/D,ny=(dz*ex-ez*dx)/D;
        float shade=f<n?1.f:.71f+.29f*clamp((.85f-.4f*nx-.35f*ny)/sqrt(1+nx*nx+ny*ny),0.f,1.f);
        int k=clamp(int(stress[f]*1000+.5f),0,2800);
        for(int j=j0;j<=j1;j++)for(int i=i0;i<=i1;i++){
            float u=((i-a.x)*ey-(j-a.y)*ex)/D,q=(dx*(j-a.y)-dy*(i-a.x))/D;
            if(u<-.0001f||q<-.0001f||u+q>1.0001f)continue;
            int off=j*w+i;
            float z=a.z+dz*u+ez*q;
            if(z<depth[off])continue;
            depth[off]=z;
            for(int s=0;s<3;s++)image[off*3+s]=colors[3*k+s]*shade;
        }
    }
}
