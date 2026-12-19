#include <cstring>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <algorithm>
int main(int argc,char**argv){
 FILE* fp=fopen(argv[1],"r"); if(!fp)return 2;FILE* out=fopen(argv[2],"wb");
 char line[8192];float z=0,h=0,w=.42,x=0,y=0;int type=0,layer=0;double xmin=1e5,ymin=1e5,xmax=0,ymax=0;
 while(fgets(line,sizeof line,fp)){
 if(line[0]==';'){
 if(!strncmp(line,"; Z_HEIGHT: ",12)){z=atof(line+12);layer++;}
 if(!strncmp(line,"; LAYER_HEIGHT: ",16))h=atof(line+16);
 if(!strncmp(line,"; LINE_WIDTH: ",14))w=atof(line+14);
 if(!strncmp(line,"; FEATURE: ",11)){auto t=line+11;type=!strncmp(t,"Support interface",17)?2:!strncmp(t,"Support transition",18)?3:!strncmp(t,"Support",7)?1:!strncmp(t,"Overhang wall",13)?4:!strncmp(t,"Bridge",6)?5:!strncmp(t,"Outer wall",10)?6:!strncmp(t,"Inner wall",10)?7:!strncmp(t,"Custom",6)?0:8;}
 continue;
 }
 if(z<=0||strncmp(line,"G1 ",3))continue;
 double e=0;float xx=x,yy=y;
 for(char* q=line+3;*q&&*q!=';';q++){
  if(*q=='X')xx=atof(q+1);else if(*q=='Y')yy=atof(q+1);else if(*q=='E')e=atof(q+1);
 }
 if(e>0&&(xx!=x||yy!=y)&&type){
 float data[]={x,y,xx,yy,z,h,w,float(type),float(e),float(layer)};
 fwrite(data,4,10,out);
 if(type>=4){
 xmin=std::min(xmin,double(std::min(x,xx)));ymin=std::min(ymin,double(std::min(y,yy)));xmax=std::max(xmax,double(std::max(x,xx)));ymax=std::max(ymax,double(std::max(y,yy)));}
 }
 x=xx;y=yy;
 }
 printf("%s layers %d z %.2f extents %.3f %.3f %.3f %.3f center %.3f %.3f\n",argv[1],layer,z,xmin,ymin,xmax,ymax,(xmin+xmax)/2,(ymin+ymax)/2);
}
