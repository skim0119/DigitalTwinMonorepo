#include <cstdio>
#include <vector>
#include <cmath>
using namespace std;
const int W=675,S=W*500,N=S*306;static signed char a[N];
int main(){fread(a,1,N,stdin);int del[]={1,-1,W,-W,S,-S};
for(int i=0;i<N;i++){double x=i%W*.08-106.687+96;if(fabs(.999*x-.04449*(i/S*.12+.14-18.9666)+8)<.2 && hypot(i%S/W*.08-20,(i/S*.12+.14-18.9666)*.999+x*.04449)<1.7)a[i]=1;}
int st=156*S+250*W+134;vector<int>q={st};a[st]=9;
for(int j=0;j<q.size();j++){int i=q[j];if(i%W==W-1||i%W==0||i%S/W==0||i%S/W==499||i<S||i>=N-S){
int ct=0;while(i!=st){double x=i%W*.08-10.687,y=i%S/W*.08-20,z=i/S*.12+.14-18.9666;if(ct++%10==0)printf("%.2f %.2f layer %d\n",x*.999-z*.04449,hypot(y,z*.999+x*.04449),i/S+1);i-=del[a[i]-2];}return 0;}
for(int k=0;k<6;k++)if(!a[i+del[k]]){a[i+del[k]]=k+2;q.push_back(i+del[k]);}}
puts("closed");}
