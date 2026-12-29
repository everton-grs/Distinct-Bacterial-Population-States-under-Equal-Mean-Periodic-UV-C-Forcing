// Global maps at three initial states, batched by frequency.
// Compiled with -ffp-contract=off. Independent trajectories share the phase.
#include <cmath>
#include <vector>
#include <algorithm>
using namespace std;
typedef double Vec __attribute__((vector_size(64)));
struct Z{
 Vec s,x,u,v;
 Z operator+(Z b)const{return {s+b.s,x+b.x,u+b.u,v+b.v};}
 Z operator*(double h)const{return {s*h,x*h,u*h,v*h};}
};
template<bool tangent> inline Z rhs(Z z,Vec loss){
 Vec den=.2874794282+z.s+z.s*z.s/1.6385720796,g=z.s/den;
 Vec m=g-.0023697276-loss;
 Z out={.0023697276*(1.-z.s)-g*z.x,m*z.x,{},{}};
 if(tangent){
  Vec p=(.2874794282-z.s*z.s/1.6385720796)/(den*den)*z.x;
  out.u=(-.0023697276-p)*z.u-g*z.v;
  out.v=p*z.u+m*z.v;
 }
 return out;
}
template<bool tangent> inline Z step(Z z,double h,const Vec*f){
 Z a=rhs<tangent>(z,f[0]);
 Z b=rhs<tangent>(z+a*h*.5,f[1]);
 Z c=rhs<tangent>(z+b*h*.5,f[1]);
 Z d=rhs<tangent>(z+c*h,f[2]);
 Z w=(a+b*2.+c*2.+d)*h;
 return {z.s+w.s/6.,z.x+w.x/6.,z.u+w.u/6.,z.v+w.v/6.};
}
// Batch by frequency.  All trajectories use the same time sequence in a column.
extern "C" void maps(int rows,int cols,double*A,double*W, int*mask, double*S,double*X,int start,int tr,int win,int n,double*L,int*C){
 #pragma omp parallel for schedule(dynamic)
 for(int col=0;col<cols;col++){
  vector<int> ids;
  for(int row=0;row<rows;row++)if(mask[row*cols+col])
   for(int k=start;k<3;k++)ids.push_back((k*rows+row)*cols+col);
  if(ids.empty())continue;
  double w=W[col],T=2*M_PI/w,h=T/n,t=0;
  vector<double> f(3*(tr+win)*n);
  for(int j=0;j<(tr+win)*n;j++){
   f[3*j]=sin(w*t); f[3*j+1]=sin(w*(t+h/2)); f[3*j+2]=sin(w*(t+h)); t+=h;
  }
  for(int i=0;i<(int)ids.size();i+=8){
   Z z={}; Vec ps[32],px[32],a={},logs={};
   for(int k=0;k<8;k++){
    int id=ids[min(i+k,(int)ids.size()-1)];
    a[k]=A[(id/cols)%rows]; z.s[k]=S[id/(cols*rows)];z.x[k]=X[id/(cols*rows)];
   }
   for(int j=0;j<(tr+win)*n;j++){
    Vec loss[3];
    for(int m=0;m<3;m++)loss[m]=.3087329320*(1.+a*f[3*j+m]);
    if(j<tr*n){z=step<false>(z,h,loss);continue;}
    if(j==tr*n)for(int k=0;k<8;k++)z.u[k]=z.v[k]=1./sqrt(2.);
    z=step<true>(z,h,loss);
    if((j+1)%(n/10)==0){
     Vec l=z.u*z.u+z.v*z.v;
     for(int k=0;k<8;k++){l[k]=sqrt(l[k]);logs[k]+=log(l[k]);}
     z.u/=l;z.v/=l;
    }
    if((j+1)%n==0 && j/n>=tr+win-32){ps[j/n-tr-win+32]=z.s;px[j/n-tr-win+32]=z.x;}
   }
   for(int k=0;k<8 && i+k<(int)ids.size();k++){
    int id=ids[i+k]; L[id]=logs[k]/(win*T); C[id]=L[id]>3e-4?-1:0;
    if(L[id]<-3e-4)for(int p=1;p<=16;p++){
     bool ok=true;
     for(int j=32-p;j<32;j++)if(abs(ps[j][k]-ps[j-p][k])>2e-5||abs(px[j][k]-px[j-p][k])>2e-5)ok=false;
     if(ok){C[id]=p;break;}
    }
   }
  }
 }
}
