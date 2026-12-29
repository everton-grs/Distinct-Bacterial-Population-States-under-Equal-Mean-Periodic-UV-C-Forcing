// Batch version of the Figure 6 integration for a fixed modulation.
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
template<bool tangent> inline Z rhs(Z z,double loss){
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
template<bool tangent> inline Z step(Z z,double h,const double*f){
 Z a=rhs<tangent>(z,f[0]);
 Z b=rhs<tangent>(z+a*h*.5,f[1]);
 Z c=rhs<tangent>(z+b*h*.5,f[1]);
 Z d=rhs<tangent>(z+c*h,f[2]);
 Z w=(a+b*2.+c*2.+d)*h;
 return {z.s+w.s/6.,z.x+w.x/6.,z.u+w.u/6.,z.v+w.v/6.};
}
extern "C" void scan(double*S,double*X,double*L,double*M,int*P,double phase){
 constexpr int tr=700,win=420,n=240;
 double omega=2.10*.054590953,T=2*M_PI/omega,h=T/n,t=0;
 vector<double> loss((tr+win)*n*3);
 for(int j=0;j<(tr+win)*n;++j){
  for(int k=0;k<3;k++)loss[3*j+k]=.3087329320*(1.+.60*sin(omega*(t+h*k/2)+phase));
  t+=h;
 }
 #pragma omp parallel for schedule(dynamic)
 for(int i=0;i<160000;i+=8){
  Z z={}; Vec ps[120],px[120],mean={},logs={};
  for(int k=0;k<8;k++){z.s[k]=S[(i+k)%400];z.x[k]=X[(i+k)/400];}
  // The tangent is reset at the end of the transient.
  for(int j=0;j<tr*n;j++)z=step<false>(z,h,&loss[j*3]);
  for(int k=0;k<8;k++)z.u[k]=z.v[k]=1./sqrt(2.);
  for(int j=0;j<win*n;j++){
   z=step<true>(z,h,&loss[(tr*n+j)*3]);
   mean+=z.x;
   if((j+1)%(n/10)==0){
    Vec l=z.u*z.u+z.v*z.v;
    for(int k=0;k<8;k++){l[k]=sqrt(l[k]);logs[k]+=log(l[k]);}
    z.u/=l;z.v/=l;
   }
   if((j+1)%n==0 && j/n>=win-120){ps[j/n-win+120]=z.s;px[j/n-win+120]=z.x;}
  }
  for(int k=0;k<8;k++){
   L[i+k]=logs[k]/(win*T);M[i+k]=mean[k]/(win*n);P[i+k]=0;
   for(int p=1;p<=32;p++){
    bool ok=true;
    for(int j=120-p;j<120;j++)if(abs(ps[j][k]-ps[j-p][k])>2e-6||abs(px[j][k]-px[j-p][k])>2e-6)ok=false;
    if(ok){P[i+k]=p;break;}
   }
  }
 }
}
