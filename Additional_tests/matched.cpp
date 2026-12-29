// Compile: g++ -O3 -ffp-contract=off matched.cpp -o matched
// ./matched > matched.csv
#include <cmath>
#include <cstdio>
struct State {
 double s,x;
 State operator+(State b)const{return{s+b.s,x+b.x};}
 State operator*(double h)const{return{s*h,x*h};}
};
State rhs(State z,double loss){
 double g=z.s/(.2874794282+z.s+z.s*z.s/1.6385720796),d=.0023697276;
 return {d*(1-z.s)-g*z.x,(g-d-loss)*z.x};
}
int main(){
 puts("steps_per_cycle,r,cycles100,H_over_I0_Tbio,mean100,x100,mean600to1200,x1200");
 int ratios[]={0,145,155,180,199,210,225};
 for(int n=360;n<=720;n*=2)for(int r:ratios){
  int N=(r?r:100)*n;
  const double Tb=2*M_PI/.054590953,h=100*Tb/N;
  State z={.30,.05};
  double sum=0,ex=0;
  for(int j=0;j<12*N;j++){
   auto light=[&](double k){return r?1+.6*sin(2*M_PI*((j%n)+k)/n):1.;};
   double g=.3087329320;
   State a=rhs(z,g*light(0)),b=rhs(z+a*(h/2),g*light(.5)),c=rhs(z+b*(h/2),g*light(.5)),d=rhs(z+c*h,g*light(1));
   if(j==6*N)sum=0;
   sum+=(z.x+2*(z.x+a.x*h/2)+2*(z.x+b.x*h/2)+z.x+c.x*h)/6;
   ex+=light(0);
   z=z+(a+b*2+c*2+d)*(h/6);
   if(j+1==N)printf("%d,%.2f,%d,%.11g,%.12g,%.12g,",n,r*.01,r,ex*h/Tb,sum/N,z.x);
  }
  printf("%.12g,%.12g\n",sum/(6*N),z.x);
 }
}
