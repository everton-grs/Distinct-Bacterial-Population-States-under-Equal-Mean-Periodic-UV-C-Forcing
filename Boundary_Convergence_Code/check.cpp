// Numerical model and two-component tangent vector from Sections 2 and 3.
// Compile without fast-math or fused operations (see convergence.py).
#include <cmath>

struct V {
    double s, x, u, v;
    V operator+(V b) const {return {s+b.s, x+b.x, u+b.u, v+b.v};}
    V operator*(double h) const {return {s*h, x*h, u*h, v*h};}
    V operator/(double h) const {return {s/h, x/h, u/h, v/h};}
};

V deriv(V z, double a, double w, double t) {
    const double delta=.0023697276, ks=.2874794282, ki=1.6385720796, gamma=.3087329320;
    double s=z.s, x=z.x, den=ks+s+s*s/ki, g=s/den;
    double p=(ks-s*s/ki)/(den*den)*x;
    double m=g-delta-gamma*(1+a*sin(w*t));
    return {delta*(1-s)-g*x, m*x, (-delta-p)*z.u-g*z.v, p*z.u+m*z.v};
}

// tr = transient cycles, win = analyzed cycles, r = steps per cycle.
// Each trajectory starts independently at forcing phase zero.
extern "C" void run(int n, double*A, double*W, int tr, int win, int r,
                    double*out, int*per) {
    #pragma omp parallel for num_threads(8) schedule(dynamic)
    for (int i=0; i<n; i++) {
        double a=A[i], w=W[i], T=2*M_PI/w, h=T/r, t=0, logs=0;
        V z={.30,.05,1/sqrt(2.),1/sqrt(2.)}, ps[60];
        for (int j=-tr; j<win; j++) {
            if (j==0) z.u=z.v=1/sqrt(2.);
            for (int k=1; k<=r; k++) {
                V b=deriv(z,a,w,t);
                V c=deriv(z+b*h/2,a,w,t+h/2);
                V e=deriv(z+c*h/2,a,w,t+h/2);
                V f=deriv(z+e*h,a,w,t+h);
                z=z+(b+c*2+e*2+f)*h/6;
                t+=h;
                if (k%(r/10)==0) {
                    double l=sqrt(z.u*z.u+z.v*z.v);
                    z.u/=l; z.v/=l;
                    if (j>=0) logs+=log(l);
                }
            }
            if (j>=win-60) ps[j-win+60]=z;
        }
        out[i]=logs/(win*T);
        per[i]=0;
        // Match the final two blocks for the smallest admissible period.
        if (out[i]<-3e-4) {
            for (int p=1; p<=16; p++) {
                bool ok=true;
                for (int k=60-p; k<60; k++) {
                    if (fabs(ps[k].s-ps[k-p].s)>2e-5 ||
                        fabs(ps[k].x-ps[k-p].x)>2e-5) ok=false;
                }
                if (ok) {per[i]=p; break;}
            }
        }
    }
}
