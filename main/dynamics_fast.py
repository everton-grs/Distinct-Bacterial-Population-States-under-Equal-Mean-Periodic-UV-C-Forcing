#!/usr/bin/env python3
import numpy as np
from numba import njit

@njit(cache=True)
def growth(s, ks, ki):
    return s/(ks+s+s*s/ki)

@njit(cache=True)
def gp(s, ks, ki):
    d=ks+s+s*s/ki
    return (ks-s*s/ki)/(d*d)

@njit(cache=True)
def deriv(t,s,x,v1,v2,delta,ks,ki,gamma,A,Omega,wave):
    g=growth(s,ks,ki)
    if wave==0:
        f=1.0 + A*np.sin(Omega*t)
    else:
        sn=np.sin(Omega*t)
        f=1.0 + A*(1.0 if sn>=0 else -1.0)
    ds=delta*(1.0-s)-g*x
    dx=(g-delta-gamma*f)*x
    gpr=gp(s,ks,ki)
    j11=-delta-gpr*x; j12=-g
    j21=gpr*x; j22=g-delta-gamma*f
    dv1=j11*v1+j12*v2
    dv2=j21*v1+j22*v2
    return ds,dx,dv1,dv2

@njit(cache=True)
def rk4_step(t,s,x,v1,v2,h,delta,ks,ki,gamma,A,Omega,wave):
    a=deriv(t,s,x,v1,v2,delta,ks,ki,gamma,A,Omega,wave)
    b=deriv(t+h/2,s+h*a[0]/2,x+h*a[1]/2,v1+h*a[2]/2,v2+h*a[3]/2,delta,ks,ki,gamma,A,Omega,wave)
    c=deriv(t+h/2,s+h*b[0]/2,x+h*b[1]/2,v1+h*b[2]/2,v2+h*b[3]/2,delta,ks,ki,gamma,A,Omega,wave)
    d=deriv(t+h,s+h*c[0],x+h*c[1],v1+h*c[2],v2+h*c[3],delta,ks,ki,gamma,A,Omega,wave)
    return (s+h*(a[0]+2*b[0]+2*c[0]+d[0])/6,
            x+h*(a[1]+2*b[1]+2*c[1]+d[1])/6,
            v1+h*(a[2]+2*b[2]+2*c[2]+d[2])/6,
            v2+h*(a[3]+2*b[3]+2*c[3]+d[3])/6)

@njit(cache=True)
def simulate_metrics(delta,ks,ki,gamma,A,Omega,s0,x0,ntrans,nanal,spp,wave=0,store=80):
    T=2*np.pi/Omega; h=T/spp
    s=s0; x=x0; v1=1/np.sqrt(2); v2=1/np.sqrt(2); t=0.0
    # transient state only, but tangent evolved and reset harmlessly
    for k in range(ntrans*spp):
        s,x,v1,v2=rk4_step(t,s,x,v1,v2,h,delta,ks,ki,gamma,A,Omega,wave)
        t += h
        if (k+1) % max(1,spp//10)==0:
            n=np.sqrt(v1*v1+v2*v2); v1/=n; v2/=n
    v1=1/np.sqrt(2); v2=1/np.sqrt(2); logs=0.0
    ren=max(1,spp//10); ren_dt=h*ren
    nkeep=min(store,nanal)
    ps=np.empty(nkeep); px=np.empty(nkeep)
    meanx=0.0; minx=1e300; maxx=-1e300; count=0; kk=0
    start_keep=nanal-nkeep
    for p in range(nanal):
        for j in range(spp):
            s,x,v1,v2=rk4_step(t,s,x,v1,v2,h,delta,ks,ki,gamma,A,Omega,wave)
            t += h
            meanx += x; count += 1
            if x<minx: minx=x
            if x>maxx: maxx=x
            if (j+1)%ren==0:
                n=np.sqrt(v1*v1+v2*v2)
                if n<=0 or not np.isfinite(n): return np.nan,np.nan,np.nan,np.nan,ps,px
                logs += np.log(n); v1/=n; v2/=n
        if p>=start_keep:
            ps[kk]=s; px[kk]=x; kk+=1
    lle=logs/(nanal*T)
    return lle,meanx/count,minx,maxx,ps,px

@njit(cache=True)
def estimate_period(ps,px,tol=2e-5,maxp=16):
    n=len(px)
    for p in range(1,maxp+1):
        if 3*p>n: break
        ok=True
        for i in range(n-p,n):
            j=i-p
            if abs(ps[i]-ps[j])>tol or abs(px[i]-px[j])>tol:
                ok=False; break
        if ok: return p
    return 0

@njit(cache=True)
def simulate_trajectory(delta,ks,ki,gamma,A,Omega,s0,x0,ntrans,nplot,spp,wave=0):
    T=2*np.pi/Omega; h=T/spp
    s=s0; x=x0; v1=1/np.sqrt(2); v2=1/np.sqrt(2); t=0.0
    for k in range(ntrans*spp):
        s,x,v1,v2=rk4_step(t,s,x,v1,v2,h,delta,ks,ki,gamma,A,Omega,wave)
        t += h
        if (k+1)%max(1,spp//10)==0:
            n=np.sqrt(v1*v1+v2*v2); v1/=n; v2/=n
    npts=nplot*spp+1
    tt=np.empty(npts); ss=np.empty(npts); xx=np.empty(npts)
    tt[0]=t; ss[0]=s; xx[0]=x
    ps=np.empty(nplot); px=np.empty(nplot)
    q=1
    for p in range(nplot):
        for j in range(spp):
            s,x,v1,v2=rk4_step(t,s,x,v1,v2,h,delta,ks,ki,gamma,A,Omega,wave)
            t += h; tt[q]=t; ss[q]=s; xx[q]=x; q+=1
        ps[p]=s; px[p]=x
    return tt,ss,xx,ps,px,T


@njit(cache=True)
def deriv_fixed_modulation(s,x,v1,v2,delta,ks,ki,gamma,f):
    """Derivative with a modulation value f held constant within an RK4 step."""
    g=growth(s,ks,ki)
    ds=delta*(1.0-s)-g*x
    dx=(g-delta-gamma*f)*x
    gpr=gp(s,ks,ki)
    j11=-delta-gpr*x; j12=-g
    j21=gpr*x; j22=g-delta-gamma*f
    dv1=j11*v1+j12*v2
    dv2=j21*v1+j22*v2
    return ds,dx,dv1,dv2

@njit(cache=True)
def rk4_step_fixed_modulation(s,x,v1,v2,h,delta,ks,ki,gamma,f):
    """RK4 step entirely within one constant-forcing segment."""
    a=deriv_fixed_modulation(s,x,v1,v2,delta,ks,ki,gamma,f)
    b=deriv_fixed_modulation(s+h*a[0]/2,x+h*a[1]/2,v1+h*a[2]/2,v2+h*a[3]/2,delta,ks,ki,gamma,f)
    c=deriv_fixed_modulation(s+h*b[0]/2,x+h*b[1]/2,v1+h*b[2]/2,v2+h*b[3]/2,delta,ks,ki,gamma,f)
    d=deriv_fixed_modulation(s+h*c[0],x+h*c[1],v1+h*c[2],v2+h*c[3],delta,ks,ki,gamma,f)
    return (s+h*(a[0]+2*b[0]+2*c[0]+d[0])/6,
            x+h*(a[1]+2*b[1]+2*c[1]+d[1])/6,
            v1+h*(a[2]+2*b[2]+2*c[2]+d[2])/6,
            v2+h*(a[3]+2*b[3]+2*c[3]+d[3])/6)

@njit(cache=True)
def simulate_metrics_square_piecewise(delta,ks,ki,gamma,A,Omega,s0,x0,ntrans,nanal,spp,store=80):
    """Square-wave integration split into constant half-period segments.

    The first half-period uses m=1+A and the second m=1-A. spp must be even,
    so discontinuities coincide exactly with step boundaries and no RK4 stage
    evaluates across a jump.
    """
    if spp % 2 != 0:
        raise ValueError("spp must be even for piecewise square-wave integration")
    T=2*np.pi/Omega; h=T/spp; half=spp//2
    s=s0; x=x0; v1=1/np.sqrt(2); v2=1/np.sqrt(2)
    ren=max(1,spp//10)
    # transient
    for p in range(ntrans):
        for j in range(spp):
            f=1.0 + A if j < half else 1.0 - A
            s,x,v1,v2=rk4_step_fixed_modulation(s,x,v1,v2,h,delta,ks,ki,gamma,f)
            if (j+1)%ren==0:
                n=np.sqrt(v1*v1+v2*v2); v1/=n; v2/=n
    v1=1/np.sqrt(2); v2=1/np.sqrt(2); logs=0.0
    nkeep=min(store,nanal); ps=np.empty(nkeep); px=np.empty(nkeep)
    meanx=0.0; minx=1e300; maxx=-1e300; count=0; kk=0
    start_keep=nanal-nkeep
    for p in range(nanal):
        for j in range(spp):
            f=1.0 + A if j < half else 1.0 - A
            s,x,v1,v2=rk4_step_fixed_modulation(s,x,v1,v2,h,delta,ks,ki,gamma,f)
            meanx += x; count += 1
            if x<minx: minx=x
            if x>maxx: maxx=x
            if (j+1)%ren==0:
                n=np.sqrt(v1*v1+v2*v2)
                if n<=0 or not np.isfinite(n): return np.nan,np.nan,np.nan,np.nan,ps,px
                logs += np.log(n); v1/=n; v2/=n
        if p>=start_keep:
            ps[kk]=s; px[kk]=x; kk+=1
    lle=logs/(nanal*T)
    return lle,meanx/count,minx,maxx,ps,px
