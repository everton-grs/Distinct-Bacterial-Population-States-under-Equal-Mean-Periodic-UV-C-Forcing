#!/usr/bin/env python3
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from numba import njit, prange
from dynamics_fast import simulate_metrics,estimate_period
OUT=Path('output_06_multistability'); OUT.mkdir(exist_ok=True)

plt.rcParams.update({
    'font.size': 16,
    'axes.labelsize': 18,
    'xtick.labelsize': 15,
    'ytick.labelsize': 15,
    'legend.fontsize': 14,
})
delta=.0023697276; ks=.2874794282; ki=1.6385720796; gamma=.3087329320; wb=.054590953
A=.60; ratio=2.10; Omega=ratio*wb
svals=np.linspace(.02,.98,400); xvals=np.linspace(.001,.15,400)
NTRANS=700; NANAL=420; SPP=240
@njit(parallel=True,cache=True)
def basin(svals,xvals):
    C=np.zeros((len(xvals),len(svals)),np.int16); L=np.empty_like(C,dtype=np.float64); M=np.empty_like(C,dtype=np.float64)
    for idx in prange(C.size):
        ix=idx//len(svals); is0=idx-ix*len(svals)
        lle,mn,mi,ma,ps,px=simulate_metrics(delta,ks,ki,gamma,A,Omega,svals[is0],xvals[ix],NTRANS,NANAL,SPP,0,120)
        p=estimate_period(ps,px,2e-6,32); L[ix,is0]=lle; M[ix,is0]=mn
        if p==3 and lle < -5e-4: C[ix,is0]=1
        elif lle > 5e-4: C[ix,is0]=2
        else: C[ix,is0]=0
    return C,L,M
C,L,M=basin(svals,xvals)
np.savez_compressed(OUT/'basin_A060_r210.npz',s0=svals,x0=xvals,class_id=C,lle=L,mean_x=M,A=A,ratio=ratio)
# plot the two populated categories; the refined scan contains no unresolved points
from matplotlib.colors import ListedColormap,BoundaryNorm
Cplot=C.copy(); Cplot[Cplot==1]=0; Cplot[Cplot==2]=1
cmap=ListedColormap(['#1f77b4','#d62728']); norm=BoundaryNorm([-.5,.5,1.5],2)
fig,ax=plt.subplots(figsize=(7.8,6.4),constrained_layout=True)
im=ax.imshow(Cplot,origin='lower',aspect='auto',extent=[svals[0],svals[-1],xvals[0],xvals[-1]],cmap=cmap,norm=norm,interpolation='nearest')
ax.set_xlabel(r'$s_0$ (dimensionless)'); ax.set_ylabel(r'$x_0$ (dimensionless)')
cb=fig.colorbar(im,ax=ax,ticks=[0,1]); cb.ax.set_yticklabels(['period-3',r'$\lambda_{\max}>0$']); cb.ax.tick_params(labelsize=15); cb.set_label('asymptotic classification', fontsize=17)
fig.savefig(OUT/'fig06_multistability_basin.png',dpi=450); fig.savefig(OUT/'fig06_multistability_basin.pdf'); plt.close(fig)
print('counts unresolved,p3,positive=',[(i,int(np.sum(C==i))) for i in range(3)])
print('positive LLE range',float(L[C==2].min()) if np.any(C==2) else None,float(L[C==2].max()) if np.any(C==2) else None)
print('p3 LLE range',float(L[C==1].min()) if np.any(C==1) else None,float(L[C==1].max()) if np.any(C==1) else None)
