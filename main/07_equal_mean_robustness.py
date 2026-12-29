#!/usr/bin/env python3
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from dynamics_fast import simulate_metrics, simulate_metrics_square_piecewise, estimate_period
OUT=Path('output_07_equal_mean_robustness'); OUT.mkdir(exist_ok=True)

plt.rcParams.update({
    'font.size': 18,
    'axes.labelsize': 20,
    'xtick.labelsize': 17,
    'ytick.labelsize': 17,
    'legend.fontsize': 15,
})
delta=.0023697276; ks=.2874794282; ki=1.6385720796; gamma=.3087329320; wb=.054590953
A=.60
# Equal-mean, equal-amplitude protocols: only frequency changes
ratios=np.array([1.45,1.55,1.80,1.99,2.10,2.25])
rows=[]
for r in ratios:
    lle,mn,mi,ma,ps,px=simulate_metrics(delta,ks,ki,gamma,A,r*wb,.30,.05,800,600,360,0,200)
    p=estimate_period(ps,px,2e-6,32)
    rows.append((r,lle,p,mn,mi,ma,ma-mi))
rows=np.array(rows,float)
np.savetxt(OUT/'equal_mean_equal_amplitude_protocols.csv',rows,delimiter=',',header='Omega_over_OmegaBio,LLE,period,mean_x,min_x,max_x,peak_to_peak_x',comments='')
# compact comparison figure
fig,ax=plt.subplots(figsize=(6.6,4.8),constrained_layout=True)
# Constant-irradiance equilibrium on the lower substrate branch.
q=delta+gamma
s_eq=2*q*ks/(1-q+np.sqrt((1-q)**2-4*q*q*ks/ki))
x_eq=delta*(1-s_eq)/q
ax.axhline(x_eq,color='#b3391e',ls='--',lw=1.45,zorder=1)
ax.errorbar(rows[:,0],rows[:,3],yerr=[rows[:,3]-rows[:,4],rows[:,5]-rows[:,3]],fmt='o',capsize=3)
ymin = min(0.0, np.min(rows[:,4]))
ymax = 1.14*np.max(rows[:,5])
yspan = ymax - ymin
ax.set_ylim(ymin, ymax)
for r,lle,p,mn,mi,ma,amp in rows:
    label=(r'$\lambda_{\max}>0$' if lle>5e-4 else f'P{int(p)}')
    ylab = min(ma + 0.018*yspan, ymax - 0.025*yspan)
    ax.annotate(label,(r,ylab),xytext=(0,0),textcoords='offset points',ha='center',va='bottom',fontsize=14)
ax.set_xlabel(r'$\Omega/\Omega_{\rm bio}$', fontsize=20)
ax.set_ylabel(r'$x$', fontsize=20); ax.tick_params(labelsize=17)
fig.savefig(OUT/'fig07_equal_mean_protocols.png',dpi=450); fig.savefig(OUT/'fig07_equal_mean_protocols.pdf'); plt.close(fig)

# Robustness along the same frequency cut: waveform and gamma perturbation
rgrid=np.linspace(1.35,2.35,181)
curves=[]
for label,wave,gfac in [('sine',0,1.0),('square',1,1.0),(r'0.95$\gamma$',0,.95),(r'1.05$\gamma$',0,1.05)]:
    ll=[]
    for r in rgrid:
        if wave == 1:
            lle,*_=simulate_metrics_square_piecewise(delta,ks,ki,gamma*gfac,A,r*wb,.30,.05,280,220,240,80)
        else:
            lle,*_=simulate_metrics(delta,ks,ki,gamma*gfac,A,r*wb,.30,.05,280,220,240,0,80)
        ll.append(lle)
    curves.append((label,np.array(ll)))
np.savez_compressed(OUT/'robustness_cut.npz',ratio=rgrid,**{k:v for k,v in curves})
fig,ax=plt.subplots(figsize=(6.6,4.8),constrained_layout=True)
for label,ll in curves:
    ax.plot(rgrid,ll,lw=1.1,label=label)
ax.axhline(0,color='k',lw=1.7,ls='--')
ax.set_xlabel(r'$\Omega/\Omega_{\rm bio}$', fontsize=20)
ax.set_ylabel(r'$\lambda_{\max}$', fontsize=20); ax.tick_params(labelsize=17)
# expand vertical range so the legend does not overlap the curves
ymin = float(np.min([v for _, v in curves]))
ymax = float(np.max([v for _, v in curves]))
ypad = 0.22 * (ymax - ymin)
ax.set_ylim(ymin - 1.15*ypad, ymax + 0.35*ypad)
ax.legend(frameon=False,ncol=2,fontsize=14,loc='lower right')
fig.savefig(OUT/'fig08_robustness_cut.png',dpi=450); fig.savefig(OUT/'fig08_robustness_cut.pdf'); plt.close(fig)

print('equal-mean protocols:')
for row in rows: print(row)
for label,ll in curves:
 print(label,'positive fraction',np.mean(ll>5e-4),'max',ll.max())
