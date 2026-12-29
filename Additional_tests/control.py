#!/usr/bin/env python3
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
OUT=Path(__file__).resolve().parent
plt.rcParams.update({
    'font.size': 18,
    'axes.labelsize': 20,
    'xtick.labelsize': 17,
    'ytick.labelsize': 17,
    'legend.fontsize': 15,
})
rows=np.loadtxt(OUT.parent/'data/output_07_equal_mean_robustness/equal_mean_equal_amplitude_protocols.csv',delimiter=',',skiprows=1)
delta=.0023697276; ks=.2874794282; ki=1.6385720796; gamma=.3087329320; wb=.054590953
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
fig.savefig(OUT/'regenerated_figure8a.png',dpi=450); fig.savefig(OUT/'regenerated_figure8a.pdf'); plt.close(fig)
