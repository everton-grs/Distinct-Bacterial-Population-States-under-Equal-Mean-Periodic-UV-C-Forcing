#!/usr/bin/env python3
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from dynamics_fast import simulate_metrics

OUT=Path('output_05_bifurcation_cuts'); OUT.mkdir(exist_ok=True)

plt.rcParams.update({
    'font.size': 16,
    'axes.labelsize': 18,
    'xtick.labelsize': 15,
    'ytick.labelsize': 15,
    'legend.fontsize': 14,
})
delta=.0023697276; ks=.2874794282; ki=1.6385720796; gamma=.3087329320; wb=.054590953
NTRANS=220; NANAL=180; SPP=240; NKEEP=60

def make_cut(kind, vals, fixed, stem, xlabel):
    all_x=[]; all_par=[]; lles=[]; means=[]
    for v in vals:
        if kind=='omega': A=fixed; O=v*wb
        else: A=v; O=fixed*wb
        lle,mn,mi,ma,ps,px=simulate_metrics(delta,ks,ki,gamma,A,O,.30,.05,NTRANS,NANAL,SPP,0,NKEEP)
        lles.append(lle); means.append(mn)
        all_x.append(px[-40:]); all_par.append(np.full(40,v))
    all_x=np.concatenate(all_x); all_par=np.concatenate(all_par); lles=np.array(lles); means=np.array(means)
    np.savetxt(OUT/f'{stem}_lle.csv',np.c_[vals,lles,means],delimiter=',',header=f'{xlabel},lle,mean_x',comments='')
    np.savetxt(OUT/f'{stem}_bifurcation.csv',np.c_[all_par,all_x],delimiter=',',header=f'{xlabel},x_poincare',comments='')
    fig=plt.figure(figsize=(7.2,6.7),constrained_layout=True)
    gs=fig.add_gridspec(2,1,height_ratios=[2.2,1],hspace=.05)
    ax=fig.add_subplot(gs[0]); ax.scatter(all_par,all_x,s=1.8,alpha=.75,rasterized=True); ax.set_ylabel(r'$x_n$', fontsize=18); ax.tick_params(labelbottom=False, labelsize=15)
    ax2=fig.add_subplot(gs[1],sharex=ax); ax2.plot(vals,lles,lw=1.3); ax2.axhline(0,lw=1.5,color='k',ls='--'); ax2.set_ylabel(r'$\lambda_{\max}$', fontsize=18); ax2.set_xlabel(xlabel, fontsize=18); ax2.tick_params(labelsize=15)
    fig.savefig(OUT/f'{stem}.png',dpi=450); fig.savefig(OUT/f'{stem}.pdf'); plt.close(fig)

make_cut('omega',np.linspace(1.35,2.35,321),.60,'fig05a_cut_A060',r'$\Omega/\Omega_{\rm bio}$')
make_cut('amp',np.linspace(.30,.85,321),1.85,'fig05b_cut_r185',r'$A$')
