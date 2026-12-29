from pathlib import Path
import time
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
from numba import njit, prange, set_num_threads, get_num_threads
from dynamics_fast import simulate_metrics, estimate_period

OUT=Path('output_04_global_maps'); OUT.mkdir(exist_ok=True)
delta=0.0023697276; ks=0.2874794282; ki=1.6385720796; gamma=0.3087329320
omega_bio=0.054590953
Avals=np.linspace(0.0,0.95,484)
Ovals=np.linspace(0.5*omega_bio,3.0*omega_bio,724)
NTRANS=80; NANAL=120; SPP=180
set_num_threads(min(16, get_num_threads()))
print('num_threads', get_num_threads(), flush=True)

@njit(parallel=True, cache=False)
def scan_chunk(Avals,Ovals):
    na=len(Avals); no=len(Ovals)
    L=np.empty((na,no)); P=np.empty((na,no),dtype=np.int16)
    M=np.empty((na,no)); MN=np.empty((na,no)); MX=np.empty((na,no))
    for idx in prange(na*no):
        ia=idx//no; io=idx-ia*no
        lle,meanx,minx,maxx,ps,px=simulate_metrics(delta,ks,ki,gamma,Avals[ia],Ovals[io],.30,.05,NTRANS,NANAL,SPP,0,60)
        L[ia,io]=lle; M[ia,io]=meanx; MN[ia,io]=minx; MX[ia,io]=maxx
        if lle < -3e-4:
            P[ia,io]=estimate_period(ps,px,2e-5,16)
        else:
            P[ia,io]=0
    return L,P,M,MN,MX

print('compiling...', flush=True)
_ = scan_chunk(Avals[:2], Ovals[:3])
print('compiled', flush=True)

chunk=22
L=[]; P=[]; M=[]; MN=[]; MX=[]
t0=time.time()
for i in range(0,len(Avals),chunk):
    a=Avals[i:i+chunk]
    tt=time.time()
    l,p,m,mn,mx=scan_chunk(a,Ovals)
    L.append(l); P.append(p); M.append(m); MN.append(mn); MX.append(mx)
    print(f'rows {i}-{i+len(a)-1} done in {time.time()-tt:.1f}s; total {time.time()-t0:.1f}s', flush=True)
L=np.vstack(L); P=np.vstack(P); M=np.vstack(M); MN=np.vstack(MN); MX=np.vstack(MX)
scan_total = time.time()-t0
print('scan total', scan_total, flush=True)

np.savez_compressed(OUT/'global_scan.npz',A=Avals,Omega=Ovals,lle=L,period=P,mean_x=M,min_x=MN,max_x=MX,
                    omega_bio=omega_bio,ntrans=NTRANS,nanal=NANAL,spp=SPP)
with open(OUT/'global_scan.csv','w') as f:
    f.write('A,Omega,Omega_over_OmegaBio,LLE,period,mean_x,min_x,max_x\n')
    for ia,a in enumerate(Avals):
        for io,o in enumerate(Ovals):
            f.write(f'{a:.9g},{o:.9g},{o/omega_bio:.9g},{L[ia,io]:.9g},{P[ia,io]},{M[ia,io]:.9g},{MN[ia,io]:.9g},{MX[ia,io]:.9g}\n')

extent=[Ovals[0]/omega_bio,Ovals[-1]/omega_bio,Avals[0],Avals[-1]]
fig,ax=plt.subplots(figsize=(8.2,5.8),constrained_layout=True)
im=ax.imshow(np.clip(L,-0.01,0.01),origin='lower',aspect='auto',extent=extent,cmap='coolwarm',vmin=-0.01,vmax=0.01,interpolation='nearest')
ax.axvline(1.0,ls='--',lw=.9,color='k',alpha=.6)
ax.set_xlabel(r'$\Omega/\Omega_{\rm bio}$'); ax.set_ylabel(r'$A$')
cb=fig.colorbar(im,ax=ax); cb.set_label(r'$\lambda_{\max}$')
fig.savefig(OUT/'fig03_lle_map.png',dpi=450); fig.savefig(OUT/'fig03_lle_map.pdf'); plt.close(fig)

Pc=P.copy(); Pc[(Pc>=9)&(Pc<=16)]=9
colors=['#f2f2f2','#1f77b4','#ff7f0e','#2ca02c','#d62728','#9467bd','#8c564b','#e377c2','#7f7f7f','#bcbd22']
cmap=ListedColormap(colors); norm=BoundaryNorm(np.arange(-.5,10.5,1),cmap.N)
fig,ax=plt.subplots(figsize=(8.2,5.8),constrained_layout=True)
im=ax.imshow(Pc,origin='lower',aspect='auto',extent=extent,cmap=cmap,norm=norm,interpolation='nearest')
ax.axvline(1.0,ls='--',lw=.9,color='k',alpha=.6)
ax.set_xlabel(r'$\Omega/\Omega_{\rm bio}$'); ax.set_ylabel(r'$A$')
cb=fig.colorbar(im,ax=ax,ticks=range(10)); cb.ax.set_yticklabels(['nonperiodic/unresolved','1','2','3','4','5','6','7','8','9--16'])
cb.set_label('stroboscopic period')
fig.savefig(OUT/'fig04_isoperiodic_map.png',dpi=450); fig.savefig(OUT/'fig04_isoperiodic_map.pdf'); plt.close(fig)

pos=np.sum(L>3e-4); neg=np.sum(L<-3e-4); near=L.size-pos-neg
with open(OUT/'global_summary.txt','w') as f:
    f.write(f'Grid: {len(Avals)} x {len(Ovals)} = {L.size}\n')
    f.write(f'Omega/Omega_bio: {Ovals[0]/omega_bio:.3f} to {Ovals[-1]/omega_bio:.3f}\n')
    f.write(f'LLE > 3e-4: {pos} points ({100*pos/L.size:.2f}%)\n')
    f.write(f'LLE < -3e-4: {neg} points ({100*neg/L.size:.2f}%)\n')
    f.write(f'|LLE| <= 3e-4: {near} points ({100*near/L.size:.2f}%)\n')
    f.write(f'Computation time (scan only): {scan_total:.3f} s\n')
    for p in range(1,10):
        n=np.sum(Pc==p); f.write(f'period category {p}: {n}\n')
print(open(OUT/'global_summary.txt').read(), flush=True)
