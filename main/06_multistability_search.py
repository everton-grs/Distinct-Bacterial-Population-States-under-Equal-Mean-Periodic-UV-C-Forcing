#!/usr/bin/env python3
from pathlib import Path
import numpy as np
from dynamics_fast import simulate_metrics, estimate_period
OUT=Path('output_06_multistability'); OUT.mkdir(exist_ok=True)
delta=.0023697276; ks=.2874794282; ki=1.6385720796; gamma=.3087329320; wb=.054590953
# candidate regions from global/cuts: around transitions and periodic-window boundaries
cands=[(.46,1.85),(.50,1.85),(.60,1.55),(.60,1.62),(.60,1.88),(.60,1.99),(.60,2.10),(.75,2.20),(.85,2.20),(.80,2.31)]
ics=[(.05,.002),(.05,.03),(.2,.005),(.2,.08),(.4,.01),(.4,.12),(.7,.005),(.7,.08),(.95,.02),(.95,.15)]
rows=[]
for A,r in cands:
    sig=[]
    for s0,x0 in ics:
        lle,mn,mi,ma,ps,px=simulate_metrics(delta,ks,ki,gamma,A,r*wb,s0,x0,420,260,300,0,100)
        p=estimate_period(ps,px,3e-6,64)
        # signature includes rounded asymptotic observables
        sig.append((p,lle,mn,px[-1]))
        rows.append((A,r,s0,x0,p,lle,mn,mi,ma,px[-1]))
    print('\n',A,r)
    for ic,s in zip(ics,sig): print(ic,s)
np.savetxt(OUT/'multistability_screen.csv',np.array(rows,float),delimiter=',',header='A,Omega_over_OmegaBio,s0,x0,period,lle,mean_x,min_x,max_x,last_poincare_x',comments='')
