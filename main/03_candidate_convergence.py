#!/usr/bin/env python3
from pathlib import Path
import numpy as np
from dynamics_fast import simulate_metrics, estimate_period
OUT=Path("output_03_candidate_convergence"); OUT.mkdir(exist_ok=True)
p=dict(delta=0.0023697276,ks=0.2874794282,ki=1.6385720796,gamma=0.3087329320,A=0.84469079,Omega=0.0859360501)
rows=[]
for nt,na in [(80,120),(160,120),(160,240),(320,240),(320,480),(640,480)]:
    lle,mn,mi,ma,ps,px=simulate_metrics(**p,s0=.30,x0=.05,ntrans=nt,nanal=na,spp=360,wave=0,store=80)
    rows.append((nt,na,lle,estimate_period(ps,px,2e-6,32),mn,mi,ma))
np.savetxt(OUT/"candidate_lle_convergence.csv",np.array(rows),delimiter=",",header="transient_periods,analysis_periods,lle,period,mean_x,min_x,max_x",comments="")
for r in rows: print(r)
