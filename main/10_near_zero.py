"""Independent check of all near-zero estimates in the nine S1 cuts."""
from pathlib import Path
import numpy as np
from dynamics_fast import simulate_metrics,estimate_period
path=Path('output_10_near_zero')
path.mkdir(exist_ok=True)
d=np.genfromtxt('../Boundary_Convergence_Code/cuts.csv',names=True,delimiter=',')
w=np.linspace(.5*.054590953,3*.054590953,724)
rows=[]
for r in d[np.abs(d['lambda_all80_180'])<=3e-4]:
    for tr,win in [(80,120),(600,400),(800,600)]:
        l,m,lo,hi,s,x=simulate_metrics(.0023697276,.2874794282,1.6385720796,.3087329320,r['A'],w[int(r['j'])],.30,.05,tr,win,180,0,60)
        p=estimate_period(s,x,2e-5,16)
        rows.append([r['i'],r['j'],r['A'],r['Omega_ratio'],tr,win,l,p,p if l < -3e-4 else 0])
np.savetxt(path/'near_zero.csv',rows,delimiter=',',header='i,j,A,ratio,discarded,analyzed,lambda_max,recurrence_period,map_period',comments='')
for k in range(3): print(np.unique(np.array(rows)[k::3,-1],return_counts=True))
