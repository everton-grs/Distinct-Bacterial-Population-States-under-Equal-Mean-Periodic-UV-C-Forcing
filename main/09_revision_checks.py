"""Tabulate the numerical checks in Tables 1-2 and Sections 4.1, 4.2 and 4.4."""
from pathlib import Path
import numpy as np
import csv
from dynamics_fast import simulate_metrics, simulate_metrics_square_piecewise, estimate_period
out=Path("output_09_revision_checks")
out.mkdir(exist_ok=True)
def save(filename,columns,rows):
    with (out/filename).open("w",newline="") as stream:
        wr=csv.writer(stream)
        wr.writerow(columns.split())
        wr.writerows(rows)
base=np.array([.0023697276,.2874794282,1.6385720796,.3087329320])
wb=.054590953
params=['delta','kappa_S','kappa_I','gamma']
def metrics(p,a,w,nt,na,n,s=.30,x=.05,square=False):
    if square:
        l,m,lo,hi,ps,px=simulate_metrics_square_piecewise(*p,a,w,s,x,nt,na,n,200)
    else:
        l,m,lo,hi,ps,px=simulate_metrics(*p,a,w,s,x,nt,na,n,0,200)
    return l,estimate_period(ps,px,2e-6,32),m,lo,hi
cols='lambda_max period mean_x min_x max_x'
rows=[]
for case,a,w,s,x in [('positive',.84469079,.0859360501,.30,.05),('P4',.6,1.55*wb,.30,.05),('P3',.6,2.10*wb,.05,.002)]:
    for n in (180,360,720):
        rows.append([case,a,w,s,x,n,*metrics(base,a,w,320,480,n,s,x)])
save('table1.csv','case A Omega s0 x0 steps '+cols,rows)
def equilibrium(p):
    d,ks,ki,gamma=p
    q=d+gamma
    roots=np.sort(np.roots([q/ki,q-1,q*ks]))
    s=roots[0]
    x=d*(1-s)/q
    gp=(ks-s*s/ki)/(ks+s+s*s/ki)**2
    ev=np.linalg.eigvals([[-d-gp*x,-q],[gp*x,0]])
    return s,x,ev[0].real,abs(ev[0].imag)
ref=equilibrium(base)[-1]
experiments=[('baseline',1.,base)]
for j,k in enumerate(params):
    for fac in [.95,1.05]:
        p=base.copy()
        p[j]*=fac
        experiments.append((k,fac,p))
rounded=np.array([.0023697,.28748,1.63857,.30873])
eq=[]; rows=[]; summary=[]
for key,fac,p in experiments+[('rounded',1.,rounded)]:
    values=equilibrium(p)
    eq.append([key,fac,*p,*values,100*(values[-1]/ref-1)])
    if key=='rounded':continue
    ll=[]
    for r in np.linspace(1.35,2.35,181):
        obs=metrics(p,.60,r*wb,280,220,240)
        ll.append(obs[0])
        rows.append([key,fac,r,*obs])
    hits=np.count_nonzero(np.array(ll)>5e-4)
    summary.append([key,fac,hits,len(ll),100*hits/len(ll)])
save('equilibria.csv','parameter factor delta kappa_S kappa_I gamma s_star x_star real_part omega_bio change_percent',eq)
save('table2.csv','parameter factor positive_count n percent',summary)
save('table2_points.csv','parameter factor ratio '+cols,rows)
rows=[]
for law in ['Andrews-Haldane','Monod']:
    p=base.copy()
    if law=='Monod':p[2]=np.inf  # drop the quadratic inhibition term and its derivative
    for r in [1.45,1.55,1.80,1.99,2.10,2.25]:
        rows.append([law,r,*metrics(p,.60,r*wb,800,600,360)])
save('growth_laws.csv','growth_law ratio '+cols,rows)
rows=[]
for r in [1.65,1.85,2.15]:
    for n in [240,480,960]:
        rows.append([r,n,*metrics(base,.60,r*wb,280,220,n,square=True)])
save('square_steps.csv','ratio steps '+cols,rows)
