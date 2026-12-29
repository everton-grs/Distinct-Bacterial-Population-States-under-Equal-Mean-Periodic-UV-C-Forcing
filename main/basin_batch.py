"""Optional Linux/GNU batch implementation for Figure 6. Use 06_multistability_basin.py for portable generation."""
import subprocess, ctypes as ct, numpy as np
from pathlib import Path
out=Path('output_06_multistability')
out.mkdir(exist_ok=True)
subprocess.run(['g++','-march=native','-fopenmp','-ffp-contract=off','-O3','-fno-math-errno','-shared','-fPIC','basin_batch.cpp','-o','basin.so'],check=True)
fn=ct.CDLL('./basin.so').scan
fn.restype=None
s=np.linspace(.02,.98,400)
x=np.linspace(.001,.15,400)
L=np.empty((400,400)); M=np.empty_like(L); P=np.empty_like(L,dtype='i')
fn(*[ct.c_void_p(z.ctypes.data) for z in (s,x,L,M,P)])
C=np.where((P==3)&(L< -5e-4),1,np.where(L>5e-4,2,0)).astype(np.int16)
assert np.isfinite(L).all()
np.savez_compressed(out/'basin_batch.npz',s0=s,x0=x,class_id=C,lle=L,mean_x=M,A=.6,ratio=2.10)
print(np.unique(C,return_counts=True),L.min(),L.max())
from dynamics_fast import simulate_metrics,estimate_period
for k in np.linspace(0,159999,41,dtype=int):
 i,j=divmod(k,400)
 l,m,_,_,a,b=simulate_metrics(.0023697276,.2874794282,1.6385720796,.3087329320,.6,2.10*.054590953,s[j],x[i],700,420,240,0,120)
 assert l==L[i,j] and m==M[i,j] and P[i,j]==estimate_period(a,b,2e-6,32)
print('41 cross-checks passed')
