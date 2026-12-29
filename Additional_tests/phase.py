import ctypes as ct, numpy as np,subprocess,os
from pathlib import Path
os.chdir(Path(__file__).resolve().parent)
subprocess.run('g++ -O3 -fno-math-errno -march=native -ffp-contract=off -fopenmp -fPIC -shared phase.cpp -o phase.so'.split(),check=True)
scan=ct.CDLL('./phase.so').scan
scan.argtypes=[np.ctypeslib.ndpointer(dtype=float,flags="C_CONTIGUOUS")]*4+[np.ctypeslib.ndpointer(dtype=np.int32),ct.c_double]
scan.restype=None
s=np.linspace(.02,.98,400); x=np.linspace(.001,.15,400)
ph=np.arange(4)*np.pi/2
l=np.zeros((4,400,400)); m=l.copy(); p=l.astype(np.int32)
for k,t in enumerate(ph):
    if k==0:
        z=np.load("../data/output_06_multistability/basin_A060_r210.npz")
        assert np.array_equal(s,z["s0"]) and np.array_equal(x,z["x0"])
        l[k],m[k]=z["lle"],z["mean_x"]
        p[k]=np.where(z["class_id"]==1,3,-1)
    else:
        scan(s,x,l[k],m[k],p[k],t)
    c=np.where(l>.0005,-1,np.where((l<-.0005)&(p==3),3,0))
    print(k,np.unique(c[k],return_counts=True),flush=True)
np.savez_compressed('phase.npz',s=s,x=x,ph=ph,l=l,c=c,p=p,m=m)
