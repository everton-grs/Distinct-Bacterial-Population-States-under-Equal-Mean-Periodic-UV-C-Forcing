import ctypes as ct,numpy as np, subprocess,os
from pathlib import Path
os.chdir(Path(__file__).resolve().parent)
subprocess.run('g++ -O3 -march=native -fno-math-errno -ffp-contract=off -fopenmp -shared -fPIC test.cpp -o test.so'.split(),check=True)
run=ct.CDLL('./test.so').maps
d=np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')
p=np.ctypeslib.ndpointer(dtype=np.int32,flags='C_CONTIGUOUS')
run.argtypes=[ct.c_int]*2+[d,d,p,d,d]+[ct.c_int]*4+[d,p]
run.restype=None
g=np.load('../data/output_04_global_maps/global_scan.npz')
A,W=g['A'],g['Omega']
i,j=np.arange(len(A)),np.arange(len(W))
w,a=np.meshgrid(W,A)
ic=np.array([(.30,.05),(.05,.002),(.05,.03)])
L=np.zeros((3,*a.shape)); C=L.astype(np.int32)
L[0]=g['lle']; C[0]=np.where(L[0]>3e-4,-1,g['period'])
args=[len(i),len(j),A,W]
q=[v.copy() for v in ic.T]
run(*args,np.ones(a.shape,np.int32),*q,1,80,120,180,L,C)
mask=np.any(C!=C[0],axis=0)
print('initial discordant',mask.sum(),flush=True)
l,c=L.copy(),C.copy()
run(*args,mask.astype(np.int32),*q,0,320,480,360,l,c)
from map_io import save_maps
save_maps(a=a,w=w,i=i,j=j,ic=ic,L=L,C=C,mask=mask,l=l,c=c)
print('discordant',mask.sum(),np.any(c!=c[0],axis=0).sum(),flush=True)
