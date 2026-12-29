"""Recompute the map cuts and refine every directly detected transition."""
import ctypes as ct
from pathlib import Path
import csv
import subprocess
import argparse
import numpy as np

ROOT = Path(__file__).resolve().parent
BIO = 0.054590953
A = np.linspace(0., .95, 484)
W = np.linspace(.5*BIO, 3.*BIO, 724)
ROW = [np.argmin(abs(A-a)) for a in (.45,.55,.60,.70,.80,.90)]
COL = [np.argmin(abs(W/BIO-r)) for r in (1.60,1.85,2.10)]
LINES = [[(i,j) for j in range(len(W))] for i in ROW]
LINES += [[(i,j) for i in range(len(A))] for j in COL]
CUTS = sorted(set().union(*LINES))
COARSE = [(80,180),(320,180),(320,360)]
ENDPOINTS = [(80,180),(80,360),(320,180),(320,360),(320,720),(1280,360),(1280,720)]
DENSE = [(1280,360),(1280,720),(2560,720)]

def build():
    subprocess.run(['g++','-O3','-ffp-contract=off','-fopenmp','-shared','-fPIC',
                    str(ROOT/'check.cpp'),'-o','solver.so'],check=True)
    solver=ct.CDLL(str(Path('solver.so').resolve())).run
    arr=np.ctypeslib.ndpointer(dtype=np.float64,ndim=1,flags='C_CONTIGUOUS')
    solver.argtypes=[ct.c_int,arr,arr,ct.c_int,ct.c_int,ct.c_int,arr,
                     np.ctypeslib.ndpointer(dtype=np.int32,ndim=1,flags='C_CONTIGUOUS')]
    solver.restype=None
    return solver

def simulate(solver,a,w,settings):
    a,w=map(np.ascontiguousarray,(a,w))
    result={}
    for nt,ns in settings:
        print('points, discarded, analyzed, steps:',len(a),nt,3*nt//2,ns,flush=True)
        lle=np.empty(len(a)); period=np.empty(len(a),dtype=np.int32)
        solver(len(a),a,w,nt,3*nt//2,ns,lle,period)
        if not np.all(np.isfinite(lle)): raise ArithmeticError('Nonfinite exponent')
        result[nt,ns]=(lle,np.where(lle>3e-4,-1,period))
    return result

def export(name,keys,coords,metrics,tag=''):
    with open(name+'.csv','w',newline='') as stream:
        wr=csv.writer(stream)
        hdr=[f'{s}_{tag}{nt}_{ns}' for nt,ns in metrics for s in ['lambda','class']]
        wr.writerow(keys+['A','Omega_ratio']+hdr)
        for k,row in enumerate(coords):
            wr.writerow([*row[:-1],row[-1]/BIO]+[v[k] for m in metrics.values() for v in m])

def recompute(solver):
    i,j=np.array(CUTS).T
    results=simulate(solver,A[i],W[j],COARSE)
    export('cuts',['i','j'],zip(i,j,A[i],W[j]),results,'all')
    labels=dict(zip(CUTS,results[80,180][1]))
    pairs=[(*a,*b) for line in LINES for a,b in zip(line,line[1:]) if labels[a]*labels[b]<0]
    np.savetxt('pairs.csv',pairs,fmt='%d',delimiter=',',header='i1,j1,i2,j2',comments='')
    ids=sorted(set(map(tuple,np.array(pairs).reshape(-1,2))))
    i,j=np.array(ids).T
    results=simulate(solver,A[i],W[j],ENDPOINTS)
    export('boundary',['i','j'],zip(i,j,A[i],W[j]),results)

def refine(solver):
    # Keys are integer grid indices multiplied by four to avoid duplicate endpoints.
    pairs=np.loadtxt('pairs.csv',delimiter=',',skiprows=1,dtype=int)
    keys=set()
    with open('intervals.csv','w',newline='') as stream:
        wr=csv.writer(stream); wr.writerow(['pair','quarter','i4','j4'])
        for n,(i,j,k,l) in enumerate(pairs,1):
            for q in range(5):
                key=(4*i+q*(k-i),4*j+q*(l-j))
                keys.add(key);wr.writerow([n,q,*key])
    ii,jj=np.array(sorted(keys)).T
    a=np.interp(ii,4*np.arange(len(A)),A)
    w=np.interp(jj,4*np.arange(len(W)),W)
    data=simulate(solver,a,w,DENSE)
    export('refined',['i4','j4'],zip(ii,jj,a,w),data)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--refine-only',action='store_true',help='Use existing pairs.csv')
    args=parser.parse_args()
    kernel=build()
    if not args.refine_only: recompute(kernel)
    refine(kernel)
