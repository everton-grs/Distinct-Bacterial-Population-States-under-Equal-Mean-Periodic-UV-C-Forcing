"""One archive per initial state. Refined values replace only flagged entries."""
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent

def save_maps(a,w,i,j,ic,L,C,mask,l,c):
    for k in range(3):
        np.savez_compressed(ROOT/f'map_IC{k+1}.npz', A=a[:,0],Omega=w[0],i=i,j=j,
                            ic=ic[k],L=L[k],C=C[k],mask=mask,
                            refined_lle=l[k,mask],refined_class=c[k,mask])

def load_maps():
    rows=[]
    for k in range(3):
        with np.load(ROOT/f'map_IC{k+1}.npz',allow_pickle=False) as src:
            rows.append(dict(src))
    z={key:rows[0][key] for key in ('i','j','mask','A','Omega')}
    for row in rows:
        for key,value in z.items():
            assert np.array_equal(row[key],value)
    z['w'],z['a']=np.meshgrid(z['Omega'],z['A'])
    for key in ('ic','L','C'):
        z[key]=np.stack([row[key] for row in rows])
    for orig,key,extra in [('L','l','refined_lle'),('C','c','refined_class')]:
        z[key]=z[orig].copy()
        for k,row in enumerate(rows):
            z[key][k,z['mask']]=row[extra]
    return z
