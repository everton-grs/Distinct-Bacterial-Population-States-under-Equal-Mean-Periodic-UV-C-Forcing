"""Compute all counts in the supporting information from CSV data."""
from pathlib import Path
import numpy as np

def read(name):
    return np.genfromtxt(name+'.csv',names=True,delimiter=',')

def labels(data):
    return np.array([data[n] for n in data.dtype.names if n.startswith('class_')],int)

c,b,d=map(read,['cuts','boundary','refined'])
C,B,D=map(labels,[c,b,d])
pairs=np.loadtxt('pairs.csv',delimiter=',',skiprows=1,dtype=int)
steps=np.loadtxt('intervals.csv',delimiter=',',skiprows=1,dtype=int)
ix={(int(v['i']),int(v['j'])):k for k,v in enumerate(b)}
di={(int(v['i4']),int(v['j4'])):k for k,v in enumerate(d)}
ends=np.array([[ix[tuple(v[:2])],ix[tuple(v[2:])]] for v in pairs])
nodes=np.array([di[tuple(v[2:])] for v in steps]).reshape(-1,5)
same_nodes=[di[i*4,j*4] for i,j in ix]
assert np.array_equal(B[-2:],D[:2,same_nodes])
assert np.all(abs(pairs[:,:2]-pairs[:,2:]).sum(axis=1)==1)
assert np.array_equal(nodes[:,[0,4]],np.array(same_nodes)[ends])
assert np.all((B[0,ends].prod(axis=1)<0))
def counts(X):
    return np.stack([(X>0).sum(1),(X<0).sum(1),(X==0).sum(1)],axis=1)
E=B[:,ends].prod(axis=2)<0
L=D[:,nodes]
cross=L[:,:,1:]*L[:,:,:-1]<0
present=cross.any(axis=2)
print('Cuts, endpoints, quarter-grid: periodic, positive, unresolved')
for X in [C,B,D]:
    print(counts(X))
    print('Consecutive matches:',(X[1:]==X[:-1]).sum(1))
print('Cuts: original vs refined',sum(C[0]==C[-1]))
print('Endpoint contrasts:',E.sum(1))
print('Endpoint matches with original:',(B==B[0]).sum(1))
print('Final vs original endpoint counts',counts(D[-1:,same_nodes]),sum(D[-1,same_nodes]==B[0]))
print('Final vs original periodic retained',sum((B[0]>0)&(D[-1,same_nodes]==B[0])))
print('Intervals with adjacent contrast:',present.sum(1))
print('Intervals with opposite endpoints:',(L[:,:,0]*L[:,:,-1]<0).sum(1))
print('Intervals with both classes:',((L.min(2)<0)&(L.max(2)>0)).sum(1))
print('All periodic:',(L.min(2)>0).sum(1))
print('All positive:',(L.max(2)<0).sum(1))
print('Unresolved anywhere:',(L==0).any(2).sum(1))
print('Quarter segments with direct transitions:',cross.sum((1,2)))
for i,j in [(0,1),(1,2),(0,2)]:
    print(i,j,'same presence',sum(present[i]==present[j]),'same crossing locations',sum((cross[i]==cross[j]).all(1)),'same five labels',sum((L[i]==L[j]).all(1)),'common transitions',sum(present[i]&present[j]))
print('All three, same nonempty locations:',sum(present[0]&np.all(cross==cross[0],axis=(0,2))))
print('All three, intersections:',present.all(0).sum())
np.savetxt('interval_results.csv',np.column_stack([np.arange(1,len(pairs)+1),pairs,*[L[k,:,q] for k in range(3) for q in range(5)]]),fmt='%d',delimiter=',',header='pair,i1,j1,i2,j2,'+','.join('class_'+case+'_q'+str(q) for case in ['1280_360','1280_720','2560_720'] for q in range(5)),comments='')
print('Table S1 rows 1 and 5: endpoint matches',sum(B[0]==B[4]))
print('Identical periods throughout the final interval:',sum((L[-1].min(1)>0)&(L[-1].min(1)==L[-1].max(1))))
print('Unresolved plus opposing endpoints:',((L[:,:,0]*L[:,:,-1]<0)&(L==0).any(2)).sum(1))
print('Unresolved with direct contrast:',((L==0).any(2)&present).sum(1))
