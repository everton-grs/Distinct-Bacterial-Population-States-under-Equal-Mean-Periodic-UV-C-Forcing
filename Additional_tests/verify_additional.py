"""Recalculate the counts and comparisons from the deposited datasets."""
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parent
from map_io import load_maps
z=load_maps()
g=np.load(root.parent/'data/output_04_global_maps/global_scan.npz')
assert np.array_equal(z['C'][0],np.where(g['lle']>3e-4,-1,g['period'])[np.ix_(z['i'],z['j'])])
assert np.array_equal(z['mask'],(z['C']!=z['C'][0]).any(0))
assert np.array_equal(z['L'][0],g['lle'])
assert z['mask'].sum()==49224 and np.isfinite(z['l']).all()
c=z['c']; d=(c!=c[0]).any(0); u=(c==0).any(0); pos=(c<0).any(0)
assert [(~d).sum(),(d&~u&~pos).sum(),(d&~u&pos).sum(),(d&u).sum()]==[306441, 36889, 3631, 3455]
for row in c:
    print('S3 periodic, P3, positive, unresolved, matches to IC1',*(int(v.sum()) for v in (row>0,row==3,row<0,row==0,row==c[0])))
b=np.load(root/'phase.npz')
assert np.isfinite(b['l']).all() and np.array_equal(b['c'],np.where(b['l']>.0005,-1,np.where((b['l']<-.0005)&(b['p']==3),3,0)))
assert b['c'].shape==(4,400,400) and (b['c']==0).sum()==0
ref=np.load(root.parent/'data/output_06_multistability/basin_A060_r210.npz')
assert np.array_equal(b['c'][0],np.where(ref['class_id']==1,3,-1))
print('S4 positive counts', (b['c']<0).sum((1,2)))
t=np.loadtxt(root/'matched.csv',delimiter=',',skiprows=1)
assert np.isfinite(t).all() and np.allclose(t[:,3],100) and np.allclose(100*t[:,1],t[:,2])
x=t[:,[4,6]].reshape(2,7,2)
assert (x[:,1:]>x[:,:1]).all()
assert np.array_equal(t[7:,2],[0,145,155,180,199,210,225])
assert np.array_equal(np.round((x[1,1:]/x[1,0]-1)*100,1),[[36.6,37.4],[32.8,34.1],[14.3,13.7],[54.3,59.4],[5.7,6.1],[3.7,4.1]])
print('S5 percent change vs control',100*(x[1,1:]/x[1,0]-1))
print('Maximum relative change in means (%)',100*np.max(abs(x[0]/x[1]-1)))

assert (b["c"]<0).sum((1,2)).tolist()==[53050, 35991, 3154, 3979]
