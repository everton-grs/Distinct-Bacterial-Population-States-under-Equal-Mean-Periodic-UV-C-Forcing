"""Check the deposited numeric files without running a numerical integration."""
from pathlib import Path
import numpy as np
import hashlib
root=Path(__file__).resolve().parent
for entry in (root/'SHA256SUMS.txt').read_text().splitlines():
    checksum,rel=entry.split('  ',1)
    if hashlib.sha256((root/rel).read_bytes()).hexdigest()!=checksum: raise ValueError(rel)
print('All file hashes match.')
def data(i,file):
    return next((root/'data').glob('output_%02d_*'%i))/file
def read(i,file):
    return np.genfromtxt(data(i,file),delimiter=',',names=True,encoding='utf-8',dtype=None)
g=np.load(data(4,'global_scan.npz'),allow_pickle=False)
L=g['lle']; P=g['period']
assert L.shape==(484,724) and np.isfinite(L).all()
assert [(L>3e-4).sum(),(L< -3e-4).sum(),(abs(L)<=3e-4).sum()]==[18017,325070,7329]
assert [(P==i).sum() for i in range(1,5)]==[153175,119206,29770,14767]
si=root/'Boundary_Convergence_Code'
c=np.genfromtxt(si/'cuts.csv',delimiter=',',names=True)
idx=c['i'].astype(int),c['j'].astype(int)
assert len(c)==5778 and np.array_equal(L[idx],c['lambda_all80_180'])
assert np.array_equal(np.where(L[idx]>3e-4,-1,P[idx]),c['class_all80_180'])
print('Global maps and all nine cuts match.')
b=np.load(data(6,'basin_A060_r210.npz'),allow_pickle=False)
assert b['class_id'].shape==(400,400)
assert np.bincount(b['class_id'].ravel()).tolist()==[0,106950,53050]
assert np.all((b['lle']>5e-4)==(b['class_id']==2))
print('Basin labels match the published counts.')
a=read(7,'equal_mean_equal_amplitude_protocols.csv')
assert np.array_equal(a['period'],[2,4,0,3,0,2])
assert np.allclose(a['mean_x'],[.00906,.00883,.00751,.01050,.00699,.00686],rtol=0,atol=5e-6)
for i,p in enumerate([4,0,3,0],1):
    z=np.load(data(8,f'case_{i}.npz'))
    assert len(z['x_strobe'])==40 and len(z['tau'])==12001
assert np.array_equal(read(8,'representative_summary.csv')['period'],[4,0,3,0])
assert np.array_equal(read(9,'growth_laws.csv')['period'][6:],[2,2,0,0,0,4])
assert np.array_equal(np.round(read(9,'table2.csv')['percent'],1),[34.8,23.8,39.8,39.8,21.5,33.1,37.6,22.7,19.9])
assert np.allclose(read(9,'table1.csv')['lambda_max'],np.array([4.016,3.996,4.321,-9.953,-9.959,-9.959,-11.235,-11.234,-11.234])*1e-3,rtol=0,atol=5.01e-7)
assert max(abs(read(9,'equilibria.csv')['change_percent']))<4
assert {4,6,8}<=set(read(10,'near_zero.csv')['map_period'])
print('Representative trajectories, parameter sensitivity and refinement checks passed.')
for file in (root/'data').rglob('*.npz'):
    with np.load(file,allow_pickle=False) as f:
        for key in f.files: assert np.isfinite(f[key]).all(), (file,key)
print('All NPZ arrays are finite.')

# Run the supplemental checks in their own import context.
import subprocess, sys
subprocess.run([sys.executable, '-B', str(root/'Additional_tests'/'verify_additional.py')],check=True)
