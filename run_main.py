"""Run the main analyses; preserve the deposited reference data in data/."""
from pathlib import Path
import os, subprocess,sys
import argparse
parser=argparse.ArgumentParser()
parser.add_argument('--full',action='store_true',help='Include the dense map and basin computations')
args=parser.parse_args()
base=Path(__file__).resolve().parent/'main'
os.environ.setdefault('MPLBACKEND','Agg')
os.environ.setdefault('NUMBA_NUM_THREADS',str(min(8,len(os.sched_getaffinity(0)) if hasattr(os,'sched_getaffinity') else (os.cpu_count() or 1))))
scripts=['01_single_run','02_unforced_reference','03_candidate_convergence','03_validate_fast',
         '05_bifurcation_cuts','06_multistability_search','07_equal_mean_robustness',
         '08_representative_attractors','09_revision_checks','10_near_zero']
if args.full: scripts+=['run_global_maps_v6','06_multistability_basin']
for script in scripts:
    print('Running',script,flush=True)
    result=subprocess.run([sys.executable,'-u',script+'.py'],cwd=base,check=True,stdout=subprocess.PIPE,text=True)
    print(result.stdout,flush=True)
    if script=='03_validate_fast':
        (base/'output_03_candidate_convergence'/'steps.txt').write_text(result.stdout)
    if script=='01_single_run':
        (base/'output_01_single_run'/'summary.txt').write_text('\n'.join(result.stdout.splitlines()[1:5])+'\n')
