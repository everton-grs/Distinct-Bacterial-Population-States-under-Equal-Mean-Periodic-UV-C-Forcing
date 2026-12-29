Numerical convergence near periodic / positive-Lyapunov boundaries
Distinct Bacterial Population States under Equal-Mean Periodic UV-C Forcing

The supplied CSV files are a reference run. No other manuscript files are needed.
Use a separate directory for a new run. Tested with Python 3.12, NumPy,
Matplotlib, GNU C++ and OpenMP on Linux. No precompiled binary is distributed.

Check the supplied data and create the figure from this directory:
    python analyze.py
    python figure.py
The figure is written to ../FigS1.pdf. The analysis prints counts and saves
interval_results.csv. Class -1 means lambda > 0.0003, 0 is unresolved and
1 through 16 denote periods. Agreement compares these integer labels exactly.

Recompute independently from this directory (commands for a fresh directory):
    mkdir rerun
    cd rerun
    python ../convergence.py
    python ../analyze.py
    python ../figure.py
The driver compiles check.cpp with g++, using 8 OpenMP threads.
Alternatively, with a copy of pairs.csv in the working directory, use
python ../convergence.py --refine-only to run only the three refined-grid tests.
Run analyze.py with all five input CSVs present. For a new run the last
command writes the plot above the working directory. Results very close to
transitions can vary with compiler and floating-point library. No algorithm
to find exact bifurcation points is implied.

Grid indices i and j start at zero. A and Omega_ratio denote amplitude and
normalized angular frequency. Exponents are per dimensionless time.
Suffixes encode discarded periods and RK4 steps per period. The analysis
window always spans 1.5 times the discarded count (80/120, 320/480,
1280/1920 or 2560/3840). Prefix all denotes the nine cuts.

cuts.csv        Three settings over 5778 distinct original-grid points.
pairs.csv       Original contrasting neighbors. Row number is pair ID (1-based).
boundary.csv    Table S1. Seven settings at the 83 distinct endpoints.
intervals.csv   Pair ID, position q=0..4 and indices i4,j4 on the refined grid.
                q=0,4 are original endpoints. Divide i4,j4 by 4 for the
                corresponding fractional indices on the original grid.
refined.csv     Table S2. Three settings at the 233 distinct refined points.
interval_results.csv  Five labels per interval for each of those settings.
Figure S1 uses pair IDs 2-4, row 305, columns 343-346 and interior points.

The C++ implementation was written independently from the article's Python
solver. Baseline refers to a recomputation using the original map settings.
The stored BIO constant preserves the numerical precision of run_global_maps_v6.py.

Figure S1 uses pdfLaTeX with PGF and txfonts for the same typography as the supplement. Run figure.py in the data folder.
