# Distinct Bacterial Population States under Equal-Mean Periodic UV-C Forcing

**Everton Granemann Souza and Chiara das Dores do Nascimento**

This repository provides the Python and C++ code and numerical data for a study of bacterial population dynamics under periodic UV-C irradiation. The continuous-culture model couples substrate-dependent growth, substrate renewal and irradiance-dependent mortality. The simulations compare long-term responses under different modulation frequencies and waveforms at the same mean irradiance.

All numerical observations are simulated. State variables and integration times are dimensionless.

## Start here

- [Technical guide](GUIDE.txt) — numerical settings, file formats, variables and reproduction instructions.
- [File inventory](FILES.csv) — relative paths and manuscript locations.
- [Main analysis scripts](main/) and [reference datasets](data/).
- [Boundary convergence study](Boundary_Convergence_Code/README.txt) — Tables S1–S2 and Figure S1.
- [Additional analyses](Additional_tests/README.md) — Sections S3–S5, Figures S2–S3 and Tables S3–S4.
- [Figure 8(a)](Additional_tests/figure8a.png) — the red dashed line marks the constant-irradiance equilibrium. The six markers use equal numbers of cycles. [Table S4 data](Additional_tests/matched.csv) compare the same six protocols and constant irradiation over equal durations and cumulative radiant exposures.

## Verify the archived results

Download and extract the repository, or clone it. Open a terminal in the repository root. The reference environment used Python 3.12 on Linux. With NumPy installed, run the following command before modifying the files.

```bash
python verify.py
```

The script checks the archived files, global map counts, basin classifications and selected numerical results. It also compares the 5,778 sampled points in the supplementary analysis with the corresponding global map entries. It checks Sections S3–S5 against the full grid, the phase-zero basin, and the matched exposure comparisons. No numerical integration is required for these checks.

## Reproduce the calculations

Use a fresh virtual environment. Install the tested package versions and run the standard analyses.

```bash
python -m pip install -r requirements.txt
python run_main.py
```

To include the two computationally intensive scans, use the full run instead.

```bash
python run_main.py --full
```

The driver writes outputs under `main/output_*` and preserves the reference arrays in `data/`. Run the [boundary tests](Boundary_Convergence_Code/README.txt) and [Sections S3–S5](Additional_tests/README.md) separately in a working copy. Recomputing those integrations requires GNU C++ and OpenMP. Regenerating Figures S1–S3 also requires pdfLaTeX, PGF and txfonts.

## Manuscript guide

| Manuscript item | Analysis | Reference data |
|---|---|---|
| Figure 1 | [Constant irradiance](main/02_unforced_reference.py) | [Equilibrium and trajectories](data/output_02_unforced_reference/) |
| Figure 2 | [Single trajectory](main/01_single_run.py) | [Time series and Poincaré section](data/output_01_single_run/) |
| Figures 3–4 | [Global parameter scans](main/run_global_maps_v6.py) | [Lyapunov and period maps](data/output_04_global_maps/) |
| Figure 5 | [Bifurcation cuts](main/05_bifurcation_cuts.py) | [Stroboscopic samples](data/output_05_bifurcation_cuts/) |
| Figure 6 | [Basin analysis](main/06_multistability_basin.py) | [Basin classification](data/output_06_multistability/) |
| Figure 7 | [Representative attractors](main/08_representative_attractors.py) | [Four trajectories](data/output_08_representative_attractors/) |
| Figure 8 | [Equal-mean protocols](main/07_equal_mean_robustness.py) | [Protocol comparisons and robustness](data/output_07_equal_mean_robustness/) |
| Tables 1–2 | [Convergence and parameter sensitivity](main/09_revision_checks.py) | [Numerical checks and growth-law comparisons](data/output_09_revision_checks/) |
| Tables S1–S2 and Figure S1 | [Local refinement](Boundary_Convergence_Code/convergence.py) | [Supplementary data and analysis](Boundary_Convergence_Code/) |
| Figure S2 and Table S3 | [Initial states](Additional_tests/test.py) | [Maps](Additional_tests/FigS2.pdf) · [IC1](Additional_tests/map_IC1.npz) · [IC2](Additional_tests/map_IC2.npz) · [IC3](Additional_tests/map_IC3.npz) |
| Figure S3 | [Starting phase](Additional_tests/phase.py) | [Basins](Additional_tests/FigS3.pdf) · [Data](Additional_tests/phase.npz) |
| Table S4 | [Matched exposure](Additional_tests/matched.cpp) | [Means and endpoints](Additional_tests/matched.csv) |

Finite-time estimates may vary across numerical environments, particularly near regime transitions. The [technical guide](GUIDE.txt) describes the classification criteria, the scope of the checks and the implementations used to generate the archived data.

## Contact

[Everton Granemann Souza](mailto:everton.granemann@ucpel.edu.br) · Catholic University of Pelotas (UCPel), Brazil
